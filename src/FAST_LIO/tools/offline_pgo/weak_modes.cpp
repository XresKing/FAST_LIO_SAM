// Conditional graph diagnostics, separate from online SLAM and replay scenarios.
#include "graph_io.hpp"
#include "spectrum.hpp"
#include <gtsam/linear/JacobianFactor.h>
#include <Eigen/SparseCore>
#include <iostream>

using namespace offline_pgo;
using Sparse = Eigen::SparseMatrix<double>;

namespace
{
// Assemble whitened J in world-axis perturbations, fixing first selected pose.
// delta_right_local = diag(R^T/L, R^T) * q, so q has metre-equivalent units.
Sparse jacobian(const gtsam::NonlinearFactorGraph& graph, const gtsam::Values& poses,
                const std::vector<std::size_t>& nodes, double length)
{
    std::map<std::size_t,int> columns;
    for(std::size_t i = 1; i < nodes.size(); ++i) columns[nodes[i]] = 6*(i-1);
    std::vector<Eigen::Triplet<double>> entries;
    int offset = 0;
    for(const auto& factor : graph)
    {
        gtsam::JacobianFactor jf(*factor->linearize(poses));
        const Eigen::MatrixXd a = jf.jacobian().first;
        int local = 0;
        for(auto key : jf.keys())
        {
            const auto it = columns.find(gtsam::Symbol(key).index());
            if(it != columns.end())
            {
                Matrix6 transform = Matrix6::Zero();
                const auto rt = poses.at<gtsam::Pose3>(key).rotation().matrix().transpose();
                transform.topLeftCorner<3,3>() = rt/length;
                transform.bottomRightCorner<3,3>() = rt;
                const Eigen::MatrixXd block = a.middleCols(local,6)*transform;
                for(int r = 0; r < block.rows(); ++r)
                    for(int c = 0; c < 6; ++c)
                        if(block(r,c) != 0) entries.emplace_back(offset+r,it->second+c,block(r,c));
            }
            local += 6;
        }
        offset += a.rows();
    }
    Sparse result(offset,6*(nodes.size()-1));
    result.setFromTriplets(entries.begin(),entries.end());
    return result;
}

gtsam::Values displaced(const gtsam::Values& base, const std::vector<std::size_t>& nodes,
                        const Eigen::VectorXd& q, double length, double epsilon)
{
    gtsam::Values result = base;
    for(std::size_t i = 1; i < nodes.size(); ++i)
    {
        const auto key = symbol(nodes[i]);
        const auto& p = base.at<gtsam::Pose3>(key);
        const auto rt = p.rotation().matrix().transpose();
        gtsam::Vector6 local;
        local.head<3>() = rt*q.segment<3>(6*(i-1))/length;
        local.tail<3>() = rt*q.segment<3>(6*(i-1)+3);
        result.update(key,p.retract(epsilon*local));
    }
    return result;
}

double derivativeEnergy(const gtsam::NonlinearFactorGraph& graph, const gtsam::Values& base,
                         const std::vector<std::size_t>& nodes, const Eigen::VectorXd& q,
                         double length)
{
    const double epsilon = 1e-4;
    const auto plus = displaced(base,nodes,q,length,epsilon);
    const auto minus = displaced(base,nodes,q,length,-epsilon);
    double energy = 0;
    for(const auto& f : graph)
    {
        const auto* factor = dynamic_cast<const gtsam::NoiseModelFactor*>(f.get());
        if(!factor) throw std::runtime_error("Expected noise model factor");
        const gtsam::Vector diff = (factor->whitenedError(plus)-factor->whitenedError(minus))/(2*epsilon);
        energy += diff.squaredNorm();
    }
    return energy;
}
}

int main(int argc,char** argv)
{
    try
    {
        if(argc!=4) throw std::runtime_error("Usage: offline_pgo_modes RUN VALIDATED_REPLAY NEW_OUTPUT");
        const auto run = std::filesystem::canonical(argv[1]);
        const auto replay = std::filesystem::canonical(argv[2]);
        const std::filesystem::path dest = argv[3];
        if(!std::filesystem::exists(replay/"COMPLETE.txt") || !std::filesystem::exists(replay/"analysis/validation.json"))
            throw std::runtime_error("Requires completed validated replay");
        const auto frames = csv(run/"keyframes.csv");
        const auto front = csv(run/"degeneracy_log.csv");
        const auto gravity = csv(run/"gravity.csv");
        const auto pose_rows = csv(run/"pose_factors.csv");
        const auto complete = csv(run/"pgo_final.csv");
        if(complete.size()!=1 || id(complete[0],"keyframes")!=frames.size() || gravity.size()!=frames.size())
            throw std::runtime_error("Incomplete run");
        std::map<std::size_t,double> arc_by_frame;
        for(const auto& r:front) arc_by_frame.emplace(id(r,"frame_id"),num(r,"arc_len"));
        std::vector<double> arcs;
        for(const auto& r:frames) arcs.push_back(arc_by_frame.at(id(r,"frame_id")));
        gtsam::Values poses;
        const auto recorded = csv(replay/"logged_final_poses.csv");
        if(recorded.size()!=frames.size()) throw std::runtime_error("Pose count mismatch");
        for(std::size_t i=0;i<recorded.size();++i)
        {
            if(id(recorded[i],"id")!=i || recorded[i].at("frame_id")!=frames[i].at("frame_id"))
                throw std::runtime_error("Pose ID mismatch");
            poses.insert(symbol(i),pose(recorded[i],"map_lidar_"));
        }
        std::map<std::string,gtsam::NonlinearFactorGraph> groups;
        for(const auto& r:pose_rows)
            if(r.at("type")!="prior") groups[r.at("type")].push_back(poseFactor(r));
        gtsam::Vector3 up(0,0,1);
        for(const auto& r:gravity)
            if(id(r,"inserted"))
            {
                groups["gravity"].push_back(gravityFactor(r,-1));
                up = -vector3(r,"reference_map_").normalized();
            }
        if(!std::filesystem::create_directory(dest)) throw std::runtime_error("Output must not exist");
        auto meta=output(dest/"method.txt");
        meta<<"source="<<run<<"\nreplay="<<replay<<"\nlinearization=logged_final"
            <<"\nH=J_whitened^T J_whitened, Gauss-Newton, not exact nonlinear Hessian"
            <<"\nq=[L*dtheta_world,dp_world]; L={1,5,10} metres; no data-adaptive diagonal scaling"
            <<"\nfirst selected pose fixed exactly; prior removed; local windows drop crossing factors"
            <<"\nablations evaluated at SAME poses; no reoptimization; not raw sensor observability"
            <<"\n8 smallest Ritz modes, deterministic block inverse iteration; relative residual <1e-6"
            <<"\nfinite_difference=central derivative of whitened residual, epsilon=1e-4"
            <<"\nfractions depend on coordinate metric; eigenvalues across windows not directly comparable\n";
        auto summary=output(dest/"spectrum.csv");
        summary<<"window,configuration,length_m,nodes,factors,mode,eigenvalue,relative_residual,iterations,odom_energy,gravity_energy,loop_energy,vertical_translation_fraction,translation_fraction,finite_difference_relative_error\n";
        auto displacements=output(dest/"mode_shapes.csv");
        displacements<<"window,configuration,length_m,mode,id,arc_m,world_dx,world_dy,world_dz,world_rx,world_ry,world_rz\n";
        auto probes=output(dest/"bend_probes.csv");
        probes<<"window,rotation_model,peak_displacement_m,odom_energy,gravity_energy,loop_energy,total_energy,baseline_cost,plus_cost,minus_cost,finite_difference_relative_error\n";
        for(const std::string window:{"full","outbound","far_turn","return","gravity_gap"})
        {
            double lo=0,hi=1e9;
            if(window=="outbound"){lo=20;hi=180;}
            if(window=="far_turn"){lo=185;hi=216;}
            if(window=="return"){lo=220;hi=390;}
            if(window=="gravity_gap"){lo=41;hi=255;}
            std::vector<std::size_t> nodes;
            for(std::size_t i=0;i<arcs.size();++i) if(arcs[i]>=lo&&arcs[i]<=hi) nodes.push_back(i);
            if(nodes.size()<6) throw std::runtime_error("Too few window nodes");
            const std::set<std::size_t> selected(nodes.begin(),nodes.end());
            std::map<std::string,gtsam::NonlinearFactorGraph> local;
            for(const std::string type:{"odom","gravity","loop"})
                for(const auto& f:groups[type])
                {
                    bool include=true;
                    for(auto key:f->keys()) include &= selected.count(gtsam::Symbol(key).index())!=0;
                    if(include)local[type].push_back(f);
                }
            // A prescribed 10 cm smooth vertical bow, with or without the
            // corresponding pitch change. Neither is an estimated true error.
            for(bool rotate:{false,true})
            {
                const double span=arcs[nodes.back()]-arcs[nodes.front()];
                if(span<=0) throw std::runtime_error("Zero-arc window");
                Eigen::VectorXd q=Eigen::VectorXd::Zero(6*(nodes.size()-1));
                for(std::size_t i=1;i<nodes.size();++i)
                {
                    const double s=(arcs[nodes[i]]-arcs[nodes.front()])/span;
                    q.segment<3>(6*(i-1)+3)=up*std::pow(std::sin(s*3.14159265358979323846),2);
                    if(rotate)
                    {
                        const std::size_t lo=i-1,hi=std::min(i+1,nodes.size()-1);
                        gtsam::Vector3 tangent=poses.at<gtsam::Pose3>(symbol(nodes[hi])).translation()-
                            poses.at<gtsam::Pose3>(symbol(nodes[lo])).translation();
                        tangent-=up*up.dot(tangent);
                        if(tangent.norm()>1e-6)
                            q.segment<3>(6*(i-1))=tangent.normalized().cross(up)*
                                (3.14159265358979323846/span)*std::sin(2*s*3.14159265358979323846);
                    }
                }
                gtsam::NonlinearFactorGraph graph;
                std::map<std::string,double> energy;
                double total=0;
                for(const std::string type:{"odom","gravity","loop"})
                {
                    const Sparse j=jacobian(local[type],poses,nodes,1);
                    energy[type]=(j*q).squaredNorm();total+=energy[type];
                    for(const auto& f:local[type])graph.push_back(f);
                }
                const double finite=derivativeEnergy(graph,poses,nodes,q,1);
                const double error=std::abs(finite-total)/std::max(total,1e-12);
                if(error>2e-4) throw std::runtime_error("Bend probe Jacobian check failed");
                probes<<window<<','<<(rotate?"coupled_tilt":"translation_only")<<",0.1,"
                    <<energy["odom"]*.01<<','<<energy["gravity"]*.01<<','<<energy["loop"]*.01<<','<<total*.01
                    <<','<<graph.error(poses)<<','<<graph.error(displaced(poses,nodes,q,1,.1))
                    <<','<<graph.error(displaced(poses,nodes,q,1,-.1))<<','<<error<<'\n';
            }
            for(double length:{1.,5.,10.})
            {
                std::map<std::string,Sparse> js,hs;
                for(const std::string type:{"odom","gravity","loop"})
                {
                    js[type]=jacobian(local[type],poses,nodes,length);
                    hs[type]=js[type].transpose()*js[type];
                }
                const std::vector<std::string> configs=window=="full"?
                    std::vector<std::string>{"all","no_gravity","no_loop","odom_only"}:
                    std::vector<std::string>{"all"};
                for(const auto& config:configs)
                {
                    Sparse h=hs["odom"];
                    gtsam::NonlinearFactorGraph graph=local["odom"];
                    if(config=="all"||config=="no_loop")
                    {h+=hs["gravity"];for(const auto& f:local["gravity"])graph.push_back(f);}
                    if(config=="all"||config=="no_gravity")
                    {h+=hs["loop"];for(const auto& f:local["loop"])graph.push_back(f);}
                    Eigen::VectorXd values;Eigen::MatrixXd vectors;int iterations;
                    smallestModes(h,8,values,vectors,iterations);
                    for(int m=0;m<8;++m)
                    {
                        const Eigen::VectorXd q=vectors.col(m);
                        const double residual=(h*q-values(m)*q).norm()/values(m);
                        double vertical=0,translation=0;
                        for(std::size_t i=1;i<nodes.size();++i)
                        {
                            const gtsam::Vector3 d=q.segment<3>(6*(i-1)+3);
                            translation+=d.squaredNorm();vertical+=std::pow(up.dot(d),2);
                        }
                        const double finite=derivativeEnergy(graph,poses,nodes,q,length);
                        const double fd_error=std::abs(finite-values(m))/std::max(values(m),1e-12);
                        if(fd_error>2e-4) throw std::runtime_error("Finite difference/Jacobian disagreement");
                        summary<<window<<','<<config<<','<<length<<','<<nodes.size()<<','<<graph.size()<<','<<m<<','
                            <<values(m)<<','<<residual<<','<<iterations<<','<<(js["odom"]*q).squaredNorm()<<','
                            <<(js["gravity"]*q).squaredNorm()<<','<<(js["loop"]*q).squaredNorm()<<','
                            <<vertical<<','<<translation<<','<<fd_error<<'\n';
                        for(std::size_t i=0;i<nodes.size();++i)
                        {
                            gtsam::Vector6 d=gtsam::Vector6::Zero();if(i)d=q.segment<6>(6*(i-1));
                            displacements<<window<<','<<config<<','<<length<<','<<m<<','<<nodes[i]<<','<<arcs[nodes[i]]
                                <<','<<d(3)<<','<<d(4)<<','<<d(5)<<','<<d(0)/length<<','<<d(1)/length<<','<<d(2)/length<<'\n';
                        }
                    }
                    std::cout<<window<<' '<<config<<" L="<<length<<" min="<<values(0)<<" iter="<<iterations<<std::endl;
                }
            }
        }
        auto done=output(dest/"COMPLETE.txt");done<<"All spectra and finite-difference checks completed.\n";
        return 0;
    }
    catch(const std::exception& e){std::cerr<<"offline_pgo_modes: "<<e.what()<<'\n';return 1;}
}