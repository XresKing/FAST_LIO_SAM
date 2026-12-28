#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <pcl/conversions.h>
#include <pcl/io/pcd_io.h>
#include <pcl/point_types.h>
#include <small_gicp/registration/registration_helper.hpp>
#include <small_gicp/util/normal_estimation.hpp>

namespace
{
using Cloud = small_gicp::PointCloud;
using Tree = small_gicp::KdTree<Cloud>;
constexpr int min_points = 20;
constexpr double min_overlap = 0.65;
constexpr double inf = std::numeric_limits<double>::infinity();

struct Input
{
    Eigen::Vector3d axis;
    Eigen::Isometry3d seed = Eigen::Isometry3d::Identity();
    double gate;
    double step;
    int steps;
    double separation;
};

double number(const char* argument)
{
    std::size_t end = 0;
    const std::string text(argument);
    const double value = std::stod(text, &end);
    if(end != text.size() || !std::isfinite(value))
        throw std::runtime_error("Expected a finite numeric argument: " + text);
    return value;
}

Input input(char** argv)
{
    Input result;
    result.axis << number(argv[3]), number(argv[4]), number(argv[5]);
    result.seed.translation() << number(argv[6]), number(argv[7]), number(argv[8]);
    const Eigen::Quaterniond q(number(argv[12]), number(argv[9]), number(argv[10]), number(argv[11]));
    if(std::abs(result.axis.norm() - 1.0) > 1e-6 || std::abs(q.norm() - 1.0) > 1e-6)
        throw std::runtime_error("Axis and seed quaternion must have unit norm");
    result.axis.normalize();
    result.seed.linear() = q.normalized().toRotationMatrix();
    result.gate = number(argv[13]);
    result.step = number(argv[14]);
    const double steps = number(argv[15]);
    result.separation = number(argv[16]);
    if(steps < 1 || steps > 20 || std::floor(steps) != steps ||
       result.gate < 1e-6 || result.gate > 1e4 || result.step > 1e4 ||
       result.separation < 1e-6 || result.separation > result.step ||
       result.seed.translation().cwiseAbs().maxCoeff() > 1e6)
        throw std::runtime_error("Invalid seed translation, correspondence gate, search step/count or separation");
    result.steps = static_cast<int>(steps);
    return result;
}

Cloud::Ptr load(const char* path)
{
    pcl::PCLPointCloud2 pcd;
    if(pcl::io::loadPCDFile(path, pcd) < 0)
        throw std::runtime_error(std::string("Cannot load PCD: ") + path);
    for(const std::string axis : {"x", "y", "z"})
        if(std::none_of(pcd.fields.begin(), pcd.fields.end(), [&](const auto& field) {
            return field.name == axis && field.count == 1 && field.datatype == pcl::PCLPointField::FLOAT32;
        }))
            throw std::runtime_error(std::string("PCD needs scalar float32 XYZ fields: ") + path);
    if(const auto count = static_cast<std::size_t>(pcd.width) * pcd.height;
       count < min_points || count > 200000)
        throw std::runtime_error(std::string("PCD needs 20 to 200000 points: ") + path);

    pcl::PointCloud<pcl::PointXYZ> xyz;
    pcl::fromPCLPointCloud2(pcd, xyz);
    auto cloud = std::make_shared<Cloud>();
    cloud->resize(xyz.size());
    for(std::size_t i = 0; i < xyz.size(); ++i)
    {
        const auto& p = xyz[i];
        const Eigen::Vector3d point(p.x, p.y, p.z);
        if(!point.allFinite() || point.cwiseAbs().maxCoeff() > 1e6)
            throw std::runtime_error(std::string("Invalid local XYZ coordinate: ") + path);
        cloud->point(i) << point, 1.0;
    }
    return cloud;
}

struct Fit
{
    Eigen::Isometry3d pose;
    double displacement;
    double overlap;
    double inlier_rmse;
    double truncated_rmse;
};

Fit score(const Tree& tree, const Cloud& query, const Eigen::Isometry3d& pose, const Input& in)
{
    const double gate_sq = in.gate * in.gate;
    double sum_sq = 0;
    std::size_t matched = 0;
    for(const auto& point : query.points)
    {
        std::size_t nearest;
        double squared;
        if(tree.nearest_neighbor_search(pose.matrix() * point, &nearest, &squared) && squared <= gate_sq)
        {
            ++matched;
            sum_sq += squared;
        }
    }
    const double unmatched_cost = (query.size() - matched) * gate_sq;
    return {pose, in.axis.dot(pose.translation()), static_cast<double>(matched) / query.size(),
            matched ? std::sqrt(sum_sq / matched) : inf,
            std::sqrt((sum_sq + unmatched_cost) / query.size())};
}

void report(const Cloud::Ptr& historical, const Cloud::Ptr& query, const Input& in)
{
    const Tree target_tree(historical), source_tree(query);
    small_gicp::estimate_covariances(*historical, target_tree, min_points);
    small_gicp::estimate_covariances(*query, source_tree, min_points);
    small_gicp::RegistrationSetting setting;
    setting.num_threads = 1;
    setting.max_iterations = 40;
    setting.max_correspondence_distance = in.gate;

    const double center = in.axis.dot(in.seed.translation());
    const double radius = in.steps * in.step;
    double max_overlap = 0;
    std::vector<Fit> fits;
    for(int i = -in.steps; i <= in.steps; ++i)
    {
        Eigen::Isometry3d seed = in.seed;
        seed.translation() += (i * in.step) * in.axis;
        const auto initial = score(target_tree, *query, seed, in);
        max_overlap = std::max(max_overlap, initial.overlap);
        if(initial.overlap == 0) continue;

        const auto result = small_gicp::align(*historical, *query, target_tree, seed, setting);
        if(!result.T_target_source.matrix().allFinite()) continue;
        const auto fit = score(target_tree, *query, result.T_target_source, in);
        if(std::abs(fit.displacement - center) > radius) continue;
        max_overlap = std::max(max_overlap, fit.overlap);
        if(result.converged && fit.overlap >= min_overlap && fit.inlier_rmse <= 0.5 * in.gate)
            fits.push_back(fit);
    }

    std::cout << std::setprecision(17) << "max_query_overlap=" << max_overlap << '\n';
    if(fits.empty())
    {
        std::cout << "status=rejected\nreason="
                  << (max_overlap < min_overlap ? "insufficient_overlap" : "no_converged_fit") << '\n';
        return;
    }
    const auto& best = *std::min_element(fits.begin(), fits.end(), [](const Fit& a, const Fit& b) {
        return a.truncated_rmse < b.truncated_rmse;
    });
    double alternative = inf;
    for(const auto& fit : fits)
        if(std::abs(fit.displacement - best.displacement) >= in.separation)
            alternative = std::min(alternative, fit.truncated_rmse);
    // Recompute correspondences on both sides even when every restart reaches the same local fit.
    for(const double shift : {-in.separation, in.separation})
    {
        if(std::abs(best.displacement + shift - center) > radius) continue;
        Eigen::Isometry3d probe = best.pose;
        probe.translation() += shift * in.axis;
        const auto tested = score(target_tree, *query, probe, in);
        if(tested.overlap >= min_overlap)
            alternative = std::min(alternative, tested.truncated_rmse);
    }

    std::cout << "best_query_overlap=" << best.overlap << '\n'
              << "best_inlier_rmse_m=" << best.inlier_rmse << '\n'
              << "best_truncated_rmse_m=" << best.truncated_rmse << '\n'
              << "alternative_truncated_rmse_m=";
    if(std::isfinite(alternative)) std::cout << alternative << '\n';
    else std::cout << "N/A\n";

    if(alternative <= best.truncated_rmse + 0.1 * in.gate)
        std::cout << "status=rejected\nreason=weak_axis_ambiguity\n";
    else if(std::abs(best.displacement - center) + in.separation > radius)
        std::cout << "status=rejected\nreason=weak_axis_search_boundary\n";
    else
        std::cout << "status=candidate_unreviewed\ncandidate_displacement_m=" << best.displacement << '\n';
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        if(argc != 17)
            throw std::runtime_error("Usage: offline_recovery_candidate HISTORICAL.pcd QUERY.pcd "
                                     "AX AY AZ TX TY TZ QX QY QZ QW GATE_M STEP_M STEPS_EACH_SIDE SEPARATION_M");
        const auto options = input(argv);
        const auto historical = load(argv[1]);
        const auto query = load(argv[2]);
        report(historical, query, options);
        return 0;
    }
    catch(const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}