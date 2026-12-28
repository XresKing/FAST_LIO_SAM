#include "pgo_measurements.hpp"
#include "pose_graph.hpp"
#include <ikd-Tree/ikd_Tree.h>
#include <gtest/gtest.h>
#include <gtsam/geometry/Pose3.h>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace
{
std::vector<std::unordered_map<std::string, std::string>> readCsvDict(const std::string& path)
{
    std::vector<std::unordered_map<std::string, std::string>> out;
    std::ifstream in(path);
    std::string header_line;
    if(!std::getline(in, header_line))
        return out;
    std::vector<std::string> headers;
    {
        std::stringstream ss(header_line);
        std::string col;
        while(std::getline(ss, col, ','))
            headers.push_back(col);
    }
    std::string line;
    while(std::getline(in, line))
    {
        if(line.empty())
            continue;
        std::stringstream ss(line);
        std::string col;
        std::unordered_map<std::string, std::string> row;
        std::size_t idx = 0;
        while(std::getline(ss, col, ',') && idx < headers.size())
        {
            row[headers[idx]] = col;
            ++idx;
        }
        out.push_back(std::move(row));
    }
    return out;
}

KeyFrameData makeBoxKf(double stamp, std::uint64_t frame_id, const Eigen::Isometry3d& odom_pose, double mu_val)
{
    KeyFrameData kf;
    kf.stamp = stamp;
    kf.frontend_frame_id = frame_id;
    kf.odom_pose_lidar = odom_pose;
    kf.cloud_lidar.reset(new pcl::PointCloud<PointType>());
    for(int a = -12; a <= 12; ++a)
    {
        for(int b = -12; b <= 12; ++b)
        {
            for(int plane = 0; plane < 3; ++plane)
            {
                PointType pt{};
                const float u = a * 0.13f + b * 0.003f;
                const float v = b * 0.11f + a * 0.002f;
                pt.x = plane == 0 ? 2.0f : u;
                pt.y = plane == 1 ? 2.5f : v;
                pt.z = plane == 2 ? -1.5f : (plane == 0 ? u : v);
                kf.cloud_lidar->push_back(pt);
            }
        }
    }
    kf.imu_T_lidar.setIdentity();
    kf.degen_valid = true;
    kf.lambda_t << 0.05, 0.20, 0.40;
    kf.V_t_lidar = Eigen::Matrix3d::Identity();
    kf.geometry.valid = true;
    kf.geometry.stamp = stamp;
    kf.geometry.frame_id = frame_id;
    kf.geometry.mu_valid = true;
    kf.geometry.mu.setConstant(mu_val);
    kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
    kf.geometry.information_imu = pgo::Matrix6::Identity() * mu_val;
    kf.gravity.valid = true;
    kf.gravity.stamp = stamp;
    kf.gravity.first_imu_stamp = stamp - 0.09;
    kf.gravity.last_imu_stamp = stamp - 0.005;
    kf.gravity.frame_id = frame_id;
    kf.gravity.samples = 18;
    kf.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, 9.81);
    kf.gravity.acc_norm_mean = 9.81;
    kf.gravity.acc_norm_std = 0.03;
    kf.gravity.gyr_norm_max = 0.02;
    kf.gravity.kinematics_valid = true;
    kf.gravity.speed_mps = 0.02;
    kf.gravity.scan_dt_sec = 0.10;
    return kf;
}

TEST(P1ConsistencyAndDeterminism, PreUpdateInnovationNisMatchesChi2Distribution)
{
    std::mt19937 rng(42);
    std::normal_distribution<double> nd(0.0, 1.0);
    constexpr int kN = 2000;

    // 2-DoF test
    Eigen::Matrix2d A2;
    A2 << 1.5, 0.4, -0.3, 0.8;
    const Eigen::Matrix2d S2 = A2 * A2.transpose();
    double sum2 = 0.0;
    int in99_2 = 0;
    for(int i = 0; i < kN; ++i)
    {
        const Eigen::Vector2d z(nd(rng), nd(rng));
        const Eigen::Vector2d nu = A2 * z;
        const double nis = pgo::computeInnovationNis<2>(nu, S2);
        ASSERT_TRUE(std::isfinite(nis));
        sum2 += nis;
        if(nis <= pgo::chi2Threshold99(2)) ++in99_2;
    }
    EXPECT_NEAR(sum2 / kN, 2.0, 0.2);
    EXPECT_GE(static_cast<double>(in99_2) / kN, 0.97);

    // 6-DoF test
    pgo::Matrix6 A6 = pgo::Matrix6::Identity();
    for(int r = 0; r < 6; ++r)
        for(int c = 0; c <= r; ++c)
            A6(r, c) = (r == c ? 1.2 : 0.15 * ((r + c) % 2 ? 1.0 : -1.0));
    const pgo::Matrix6 S6 = A6 * A6.transpose();
    double sum6 = 0.0;
    int in99_6 = 0;
    for(int i = 0; i < kN; ++i)
    {
        Eigen::Matrix<double, 6, 1> z;
        for(int k = 0; k < 6; ++k) z(k) = nd(rng);
        const Eigen::Matrix<double, 6, 1> nu = A6 * z;
        const double nis = pgo::computeInnovationNis<6>(nu, S6);
        ASSERT_TRUE(std::isfinite(nis));
        sum6 += nis;
        if(nis <= pgo::chi2Threshold99(6)) ++in99_6;
    }
    EXPECT_NEAR(sum6 / kN, 6.0, 0.6);
    EXPECT_GE(static_cast<double>(in99_6) / kN, 0.97);
}

TEST(P1ConsistencyAndDeterminism, LeverArmPositionCovarianceMatchesFiniteDifferences)
{
    const Eigen::Matrix3d R_wl =
        (Eigen::AngleAxisd(0.72, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(-0.31, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.19, Eigen::Vector3d::UnitX())).toRotationMatrix();
    const Eigen::Vector3d t_wl(3.0, -4.0, 1.5);
    const Eigen::Vector3d l_lidar(0.03, -0.60, -0.37); // GEODE Leica lever-arm scale

    const gtsam::Pose3 T_wl(gtsam::Rot3(R_wl), t_wl);
    Eigen::Matrix<double, 3, 6> J_num;
    const double eps = 1e-7;
    for(int c = 0; c < 6; ++c)
    {
        gtsam::Vector6 d = gtsam::Vector6::Zero();
        d(c) = eps;
        const gtsam::Pose3 Tp = T_wl.retract(d);
        const gtsam::Pose3 Tm = T_wl.retract(-d);
        const Eigen::Vector3d pp = Tp.translation() + Tp.rotation().matrix() * l_lidar;
        const Eigen::Vector3d pm = Tm.translation() + Tm.rotation().matrix() * l_lidar;
        J_num.col(c) = (pp - pm) / (2.0 * eps);
    }

    pgo::Matrix6 B;
    B << 0.05, 0.01, -0.005, 0.02, -0.01, 0.008,
         0.01, 0.04, 0.006, -0.01, 0.03, -0.007,
        -0.005, 0.006, 0.06, 0.008, -0.004, 0.02,
         0.02, -0.01, 0.008, 0.15, 0.02, -0.01,
        -0.01, 0.03, -0.004, 0.02, 0.12, 0.015,
         0.008, -0.007, 0.02, -0.01, 0.015, 0.10;
    const pgo::Matrix6 P6 = B * B.transpose();
    const Eigen::Matrix3d P_exact = pgo::transformEvalPointPositionCovariance(R_wl, l_lidar, P6);
    const Eigen::Matrix3d P_num = J_num * P6 * J_num.transpose();
    EXPECT_TRUE(P_exact.isApprox(P_num, 1e-7));
}

TEST(P1ConsistencyAndDeterminism, WeakAxisNeesProjectsOntoWeakDirectionCorrectly)
{
    Eigen::Matrix3d P = Eigen::Matrix3d::Zero();
    P.diagonal() << 1.0, 0.01, 0.01; // 100x wider along x (weak axis)
    const Eigen::Vector3d err_x(1.0, 0.0, 0.0);
    const Eigen::Vector3d err_y(0.0, 0.1, 0.0);

    EXPECT_NEAR(pgo::computeWeakAxisNees(err_x, P, Eigen::Vector3d::UnitX()), 1.0, 1e-12);
    EXPECT_NEAR(pgo::computeWeakAxisNees(err_x, P, Eigen::Vector3d::UnitY()), 0.0, 1e-12);
    EXPECT_NEAR(pgo::computeWeakAxisNees(err_y, P, Eigen::Vector3d::UnitY()), 1.0, 1e-12);
    EXPECT_TRUE(std::isnan(pgo::computeWeakAxisNees(err_x, P, Eigen::Vector3d::Zero())));
}

TEST(P1ConsistencyAndDeterminism, PgoBackendExportsPoseCov6AndPreUpdateNis)
{
    char pattern[] = "/tmp/fastlio_p1_cov6_XXXXXX";
    const char* tmp = mkdtemp(pattern);
    ASSERT_NE(tmp, nullptr);
    const std::string dir(tmp);

    PgoConfig cfg;
    cfg.enabled = true;
    cfg.enable_gravity_factors = true;
    cfg.gravity_model_mode = "static";
    cfg.gravity_consensus_frames = 1;
    cfg.enable_mu_gravity_gating = true;
    cfg.gravity_mu_hard_cutoff = 50.0;
    cfg.enable_loop_factors = true;
    cfg.enable_mu_loop_covariance = true;
    cfg.enable_adjoint_loop_covariance = true;
    cfg.loop_enable_consistency_gate = true;
    cfg.loop_max_chi2 = 25.0;
    cfg.loop_min_norm_eig_ratio = 0.001;
    cfg.loop_mu_min_thresh = 0.001;
    cfg.loop_min_index_gap = 1;
    cfg.loop_min_time_gap = 0.0;
    cfg.loop_submap_half_width = 0;
    cfg.keyframe_voxel_leaf = 0.0;
    cfg.gicp_voxel_leaf = 0.05;
    cfg.icp_min_inliers = 100;
    cfg.diagnostics_directory = dir;

    {
        PgoBackend backend(cfg);
        backend.start();
        Eigen::Isometry3d p0 = Eigen::Isometry3d::Identity();
        Eigen::Isometry3d p1 = Eigen::Isometry3d::Identity();
        p1.translation() << 0.05, -0.04, 0.03;
        Eigen::Isometry3d p2 = Eigen::Isometry3d::Identity();
        p2.translation() << 0.08, -0.03, 0.02;
        ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(1.0, 1, p0, 5.0)));
        ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(2.0, 2, p1, 5.0)));
        ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(3.0, 3, p2, 5.0)));
        backend.stop();
    }

    const auto c6 = readCsvDict(dir + "/pgo_final_pose_cov6.csv");
    ASSERT_EQ(c6.size(), 3u);
    for(const auto& r : c6)
    {
        pgo::Matrix6 P6;
        for(int ri = 0; ri < 6; ++ri)
            for(int ci = ri; ci < 6; ++ci)
                P6(ri, ci) = P6(ci, ri) = std::stod(r.at("p" + std::to_string(ri) + std::to_string(ci)));
        ASSERT_TRUE(P6.allFinite());
        EXPECT_EQ(Eigen::LLT<pgo::Matrix6>(P6).info(), Eigen::Success);
        EXPECT_TRUE(std::isfinite(std::stod(r.at("vt0_wx"))));
    }
    const auto tr = readCsvDict(dir + "/pgo_timing_summary.csv");
    ASSERT_EQ(tr.size(), 1u);
    EXPECT_GE(std::stoi(tr[0].at("grav_nis_count")), 1);
    EXPECT_GE(std::stoi(tr[0].at("loop_nis_count")), 1);
    EXPECT_GE(std::stoi(tr[0].at("pre_nis_count")), 2);
    std::filesystem::remove_all(dir);
}

TEST(P1ConsistencyAndDeterminism, SyncIkdTreeRebuildProducesDeterministicNearestNeighbors)
{
    auto buildAndQuery = []() {
        auto tree = std::make_unique<KD_TREE<PointType>>(0.5f, 0.6f, 0.2f);
        tree->set_sync_rebuild(true);
        KD_TREE<PointType>::PointVector pts;
        for(int i = 0; i < 2200; ++i)
        {
            PointType p{};
            p.x = static_cast<float>((i % 25) * 0.4);
            p.y = static_cast<float>(((i / 25) % 25) * 0.4);
            p.z = static_cast<float>((i / 625) * 0.4);
            pts.push_back(p);
        }
        tree->Build(pts);
        BoxPointType box{};
        box.vertex_min[0] = 0.0f; box.vertex_max[0] = 3.0f;
        box.vertex_min[1] = 0.0f; box.vertex_max[1] = 3.0f;
        box.vertex_min[2] = -1.0f; box.vertex_max[2] = 5.0f;
        std::vector<BoxPointType> boxes{box};
        tree->Delete_Point_Boxes(boxes);

        PointType q{};
        q.x = 5.1f; q.y = 4.9f; q.z = 0.35f;
        KD_TREE<PointType>::PointVector nn;
        std::vector<float> dists;
        tree->Nearest_Search(q, 5, nn, dists);
        return std::make_pair(nn, dists);
    };

    const auto r1 = buildAndQuery();
    const auto r2 = buildAndQuery();
    ASSERT_EQ(r1.first.size(), 5u);
    ASSERT_EQ(r1.first.size(), r2.first.size());
    for(std::size_t i = 0; i < r1.first.size(); ++i)
    {
        EXPECT_FLOAT_EQ(r1.first[i].x, r2.first[i].x);
        EXPECT_FLOAT_EQ(r1.first[i].y, r2.first[i].y);
        EXPECT_FLOAT_EQ(r1.first[i].z, r2.first[i].z);
        EXPECT_FLOAT_EQ(r1.second[i], r2.second[i]);
    }
}

TEST(P1ConsistencyAndDeterminism, PosteriorOdomResidualVsPreUpdateNisDistinction)
{
    char pattern[] = "/tmp/fastlio_p1_pure_odom_XXXXXX";
    const char* tmp = mkdtemp(pattern);
    ASSERT_NE(tmp, nullptr);
    const std::string dir(tmp);

    PgoConfig cfg;
    cfg.enabled = true;
    cfg.enable_gravity_factors = false;
    cfg.enable_loop_factors = false;
    cfg.diagnostics_directory = dir;

    {
        PgoBackend backend(cfg);
        backend.start();
        for(int i = 0; i < 4; ++i)
        {
            Eigen::Isometry3d p = Eigen::Isometry3d::Identity();
            p.translation().x() = 2.0 * i;
            ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(1.0 + i, static_cast<std::uint64_t>(i + 1), p, 10.0)));
        }
        backend.stop();
        const auto post_res = backend.computeOdomNisSummary(0);
        EXPECT_EQ(post_res.count, 3u);
        EXPECT_LT(post_res.mean, 1e-3); // posterior residual trivially ~0 on unconstrained chain
    }

    const auto tr = readCsvDict(dir + "/pgo_timing_summary.csv");
    ASSERT_EQ(tr.size(), 1u);
    EXPECT_EQ(tr[0].at("pre_nis_count"), "0"); // honestly reports zero competing pre-update checks
    std::filesystem::remove_all(dir);
}
} // namespace
