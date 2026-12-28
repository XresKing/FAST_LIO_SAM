#include "pgo_measurements.hpp"
#include "pose_graph.hpp"
#include <gtest/gtest.h>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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

KeyFrameData makeBoxKf(double stamp, std::uint64_t frame_id, const Eigen::Isometry3d& odom_pose)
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
    kf.geometry.valid = true;
    kf.geometry.stamp = stamp;
    kf.geometry.frame_id = frame_id;
    return kf;
}

TEST(V0617LoopPerfAndCov, TravelArcAndDetourGateBlocksSelfTailAndAdmitsTrueLoop)
{
    const std::string dir = "/tmp/test_v0617_travel_gate_" + std::to_string(std::rand());
    std::filesystem::remove_all(dir);

    auto makeBaseCfg = [&](const std::string& sub) {
        PgoConfig cfg;
        cfg.enabled = true;
        cfg.enable_loop_factors = true;
        cfg.deterministic_loop_mode = true;
        cfg.enable_mu_loop_covariance = true;
        cfg.enable_adjoint_loop_covariance = true;
        cfg.loop_enable_consistency_gate = false;
        cfg.loop_mu_min_thresh = 0.0001;
        cfg.loop_min_norm_eig_ratio = 0.0001;
        cfg.loop_min_index_gap = 2;
        cfg.loop_min_time_gap = 30.0;
        cfg.loop_search_radius = 15.0;
        cfg.loop_min_travel_m = 15.0;
        cfg.loop_min_detour_ratio = 1.8;
        cfg.loop_submap_half_width = 0;
        cfg.keyframe_voxel_leaf = 0.0;
        cfg.gicp_voxel_leaf = 0.05;
        cfg.icp_min_inliers = 100;
        cfg.diagnostics_directory = dir + "/" + sub;
        std::filesystem::create_directories(cfg.diagnostics_directory);
        return cfg;
    };

    // Case 1: Slow straight-line self-tail (dt=35s, dist=12m, arc=12m, detour=1.0) -> 0 GICP calls.
    {
        PgoBackend backend(makeBaseCfg("tail"));
        backend.start();
        for(int i = 0; i <= 3; ++i)
        {
            Eigen::Isometry3d p = Eigen::Isometry3d::Identity();
            p.translation().x() = 4.0 * i;
            ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(1.0 + 12.0 * i, static_cast<std::uint64_t>(i + 1), p)));
        }
        backend.stop();
        EXPECT_EQ(backend.gicpCallCount(), 0u);
    }

    // Case 2: True detour loop (0 -> 10,0 -> 10,10 -> 0,10 -> 0,0.02): arc=40m, dist=0.02m -> verified loop.
    {
        PgoBackend backend(makeBaseCfg("loop"));
        backend.start();
        const std::vector<Eigen::Vector3d> pts = {
            {0.0, 0.0, 0.0}, {10.0, 0.0, 0.0}, {10.0, 10.0, 0.0},
            {0.0, 10.0, 0.0}, {0.0, 0.02, 0.0}};
        for(std::size_t i = 0; i < pts.size(); ++i)
        {
            Eigen::Isometry3d p = Eigen::Isometry3d::Identity();
            p.translation() = pts[i];
            ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(1.0 + 10.0 * i, static_cast<std::uint64_t>(i + 1), p)));
        }
        backend.stop();
        EXPECT_GE(backend.gicpCallCount(), 1u);
        PgoSnapshot snap;
        ASSERT_TRUE(backend.getSnapShot(snap));
        EXPECT_GE(snap.loop_constraints.size(), 1u);
    }
    std::filesystem::remove_all(dir);
}

TEST(V0617LoopPerfAndCov, SparseWindowAndTargetCacheProduceConsistentRegistration)
{
    const std::string dir = "/tmp/test_v0617_cache_" + std::to_string(std::rand());
    std::filesystem::remove_all(dir);

    PgoConfig cfg;
    cfg.enabled = true;
    cfg.enable_loop_factors = true;
    cfg.deterministic_loop_mode = true;
    cfg.enable_mu_loop_covariance = true;
    cfg.enable_adjoint_loop_covariance = true;
    cfg.loop_use_macro_patch_divisor = true;
    cfg.loop_mu_min_thresh = 0.0001;
    cfg.loop_min_norm_eig_ratio = 0.0001;
    cfg.loop_min_index_gap = 2;
    cfg.loop_min_time_gap = 0.0;
    cfg.loop_search_radius = 15.0;
    cfg.loop_min_travel_m = 0.0;
    cfg.loop_min_detour_ratio = 0.0;
    cfg.loop_submap_half_width = 1;
    cfg.loop_cooldown_kfs = 0;
    cfg.keyframe_voxel_leaf = 0.1;
    cfg.gicp_voxel_leaf = 0.3;
    cfg.icp_min_inliers = 100;
    cfg.diagnostics_directory = dir;
    std::filesystem::create_directories(dir);

    PgoBackend backend(cfg);
    backend.start();
    // Repeated revisits hit the exact same target submap cache entry multiple times.
    for(int i = 0; i < 6; ++i)
    {
        Eigen::Isometry3d p = Eigen::Isometry3d::Identity();
        p.translation().x() = 0.02 * (i % 2);
        ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(1.0 + i * 1.0, static_cast<std::uint64_t>(i + 1), p)));
    }
    backend.stop();

    PgoSnapshot snap;
    ASSERT_TRUE(backend.getSnapShot(snap));
    EXPECT_GE(snap.loop_constraints.size(), 1u);
    for(const auto& lc : snap.loop_constraints)
    {
        EXPECT_TRUE(lc.verified);
        EXPECT_GT(lc.macro_patch_count, 0);
        EXPECT_LT(lc.relative_pose.translation().norm(), 0.2);
    }
    const auto trows = readCsvDict(dir + "/pgo_timing_summary.csv");
    ASSERT_EQ(trows.size(), 1u);
    EXPECT_GE(std::stoi(trows[0].at("gicp_calls")), 1);
    std::filesystem::remove_all(dir);
}

TEST(V0617LoopPerfAndCov, MacroPatchLoopCovarianceScalesWithAngularCoverage)
{
    pgo::Matrix6 A;
    A << 40.0, 2.0, -1.0, 1.5, -0.8, 0.5,
          2.0, 35.0, 1.5, -0.6, 1.2, -0.3,
         -1.0, 1.5, 28.0, 0.4, -0.5, 1.1,
          1.5, -0.6, 0.4, 2.5, 0.2, -0.1,
         -0.8, 1.2, -0.5, 0.2, 2.1, 0.15,
          0.5, -0.3, 1.1, -0.1, 0.15, 1.8;
    const pgo::Matrix6 H = A * A.transpose();

    pgo::LoopCovarianceConfig narrow_cfg;
    narrow_cfg.sigma_min = 0.02;
    narrow_cfg.sigma_max = 0.50;
    narrow_cfg.cosource_sigma_scale = 1.5;
    narrow_cfg.fitness_var_divisor = 6.0; // narrow angular sector

    pgo::LoopCovarianceConfig wide_cfg = narrow_cfg;
    wide_cfg.fitness_var_divisor = 48.0; // full-sphere angular coverage

    const auto narrow_res = pgo::computeNormalizedLoopCovariance(H, 4.0, 0.04, narrow_cfg);
    const auto wide_res = pgo::computeNormalizedLoopCovariance(H, 4.0, 0.04, wide_cfg);
    ASSERT_TRUE(narrow_res.valid);
    ASSERT_TRUE(wide_res.valid);
    EXPECT_GT(narrow_res.covariance.trace(), wide_res.covariance.trace() * 3.0);
}
} // namespace
