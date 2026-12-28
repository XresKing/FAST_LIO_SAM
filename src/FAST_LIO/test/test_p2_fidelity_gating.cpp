#include <gtest/gtest.h>

#include "c2_map_gate.hpp"
#include "pgo_measurements.hpp"
#include "pose_graph.hpp"
#include "structural_priors.hpp"

#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>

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
constexpr double kG = 9.81;

std::string makeTempDir(const char* prefix)
{
    std::string pattern = std::string("/tmp/") + prefix + "_XXXXXX";
    char* tmp = mkdtemp(&pattern[0]);
    if(!tmp)
        return {};
    return std::string(tmp);
}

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

pcl::PointCloud<PointType>::Ptr makeBoxCloud()
{
    pcl::PointCloud<PointType>::Ptr cloud(new pcl::PointCloud<PointType>());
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
                cloud->push_back(pt);
            }
        }
    }
    return cloud;
}

pcl::PointCloud<pcl::PointXYZINormal>::Ptr makeCorridorCloud(double yaw_rad = 0.0, double y_shift = 0.0)
{
    pcl::PointCloud<pcl::PointXYZINormal>::Ptr c(new pcl::PointCloud<pcl::PointXYZINormal>());
    const double cy = std::cos(yaw_rad);
    const double sy = std::sin(yaw_rad);
    for(double x = -3.0; x <= 3.0; x += 0.25)
    {
        for(double z = -1.2; z <= 2.4; z += 0.25)
        {
            for(const double y0 : {-2.5, 2.5})
            {
                pcl::PointXYZINormal p{};
                const double xl = x;
                const double yl = y0 + y_shift;
                p.x = static_cast<float>(cy * xl - sy * yl);
                p.y = static_cast<float>(sy * xl + cy * yl);
                p.z = static_cast<float>(z);
                p.intensity = 20.0f;
                c->push_back(p);
            }
        }
    }
    return c;
}

pgo::GravityObservation makeStaticGravityObs(double stamp, std::uint64_t frame_id)
{
    pgo::GravityObservation obs;
    obs.valid = true;
    obs.stamp = stamp;
    obs.first_imu_stamp = stamp - 0.09;
    obs.last_imu_stamp = stamp - 0.005;
    obs.frame_id = frame_id;
    obs.samples = 18;
    obs.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, kG);
    obs.acc_norm_mean = kG;
    obs.acc_norm_std = 0.03;
    obs.gyr_norm_max = 0.02;
    obs.kinematics_valid = true;
    obs.speed_mps = 0.02;
    obs.scan_dt_sec = 0.10;
    obs.lin_acc_world.setZero();
    obs.lin_acc_lidar.setZero();
    obs.lin_acc_sigma_mps2 = 0.05;
    return obs;
}

KeyFrameData makeBoxKf(double stamp, std::uint64_t frame_id, const Eigen::Isometry3d& odom_pose,
                       pgo::KeyframeAction action = pgo::KeyframeAction::InsertNormal)
{
    KeyFrameData kf;
    kf.stamp = stamp;
    kf.frontend_frame_id = frame_id;
    kf.odom_pose_lidar = odom_pose;
    kf.cloud_lidar = makeBoxCloud();
    kf.imu_T_lidar.setIdentity();
    kf.degen_valid = true;
    kf.action = action;
    kf.geometry.valid = true;
    kf.geometry.stamp = stamp;
    kf.geometry.frame_id = frame_id;
    kf.geometry.mu_valid = true;
    kf.geometry.mu.setConstant(5.0);
    kf.geometry.A_prior_imu = pgo::Matrix6::Identity();
    kf.geometry.information_imu = pgo::Matrix6::Identity() * 5.0;
    return kf;
}

pgo::GeometrySnapshot makeGeo(double lam_t, double lam_r, double mu0, double mean_res, double inlier_ratio)
{
    pgo::GeometrySnapshot g;
    g.valid = true;
    g.effective_points = 400;
    g.lambda_t = Eigen::Vector3d(lam_t, 0.20, 0.25);
    g.lambda_r = Eigen::Vector3d(lam_r, 0.05, 0.08);
    g.mu_valid = true;
    g.mu = Eigen::Matrix<double, 6, 1>::Constant(mu0);
    g.information_imu = pgo::Matrix6::Identity() * std::max(0.1, mu0);
    g.A_prior_imu = pgo::Matrix6::Identity();
    g.mean_residual_m = mean_res;
    g.inlier_ratio = inlier_ratio;
    return g;
}

} // namespace

// 1. Entry/exit bridge is disabled by default in G0 and yields zero non-odom interventions.
TEST(P2FidelityGating, EntryExitBridgeDisabledByDefaultInG0)
{
    const std::string dir = makeTempDir("fastlio_p2_ee");
    ASSERT_FALSE(dir.empty());

    PgoConfig cfg;
    cfg.enabled = true;
    cfg.enable_gravity_factors = false;
    cfg.enable_loop_factors = false;
    cfg.structural.enable_plane_priors = false;
    cfg.structural.enable_inter_segment_plane_bridge = false;
    cfg.structural.enable_cylinder_priors = false;
    cfg.diagnostics_directory = dir;

    EXPECT_FALSE(cfg.enable_entry_exit_bridge);
    {
        PgoBackend backend(cfg);
        backend.start();
        Eigen::Isometry3d p0 = Eigen::Isometry3d::Identity();
        Eigen::Isometry3d p1 = Eigen::Isometry3d::Identity();
        p1.translation() << 0.5, 0.0, 0.0;
        Eigen::Isometry3d p2 = Eigen::Isometry3d::Identity();
        p2.translation() << 1.0, 0.0, 0.0;
        ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(1.0, 1, p0, pgo::KeyframeAction::InsertEntryAnchor)));
        ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(2.0, 2, p1, pgo::KeyframeAction::InsertNormal)));
        ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(3.0, 3, p2, pgo::KeyframeAction::InsertExitAnchor)));
        backend.stop();
        EXPECT_EQ(backend.nonOdomInterventions(), 0u);
    }
    std::filesystem::remove_all(dir);
}

// 2. Stationary gravity clusters insert once until both kf_gap and arc_gap are met.
TEST(P2FidelityGating, GravityStationaryClusterDeduplication)
{
    const std::string dir = makeTempDir("fastlio_p2_gdedup");
    ASSERT_FALSE(dir.empty());

    PgoConfig cfg;
    cfg.enabled = true;
    cfg.enable_gravity_factors = true;
    cfg.gravity_model_mode = "static";
    cfg.gravity_consensus_frames = 1;
    cfg.enable_mu_gravity_gating = true;
    cfg.gravity_mu_hard_cutoff = 15.0;
    cfg.gravity_min_keyframe_gap = 10;
    cfg.gravity_min_arc_gap_m = 3.0;
    cfg.enable_loop_factors = false;
    cfg.diagnostics_directory = dir;

    {
        PgoBackend backend(cfg);
        backend.start();
        // First 5 stationary frames at arc_len = 0 -> only 1 gravity factor inserted
        for(int i = 0; i < 5; ++i)
        {
            auto kf = makeBoxKf(1.0 + i, static_cast<std::uint64_t>(i + 1), Eigen::Isometry3d::Identity());
            kf.gravity = makeStaticGravityObs(kf.stamp, kf.frontend_frame_id);
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        // Advance 7 keyframes and 4.0 m (arc ok, kf gap = 11 >= 10 on last frame)
        for(int i = 5; i <= 11; ++i)
        {
            Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
            pose.translation() << (i >= 11 ? 4.0 : 0.5 * (i - 4)), 0.0, 0.0;
            auto kf = makeBoxKf(1.0 + i, static_cast<std::uint64_t>(i + 1), pose);
            kf.gravity = makeStaticGravityObs(kf.stamp, kf.frontend_frame_id);
            ASSERT_TRUE(backend.enqueueKeyframe(kf));
        }
        backend.stop();
    }

    const auto grows = readCsvDict(dir + "/gravity.csv");
    ASSERT_EQ(grows.size(), 12u);
    int inserted_cnt = 0;
    std::vector<int> inserted_ids;
    for(const auto& r : grows)
    {
        if(r.at("inserted") == "1")
        {
            ++inserted_cnt;
            inserted_ids.push_back(std::stoi(r.at("id")));
        }
    }
    EXPECT_EQ(inserted_cnt, 2);
    ASSERT_EQ(inserted_ids.size(), 2u);
    EXPECT_EQ(inserted_ids[0], 0);
    EXPECT_GE(inserted_ids[1] - inserted_ids[0], 10);
    std::filesystem::remove_all(dir);
}

// 3. Three-quantity gate must AND plane_mu_hard_cutoff instead of bypassing it.
TEST(P2FidelityGating, ThreeQuantityGateRespectsPlaneMuHardCutoff)
{
    pgo::StructuralPriorConfig cfg;
    cfg.enable_plane_priors = true;
    cfg.plane_min_track_obs = 2;
    cfg.plane_mu_hard_cutoff = 1.5;
    cfg.supervision.enable_three_quantity_gate = true;

    pgo::StructuralPriorManager manager(cfg);
    const auto cloud = makeCorridorCloud();
    const auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(1e-2));
    gtsam::ISAM2 isam;
    gtsam::Values est;

    for(int k = 0; k < 5; ++k)
    {
        const Eigen::Isometry3d pose = Eigen::Translation3d(0.8 * k, 0.0, 0.0) * Eigen::Isometry3d::Identity();
        const gtsam::Pose3 gp(gtsam::Rot3(), gtsam::Point3(0.8 * k, 0.0, 0.0));
        gtsam::NonlinearFactorGraph gk;
        gtsam::Values vk;
        vk.insert(gtsam::Symbol('x', k), gp);
        if(k == 0)
            gk.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gp, prior_noise));
        else
            gk.add(gtsam::BetweenFactor<gtsam::Pose3>(
                gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k),
                est.at<gtsam::Pose3>(gtsam::Symbol('x', k - 1)).between(gp), prior_noise));

        // DegradedHighTrust (lam_t=0.03 < 0.065), BUT min_mu=5.0 > plane_mu_hard_cutoff=1.5
        const auto geo = makeGeo(0.03, 0.02, 5.0, 0.02, 0.70);
        const auto rep = manager.processKeyframe(
            k, 0.8 * k, pose, cloud, geo, nullptr, false, isam, gk, vk, est, nullptr);
        EXPECT_EQ(rep.planes_extracted, 0);
        EXPECT_EQ(rep.plane_factors_added, 0);
        isam.update(gk, vk);
        est = isam.calculateEstimate();
    }
    EXPECT_EQ(manager.totalPlaneFactorsAdded(), 0u);
}

// 4. SmartPlaneTrack accepts clean planar wall observations and rejects high norm_res curved observations.
TEST(P2FidelityGating, SmartPlaneTrackRejectsCurvedWallHighNormRes)
{
    const auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(1e-2));
    const auto geo_deg = makeGeo(0.03, 0.005, 0.25, 0.02, 0.70);

    // Clean straight corridor: obs accepted -> factor added on k=1
    {
        pgo::StructuralPriorConfig cfg;
        cfg.enable_plane_priors = true;
        cfg.plane_min_track_obs = 2;
        cfg.plane_mu_hard_cutoff = 1.5;
        cfg.plane_max_obs_norm_res = 0.65;
        cfg.plane_max_angle_deg = 3.5;
        cfg.plane_max_dist_m = 0.10;
        cfg.supervision.enable_three_quantity_gate = true;

        pgo::StructuralPriorManager manager(cfg);
        const auto clean = makeCorridorCloud(0.0, 0.0);
        gtsam::ISAM2 isam;
        gtsam::Values est;
        int added = 0;
        for(int k = 0; k < 2; ++k)
        {
            const Eigen::Isometry3d pose = Eigen::Translation3d(0.8 * k, 0.0, 0.0) * Eigen::Isometry3d::Identity();
            const gtsam::Pose3 gp(gtsam::Rot3(), gtsam::Point3(0.8 * k, 0.0, 0.0));
            gtsam::NonlinearFactorGraph gk;
            gtsam::Values vk;
            vk.insert(gtsam::Symbol('x', k), gp);
            if(k == 0)
                gk.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gp, prior_noise));
            else
                gk.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k),
                    est.at<gtsam::Pose3>(gtsam::Symbol('x', k - 1)).between(gp), prior_noise));
            const auto rep = manager.processKeyframe(
                k, 0.8 * k, pose, clean, geo_deg, nullptr, false, isam, gk, vk, est, nullptr);
            added += rep.plane_factors_added;
            isam.update(gk, vk);
            est = isam.calculateEstimate();
        }
        EXPECT_GT(added, 0);
    }

    // Second frame wall tilted 2.5 deg and shifted 0.06 m: passes loose matching (3.5 deg, 0.10 m),
    // but exceeds plane_max_obs_norm_res=0.65 -> rejected without adding a factor.
    {
        pgo::StructuralPriorConfig cfg;
        cfg.enable_plane_priors = true;
        cfg.plane_min_track_obs = 2;
        cfg.plane_mu_hard_cutoff = 1.5;
        cfg.plane_max_obs_norm_res = 0.65;
        cfg.plane_max_angle_deg = 3.5;
        cfg.plane_max_dist_m = 0.10;
        cfg.supervision.enable_three_quantity_gate = true;

        pgo::StructuralPriorManager manager(cfg);
        const auto clean = makeCorridorCloud(0.0, 0.0);
        const auto curved = makeCorridorCloud(2.5 * M_PI / 180.0, 0.06);
        gtsam::ISAM2 isam;
        gtsam::Values est;
        int added = 0;
        for(int k = 0; k < 2; ++k)
        {
            const Eigen::Isometry3d pose = Eigen::Translation3d(0.8 * k, 0.0, 0.0) * Eigen::Isometry3d::Identity();
            const gtsam::Pose3 gp(gtsam::Rot3(), gtsam::Point3(0.8 * k, 0.0, 0.0));
            gtsam::NonlinearFactorGraph gk;
            gtsam::Values vk;
            vk.insert(gtsam::Symbol('x', k), gp);
            if(k == 0)
                gk.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gp, prior_noise));
            else
                gk.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k),
                    est.at<gtsam::Pose3>(gtsam::Symbol('x', k - 1)).between(gp), prior_noise));
            const auto rep = manager.processKeyframe(
                k, 0.8 * k, pose, (k == 0 ? clean : curved), geo_deg, nullptr, false, isam, gk, vk, est, nullptr);
            added += rep.plane_factors_added;
            isam.update(gk, vk);
            est = isam.calculateEstimate();
        }
        EXPECT_EQ(added, 0);
    }
}

// 5. Loop cooldown suppresses consecutive overlapping submap loop insertions.
TEST(P2FidelityGating, LoopCooldownSuppressesOverlappingSubmapLoops)
{
    const std::string dir = makeTempDir("fastlio_p2_lcool");
    ASSERT_FALSE(dir.empty());

    PgoConfig cfg;
    cfg.enabled = true;
    cfg.enable_loop_factors = true;
    cfg.deterministic_loop_mode = true;
    cfg.enable_mu_loop_covariance = true;
    cfg.enable_adjoint_loop_covariance = true;
    cfg.loop_enable_consistency_gate = true;
    cfg.loop_max_chi2 = 25.0;
    cfg.loop_min_norm_eig_ratio = 0.001;
    cfg.loop_mu_min_thresh = 0.001;
    cfg.loop_min_info_gain = 0.0;
    cfg.loop_cooldown_kfs = 10;
    cfg.loop_sigma_min = 0.05;
    cfg.loop_sigma_max = 1.0;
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
        for(int i = 0; i < 15; ++i)
        {
            Eigen::Isometry3d p = Eigen::Isometry3d::Identity();
            p.translation() << 0.02 * (i % 2), 0.0, 0.0;
            ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(1.0 + i, static_cast<std::uint64_t>(i + 1), p)));
        }
        backend.stop();

        PgoSnapshot snap;
        ASSERT_TRUE(backend.getSnapShot(snap));
        ASSERT_GE(snap.loop_constraints.size(), 2u);
        for(std::size_t i = 1; i < snap.loop_constraints.size(); ++i)
        {
            EXPECT_GE(snap.loop_constraints[i].source_id - snap.loop_constraints[i - 1].source_id, 10u);
        }
    }
    std::filesystem::remove_all(dir);
}

namespace
{
pcl::PointCloud<pcl::PointXYZINormal>::Ptr makeFloorCloud(double pitch_rad = 0.0, double z_shift = 0.0)
{
    pcl::PointCloud<pcl::PointXYZINormal>::Ptr c(new pcl::PointCloud<pcl::PointXYZINormal>());
    const double cp = std::cos(pitch_rad);
    const double sp = std::sin(pitch_rad);
    for(double x = -3.0; x <= 3.0; x += 0.25)
    {
        for(double y = -3.0; y <= 3.0; y += 0.25)
        {
            pcl::PointXYZINormal p{};
            const double z0 = -1.5 + z_shift;
            p.x = static_cast<float>(cp * x + sp * (z0 + 1.5));
            p.y = static_cast<float>(y);
            p.z = static_cast<float>(-sp * x + cp * (z0 + 1.5) - 1.5);
            p.intensity = 15.0f;
            c->push_back(p);
        }
    }
    return c;
}
} // namespace

// 6. Directional plane mu gate rejects orthogonal strong ground plane while admitting weak-yaw corridor walls.
TEST(P2FidelityGating, DirectionalPlaneMuGateRejectsOrthogonalStrongGroundPlane)
{
    pgo::GeometrySnapshot g;
    g.valid = true;
    g.effective_points = 400;
    g.imu_T_lidar.setIdentity();
    g.lambda_t = Eigen::Vector3d(0.02, 0.20, 0.25);
    g.lambda_r = Eigen::Vector3d(0.005, 0.05, 0.08);
    g.mu_valid = true;
    g.mu << 0.2, 0.2, 20.0, 20.0, 50.0, 50.0;
    g.A_prior_imu = pgo::Matrix6::Identity();
    g.information_imu.setZero();
    g.information_imu.diagonal() << 0.2, 20.0, 20.0, 50.0, 50.0, 0.2;
    g.mean_residual_m = 0.02;
    g.inlier_ratio = 0.70;

    const auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(1e-2));
    const Eigen::Vector3d grav_down(0.0, 0.0, -1.0);

    // Part A: Ground plane (normal [0,0,1]) has mu_plane = min(20, 50) = 20 > 1.5 -> rejected.
    {
        pgo::StructuralPriorConfig cfg;
        cfg.enable_plane_priors = true;
        cfg.plane_min_track_obs = 2;
        cfg.plane_mu_hard_cutoff = 1.5;
        cfg.enable_plane_subspace_mu_gate = true;
        cfg.supervision.enable_three_quantity_gate = true;

        pgo::StructuralPriorManager manager(cfg);
        const auto floor_cloud = makeFloorCloud(0.0, 0.0);
        gtsam::ISAM2 isam;
        gtsam::Values est;
        for(int k = 0; k < 3; ++k)
        {
            const Eigen::Isometry3d pose = Eigen::Translation3d(0.8 * k, 0.0, 0.0) * Eigen::Isometry3d::Identity();
            const gtsam::Pose3 gp(gtsam::Rot3(), gtsam::Point3(0.8 * k, 0.0, 0.0));
            gtsam::NonlinearFactorGraph gk;
            gtsam::Values vk;
            vk.insert(gtsam::Symbol('x', k), gp);
            if(k == 0)
                gk.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gp, prior_noise));
            else
                gk.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k),
                    est.at<gtsam::Pose3>(gtsam::Symbol('x', k - 1)).between(gp), prior_noise));
            const auto rep = manager.processKeyframe(
                k, 0.8 * k, pose, floor_cloud, g, &grav_down, false, isam, gk, vk, est, nullptr);
            EXPECT_EQ(rep.plane_factors_added, 0);
            isam.update(gk, vk);
            est = isam.calculateEstimate();
        }
        EXPECT_EQ(manager.totalPlaneFactorsAdded(), 0u);
    }

    // Part B: Corridor walls (normal [0,+-1,0]) span weak yaw (mu_yaw = 0.2 <= 1.5) -> admitted.
    {
        pgo::StructuralPriorConfig cfg;
        cfg.enable_plane_priors = true;
        cfg.plane_min_track_obs = 2;
        cfg.plane_mu_hard_cutoff = 1.5;
        cfg.enable_plane_subspace_mu_gate = true;
        cfg.supervision.enable_three_quantity_gate = true;

        pgo::StructuralPriorManager manager(cfg);
        const auto wall_cloud = makeCorridorCloud(0.0, 0.0);
        gtsam::ISAM2 isam;
        gtsam::Values est;
        int added = 0;
        for(int k = 0; k < 3; ++k)
        {
            const Eigen::Isometry3d pose = Eigen::Translation3d(0.8 * k, 0.0, 0.0) * Eigen::Isometry3d::Identity();
            const gtsam::Pose3 gp(gtsam::Rot3(), gtsam::Point3(0.8 * k, 0.0, 0.0));
            gtsam::NonlinearFactorGraph gk;
            gtsam::Values vk;
            vk.insert(gtsam::Symbol('x', k), gp);
            if(k == 0)
                gk.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gp, prior_noise));
            else
                gk.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k),
                    est.at<gtsam::Pose3>(gtsam::Symbol('x', k - 1)).between(gp), prior_noise));
            const auto rep = manager.processKeyframe(
                k, 0.8 * k, pose, wall_cloud, g, &grav_down, false, isam, gk, vk, est, nullptr);
            added += rep.plane_factors_added;
            isam.update(gk, vk);
            est = isam.calculateEstimate();
        }
        EXPECT_GT(added, 0);
    }
}

// 7. Uninflated planarity gate rejects undulating floor that would pass floor_sigma_scale-inflated norm_res.
TEST(P2FidelityGating, UninflatedPlanarityGateRejectsUndulatingFloor)
{
    pgo::StructuralPriorConfig cfg;
    cfg.enable_plane_priors = true;
    cfg.plane_min_track_obs = 2;
    cfg.plane_mu_hard_cutoff = 1.5;
    cfg.plane_floor_sigma_scale = 2.5;
    cfg.plane_normal_sigma_deg = 2.0;
    cfg.plane_dist_sigma_m = 0.04;
    cfg.plane_max_obs_norm_res = 0.65;
    cfg.plane_max_angle_deg = 3.5;
    cfg.plane_max_dist_m = 0.10;
    cfg.supervision.enable_three_quantity_gate = true;

    pgo::StructuralPriorManager manager(cfg);
    const auto geo_deg = makeGeo(0.03, 0.005, 0.25, 0.02, 0.70);
    const auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(1e-2));
    const Eigen::Vector3d grav_down(0.0, 0.0, -1.0);
    const auto floor0 = makeFloorCloud(0.0, 0.0);
    const auto floor1 = makeFloorCloud(2.0 * M_PI / 180.0, 0.05);

    gtsam::ISAM2 isam;
    gtsam::Values est;
    int added = 0;
    for(int k = 0; k < 2; ++k)
    {
        const Eigen::Isometry3d pose = Eigen::Translation3d(0.8 * k, 0.0, 0.0) * Eigen::Isometry3d::Identity();
        const gtsam::Pose3 gp(gtsam::Rot3(), gtsam::Point3(0.8 * k, 0.0, 0.0));
        gtsam::NonlinearFactorGraph gk;
        gtsam::Values vk;
        vk.insert(gtsam::Symbol('x', k), gp);
        if(k == 0)
            gk.add(gtsam::PriorFactor<gtsam::Pose3>(gtsam::Symbol('x', 0), gp, prior_noise));
        else
            gk.add(gtsam::BetweenFactor<gtsam::Pose3>(
                gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k),
                est.at<gtsam::Pose3>(gtsam::Symbol('x', k - 1)).between(gp), prior_noise));
        const auto rep = manager.processKeyframe(
            k, 0.8 * k, pose, (k == 0 ? floor0 : floor1), geo_deg, &grav_down, false, isam, gk, vk, est, nullptr);
        added += rep.plane_factors_added;
        isam.update(gk, vk);
        est = isam.calculateEstimate();
    }
    EXPECT_EQ(added, 0);
}

// 8. Dimensionless sub-voxel GICP fitness threshold scales with gicp_voxel_leaf^2.
TEST(P2FidelityGating, EffectiveIcpFitnessThresholdDimensionless)
{
    PgoConfig cfg;
    cfg.icp_fitness_threshold = 0.08;
    cfg.gicp_voxel_leaf = 0.30;
    cfg.icp_fitness_voxel_ratio = 0.0;
    EXPECT_DOUBLE_EQ(cfg.effectiveIcpFitnessThreshold(), 0.08);

    cfg.icp_fitness_voxel_ratio = 0.95;
    EXPECT_NEAR(cfg.effectiveIcpFitnessThreshold(), 0.95 * 0.30 * 0.95 * 0.30, 1e-12);

    cfg.gicp_voxel_leaf = 0.50;
    EXPECT_NEAR(cfg.effectiveIcpFitnessThreshold(), 0.95 * 0.50 * 0.95 * 0.50, 1e-12);
}

// 9. Uncommitted IESKF scans block map writes and normal keyframe insertion (F12).
TEST(P2FidelityGating, IeskfUncommittedBlocksMapWriteAndKeyframe)
{
    EXPECT_FALSE(map_protection::canCommitMapAndKeyframe(false, false, false));
    EXPECT_FALSE(map_protection::canCommitMapAndKeyframe(true, true, false));
    EXPECT_FALSE(map_protection::canCommitMapAndKeyframe(true, false, true));
    EXPECT_TRUE(map_protection::canCommitMapAndKeyframe(true, false, false));
}

// 10. writePoseHistory honors native_fidelity_bypass_en identically to publishReadState (F39)
//     and pgo_timing_summary.csv exposes untruncated pre-gate loop NIS columns (F21).
TEST(P2FidelityGating, WritePoseHistoryMatchesBypassNativeAndExportsPreGateNisCols)
{
    const std::string dir = makeTempDir("fastlio_p2_bypass");
    ASSERT_FALSE(dir.empty());

    PgoConfig cfg;
    cfg.enabled = true;
    cfg.native_fidelity_bypass_en = true;
    cfg.enable_gravity_factors = false;
    cfg.enable_loop_factors = false;
    cfg.structural.enable_plane_priors = false;
    cfg.structural.enable_inter_segment_plane_bridge = false;
    cfg.structural.enable_cylinder_priors = false;
    cfg.diagnostics_directory = dir;

    Eigen::Isometry3d p0 = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d p1 = Eigen::Isometry3d::Identity();
    p1.translation() << 1.25, -0.35, 0.15;
    {
        PgoBackend backend(cfg);
        backend.start();
        ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(1.0, 1, p0)));
        ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(2.0, 2, p1)));
        backend.stop();
        EXPECT_EQ(backend.nonOdomInterventions(), 0u);
    }

    const auto poses = readCsvDict(dir + "/optimized_poses.csv");
    ASSERT_GE(poses.size(), 2u);
    // Check latest batch matches exact odom poses
    const std::string last_batch = poses.back().at("batch");
    int matched = 0;
    for(const auto& row : poses)
    {
        if(row.at("batch") != last_batch) continue;
        const int fid = std::stoi(row.at("frame_id"));
        const Eigen::Vector3d pos(
            std::stod(row.at("map_lidar_x")),
            std::stod(row.at("map_lidar_y")),
            std::stod(row.at("map_lidar_z")));
        if(fid == 1)
        {
            EXPECT_NEAR((pos - p0.translation()).norm(), 0.0, 1e-9);
            ++matched;
        }
        else if(fid == 2)
        {
            EXPECT_NEAR((pos - p1.translation()).norm(), 0.0, 1e-9);
            ++matched;
        }
    }
    EXPECT_EQ(matched, 2);

    const auto trows = readCsvDict(dir + "/pgo_timing_summary.csv");
    ASSERT_EQ(trows.size(), 1u);
    EXPECT_EQ(trows[0].count("loop_nis_all_count"), 1u);
    EXPECT_EQ(trows[0].count("loop_nis_all_mean"), 1u);
    EXPECT_EQ(trows[0].count("loop_nis_all_in99_ratio"), 1u);
    EXPECT_EQ(trows[0].count("loop_nis_rej_count"), 1u);
    EXPECT_EQ(trows[0].count("loop_nis_rej_mean"), 1u);

    std::filesystem::remove_all(dir);
}

// 11. loop_fitness_var_divisor scales base GICP pose variance down to sigma_min^2 floor.
TEST(P2FidelityGating, LoopCovarianceFitnessDivisorScalesBaseVariance)
{
    const pgo::Matrix6 H = pgo::Matrix6::Identity() * 100.0;
    const double fitness = 0.08;
    pgo::LoopCovarianceConfig cfg_def;
    cfg_def.sigma_min = 0.01;
    cfg_def.sigma_max = 1.0;
    cfg_def.cosource_sigma_scale = 1.0;
    cfg_def.fitness_var_divisor = 1.0;
    const auto res_def = pgo::computeNormalizedLoopCovariance(H, 1.0, fitness, cfg_def);
    ASSERT_TRUE(res_def.valid);
    EXPECT_NEAR(res_def.covariance(3, 3), fitness, 1e-12);

    pgo::LoopCovarianceConfig cfg_div;
    cfg_div.sigma_min = 0.01;
    cfg_div.sigma_max = 1.0;
    cfg_div.cosource_sigma_scale = 1.0;
    cfg_div.fitness_var_divisor = 25.0;
    const auto res_div = pgo::computeNormalizedLoopCovariance(H, 1.0, fitness, cfg_div);
    ASSERT_TRUE(res_div.valid);
    EXPECT_NEAR(res_div.covariance(3, 3), fitness / 25.0, 1e-12);

    cfg_div.fitness_var_divisor = 10000.0;
    const auto res_floor = pgo::computeNormalizedLoopCovariance(H, 1.0, fitness, cfg_div);
    ASSERT_TRUE(res_floor.valid);
    EXPECT_NEAR(res_floor.covariance(3, 3), 0.01 * 0.01, 1e-12);
}
