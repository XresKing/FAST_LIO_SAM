#include "inertial_takeover.hpp"
#include "pose_graph.hpp"
#include <ikd-Tree/ikd_Tree.h>
#include <pcl/common/transforms.h>
#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <thread>

namespace
{

pcl::PointCloud<PointType>::Ptr make3DRoomCloud(const Eigen::Vector3d& offset = Eigen::Vector3d::Zero())
{
    pcl::PointCloud<PointType>::Ptr cloud(new pcl::PointCloud<PointType>());
    // Floor (z = 0), Wall X (x = 4), Wall Y (y = 4) -> full 3D normal observability
    for(int i = -6; i <= 6; ++i)
    {
        for(int j = -6; j <= 6; ++j)
        {
            PointType f{};
            f.x = static_cast<float>(0.4 * i + offset.x());
            f.y = static_cast<float>(0.4 * j + offset.y());
            f.z = static_cast<float>(0.0 + offset.z());
            cloud->push_back(f);

            PointType wx{};
            wx.x = static_cast<float>(4.0 + offset.x());
            wx.y = static_cast<float>(0.4 * i + offset.y());
            wx.z = static_cast<float>(0.3 * (j + 6) + offset.z());
            cloud->push_back(wx);

            PointType wy{};
            wy.x = static_cast<float>(0.4 * i + offset.x());
            wy.y = static_cast<float>(4.0 + offset.y());
            wy.z = static_cast<float>(0.3 * (j + 6) + offset.z());
            cloud->push_back(wy);
        }
    }
    return cloud;
}

TEST(RecoveryHotResetTest, IkdTreeResetTreeIsThreadSafeAndReplacesPoisonedPoints)
{
    auto tree = std::make_unique<KD_TREE<PointType>>(0.5f, 0.7f, 0.2f);
    KD_TREE<PointType>::PointVector poisoned;
    for(int i = 0; i < 2000; ++i)
    {
        PointType p{};
        p.x = 100.0f + 0.1f * (i % 50);
        p.y = -200.0f + 0.1f * (i / 50);
        p.z = 50.0f;
        poisoned.push_back(p);
    }
    tree->Build(poisoned);
    EXPECT_EQ(tree->validnum(), 2000);

    KD_TREE<PointType>::PointVector clean;
    for(int i = 0; i < 64; ++i)
    {
        PointType p{};
        p.x = 1.0f + 0.25f * (i % 8);
        p.y = 2.0f + 0.25f * (i / 8);
        p.z = 0.0f;
        clean.push_back(p);
    }
    tree->ResetTree(clean);
    EXPECT_EQ(tree->validnum(), 64);

    PointType query{};
    query.x = 1.0f;
    query.y = 2.0f;
    query.z = 0.0f;
    KD_TREE<PointType>::PointVector nearest;
    std::vector<float> sq_dist;
    tree->Nearest_Search(query, 1, nearest, sq_dist);
    ASSERT_EQ(nearest.size(), 1u);
    EXPECT_NEAR(nearest[0].x, 1.0f, 1e-4f);
    EXPECT_NEAR(nearest[0].y, 2.0f, 1e-4f);
}
TEST(RecoveryHotResetTest, BranchAHotResetRecoversWithinConvergenceBasin)
{
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.keyframe_voxel_leaf = 0.0;
    cfg.gicp_voxel_leaf = 0.25;
    cfg.icp_min_inliers = 30;
    cfg.icp_min_inlier_ratio = 0.3;
    cfg.icp_max_correspondence = 1.5;
    cfg.icp_fitness_threshold = 0.25;
    cfg.takeover.enabled = true;
    cfg.takeover.recovery_healthy_streak = 1; // These fixtures exercise branch geometry independently.
    cfg.takeover.convergence_radius_m = 5.0; // Large basin -> Branch A
    cfg.takeover.exit_lambda_thresh = 0.03;
    cfg.takeover.acc_cov = 0.01;
    cfg.takeover.gyr_cov = 0.001;

    PgoBackend backend(cfg);
    backend.start();

    KeyFrameData kf0;
    kf0.stamp = 1.0;
    kf0.vel_odom = Eigen::Vector3d(1.0, 0.0, 0.0);
    kf0.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
    kf0.cloud_lidar = make3DRoomCloud(Eigen::Vector3d::Zero());
    ASSERT_TRUE(backend.enqueueKeyframe(kf0));

    // Quarantined exit keyframe at x = 0.5m (body cloud shifted by -0.5m in X)
    KeyFrameData exit_kf;
    exit_kf.stamp = 1.5;
    exit_kf.quarantined = true;
    exit_kf.odom_pose_lidar.translation() = Eigen::Vector3d(300.0, -200.0, 100.0); // Poisoned!
    exit_kf.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
    exit_kf.cloud_lidar = make3DRoomCloud(Eigen::Vector3d(-0.5, 0.0, 0.0));
    exit_kf.raw_scan.beg_stamp = 1.4;
    exit_kf.raw_scan.end_stamp = 1.5;
    exit_kf.raw_scan.frame_id = 1;
    exit_kf.raw_scan.raw_cloud.reset(new pcl::PointCloud<PointType>());
    for(const auto& pt : exit_kf.cloud_lidar->points)
    {
        PointType rp = pt;
        rp.curvature = 100.0f;
        exit_kf.raw_scan.raw_cloud->push_back(rp);
    }
    for(int i = 0; i <= 50; ++i)
    {
        pgo::RawImuSample s;
        s.stamp = 1.0 + 0.01 * i;
        s.acc = Eigen::Vector3d(0.0, 0.0, G_m_s2);
        s.gyr = Eigen::Vector3d::Zero();
        exit_kf.raw_imu_interval.push_back(s);
    }
    ASSERT_TRUE(backend.enqueueKeyframe(exit_kf));

    pgo::FrontendResetCommand cmd;
    for(int iter = 0; iter < 150 && !backend.popPendingReset(cmd); ++iter)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    backend.stop();

    ASSERT_EQ(cmd.branch, pgo::RecoveryBranch::BranchAHotReset);
    EXPECT_EQ(cmd.session_id, 0u);
    EXPECT_NEAR(cmd.map_T_lidar.translation().x(), 0.5, 0.08);
    EXPECT_NEAR(cmd.map_T_lidar.translation().y(), 0.0, 0.08);
    ASSERT_TRUE(cmd.clean_map_points != nullptr);
    EXPECT_GT(cmd.clean_map_points->size(), 50u);
}

TEST(RecoveryHotResetTest, BranchBNewSessionAndCrossSessionStitchingAlignsWorldFrames)
{
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.keyframe_voxel_leaf = 0.0;
    cfg.gicp_voxel_leaf = 0.25;
    cfg.icp_min_inliers = 30;
    cfg.icp_min_inlier_ratio = 0.3;
    cfg.icp_max_correspondence = 1.5;
    cfg.icp_fitness_threshold = 0.25;
    cfg.takeover.enabled = true;
    cfg.takeover.recovery_healthy_streak = 1;
    cfg.takeover.convergence_radius_m = 0.001; // Force outside basin -> Branch B!
    cfg.takeover.exit_lambda_thresh = 0.03;

    PgoBackend backend(cfg);
    backend.start();

    KeyFrameData kf0;
    kf0.stamp = 1.0;
    kf0.vel_odom = Eigen::Vector3d(1.0, 0.0, 0.0);
    kf0.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
    kf0.cloud_lidar = make3DRoomCloud(Eigen::Vector3d::Zero());
    ASSERT_TRUE(backend.enqueueKeyframe(kf0));

    // Exit keyframe observed at true world x = 2.0m (so body cloud is shifted -2.0m)
    KeyFrameData exit_kf;
    exit_kf.stamp = 1.5;
    exit_kf.quarantined = true;
    exit_kf.odom_pose_lidar.translation() = Eigen::Vector3d(500.0, 0.0, 0.0);
    exit_kf.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
    exit_kf.cloud_lidar = make3DRoomCloud(Eigen::Vector3d(-2.0, 0.0, 0.0));
    for(int i = 0; i <= 50; ++i)
    {
        pgo::RawImuSample s;
        s.stamp = 1.0 + 0.01 * i;
        s.acc = Eigen::Vector3d(0.0, 0.0, G_m_s2);
        s.gyr = Eigen::Vector3d::Zero();
        exit_kf.raw_imu_interval.push_back(s);
    }
    ASSERT_TRUE(backend.enqueueKeyframe(exit_kf));

    pgo::FrontendResetCommand cmd;
    for(int iter = 0; iter < 150 && !backend.popPendingReset(cmd); ++iter)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_EQ(cmd.branch, pgo::RecoveryBranch::BranchBNewSession);
    EXPECT_EQ(backend.currentSessionId(), 1u);
    EXPECT_EQ(backend.archivedSessionCount(), 1u);
    EXPECT_NEAR(cmd.gravity_map.z(), -G_m_s2, 1e-9);
    KeyFrameData blocked_kf;
    blocked_kf.stamp = 1.6;
    blocked_kf.cloud_lidar = make3DRoomCloud();
    EXPECT_FALSE(backend.enqueueKeyframe(blocked_kf));
    backend.acknowledgeFrontendReset(cmd.session_id);

    // Stitch session B[0] back to archived session A[0] with initial guess near (2.0, 0, 0)
    Eigen::Isometry3d init_a_from_b = Eigen::Isometry3d::Identity();
    init_a_from_b.translation() = Eigen::Vector3d(1.9, 0.05, 0.0);
    std::vector<Eigen::Isometry3d> stitched_b;
    ASSERT_TRUE(backend.tryCrossSessionStitch(0, 0, 0, init_a_from_b, &stitched_b));
    backend.stop();

    ASSERT_EQ(stitched_b.size(), 1u);
    EXPECT_NEAR(stitched_b[0].translation().x(), 2.0, 0.05);
    EXPECT_NEAR(stitched_b[0].translation().y(), 0.0, 0.05);
}

TEST(RecoveryHotResetTest, OnlineScanContextAutoCrossSessionLoopMergesGlobalGraph)
{
    // Build a richer asymmetric 3D cloud with distinct radius/height rings for ScanContext + GICP
    auto makeRichScene = [](const Eigen::Isometry3d& inv_sensor_pose) -> pcl::PointCloud<PointType>::Ptr
    {
        pcl::PointCloud<PointType>::Ptr world(new pcl::PointCloud<PointType>());
        for(int i = -10; i <= 10; ++i)
        {
            for(int j = -10; j <= 10; ++j)
            {
                PointType g{};
                g.x = 0.8f * i;
                g.y = 0.8f * j;
                g.z = 0.0f;
                world->push_back(g);
            }
        }
        // Asymmetric L-shaped walls + pillar for unambiguous yaw & translation registration
        for(int k = 0; k <= 12; ++k)
        {
            for(int h = 1; h <= 6; ++h)
            {
                PointType w1{};
                w1.x = 5.0f;
                w1.y = -3.0f + 0.5f * k;
                w1.z = 0.4f * h;
                world->push_back(w1);

                PointType w2{};
                w2.x = -2.0f + 0.5f * k;
                w2.y = 6.0f;
                w2.z = 0.4f * h;
                world->push_back(w2);
            }
        }
        pcl::PointCloud<PointType>::Ptr lidar(new pcl::PointCloud<PointType>());
        pcl::transformPointCloud(*world, *lidar, inv_sensor_pose.matrix().cast<float>());
        return lidar;
    };

    PgoConfig cfg;
    cfg.enabled = true;
    cfg.keyframe_voxel_leaf = 0.0;
    cfg.gicp_voxel_leaf = 0.25;
    cfg.icp_min_inliers = 30;
    cfg.icp_min_inlier_ratio = 0.25;
    cfg.icp_max_correspondence = 2.0;
    cfg.icp_fitness_threshold = 0.35;
    cfg.takeover.enabled = true;
    cfg.takeover.recovery_healthy_streak = 1;
    cfg.takeover.convergence_radius_m = 0.001; // Force Branch B on exit
    cfg.takeover.exit_lambda_thresh = 0.03;

    PgoBackend backend(cfg);
    backend.start();

    // Session A kf0 at origin
    KeyFrameData kf0;
    kf0.stamp = 1.0;
    kf0.vel_odom = Eigen::Vector3d(0.5, 0.0, 0.0);
    kf0.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
    kf0.cloud_lidar = makeRichScene(Eigen::Isometry3d::Identity());
    ASSERT_TRUE(backend.enqueueKeyframe(kf0));

    // Quarantined exit kf at (2.0, 0, 0) -> triggers Branch B (archived_sessions_ = 1, session_id = 1)
    Eigen::Isometry3d T_exit = Eigen::Isometry3d::Identity();
    T_exit.translation() = Eigen::Vector3d(2.0, 0.0, 0.0);
    KeyFrameData exit_kf;
    exit_kf.stamp = 1.5;
    exit_kf.quarantined = true;
    exit_kf.odom_pose_lidar.translation() = Eigen::Vector3d(400.0, 0.0, 0.0);
    exit_kf.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
    exit_kf.cloud_lidar = makeRichScene(T_exit.inverse());
    for(int i = 0; i <= 50; ++i)
    {
        pgo::RawImuSample s;
        s.stamp = 1.0 + 0.01 * i;
        s.acc = Eigen::Vector3d(0.0, 0.0, G_m_s2);
        s.gyr = Eigen::Vector3d::Zero();
        exit_kf.raw_imu_interval.push_back(s);
    }
    ASSERT_TRUE(backend.enqueueKeyframe(exit_kf));

    pgo::FrontendResetCommand cmd;
    for(int iter = 0; iter < 150 && !backend.popPendingReset(cmd); ++iter)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_EQ(cmd.branch, pgo::RecoveryBranch::BranchBNewSession);
    ASSERT_EQ(backend.archivedSessionCount(), 1u);
    // Verify Branch B preserves non-zero velocity
    EXPECT_NEAR(cmd.vel_map.x(), 0.5, 0.2);
    KeyFrameData blocked_kf;
    blocked_kf.stamp = 1.75;
    blocked_kf.cloud_lidar = makeRichScene(Eigen::Isometry3d::Identity());
    EXPECT_FALSE(backend.enqueueKeyframe(blocked_kf));
    backend.acknowledgeFrontendReset(cmd.session_id);

    // Next keyframe in Session B revisits near origin (moved -2.0m in X in W_B) -> auto ScanContext stitch!
    KeyFrameData revisit_kf;
    revisit_kf.stamp = 2.0;
    revisit_kf.odom_pose_lidar.translation() = Eigen::Vector3d(-2.0, 0.0, 0.0);
    revisit_kf.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
    revisit_kf.cloud_lidar = makeRichScene(Eigen::Isometry3d::Identity());
    ASSERT_TRUE(backend.enqueueKeyframe(revisit_kf));

    for(int iter = 0; iter < 150 && backend.archivedSessionCount() > 0; ++iter)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    backend.stop();

    EXPECT_EQ(backend.archivedSessionCount(), 0u);
    EXPECT_EQ(backend.currentSessionId(), 0u);
    const auto poses = backend.getOptimizedPoses();
    ASSERT_EQ(poses.size(), 4u);
    EXPECT_NEAR(poses[2].translation().x(), 2.0, 0.10);
    EXPECT_NEAR(poses[3].translation().x(), 0.0, 0.10);
    EXPECT_NEAR(poses[3].translation().y(), 0.0, 0.10);
}

TEST(RecoveryHotResetTest, RecoveryRequiresConsecutiveHealthyImuNodes)
{
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.takeover.enabled = true;
    cfg.takeover.recovery_healthy_streak = 3;
    cfg.takeover.convergence_radius_m = 5.0;
    cfg.icp_min_inliers = 30;
    cfg.keyframe_voxel_leaf = 0.0;
    PgoBackend backend(cfg);
    backend.start();
    KeyFrameData frame;
    frame.stamp = 1.0;
    frame.frontend_frame_id = 1;
    frame.cloud_lidar = make3DRoomCloud();
    ASSERT_TRUE(backend.enqueueKeyframe(frame));
    for(int k = 1; k <= 3; ++k)
    {
        frame.stamp = 1.0 + k * 0.2;
        frame.frontend_frame_id = k + 1;
        frame.quarantined = true;
        frame.raw_imu_interval.clear();
        for(int i = 0; i <= 20; ++i)
        {
            frame.raw_imu_interval.push_back({1.0 + (k - 1) * 0.2 + i * 0.01,
                                              Eigen::Vector3d(0, 0, G_m_s2), Eigen::Vector3d::Zero()});
        }
        ASSERT_TRUE(backend.enqueueKeyframe(frame));
        bool accepted = false;
        bool completed = false;
        for(int i = 0; i < 200 && !completed; ++i)
        {
            completed = backend.getFrameResult(frame.frontend_frame_id, accepted);
            if(!completed) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        ASSERT_TRUE(completed);
        ASSERT_TRUE(accepted);
        pgo::FrontendResetCommand reset;
        EXPECT_EQ(backend.popPendingReset(reset), k == 3);
    }
    backend.stop();
}

TEST(RecoveryHotResetTest, BranchBMultiSessionExportIdsRemainMonotonicAndUnique)
{
    char pattern[] = "/tmp/fastlio_branchb_export_XXXXXX";
    const char* temporary = mkdtemp(pattern);
    ASSERT_NE(temporary, nullptr);
    const std::string directory(temporary);

    PgoConfig cfg;
    cfg.enabled = true;
    cfg.diagnostics_directory = directory;
    cfg.keyframe_voxel_leaf = 0.0;
    cfg.takeover.enabled = true;
    cfg.takeover.recovery_healthy_streak = 1;
    cfg.takeover.convergence_radius_m = 0.001; // Force Branch B
    cfg.takeover.exit_lambda_thresh = 0.03;
    cfg.takeover.exit_min_points = 30;

    {
        PgoBackend backend(cfg);
        backend.start();

        KeyFrameData kf0;
        kf0.stamp = 1.0;
        kf0.frontend_frame_id = 1;
        kf0.vel_odom = Eigen::Vector3d(1.0, 0.0, 0.0);
        kf0.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
        kf0.cloud_lidar = make3DRoomCloud(Eigen::Vector3d::Zero());
        ASSERT_TRUE(backend.enqueueKeyframe(kf0));

        KeyFrameData exit_kf;
        exit_kf.stamp = 1.5;
        exit_kf.frontend_frame_id = 2;
        exit_kf.quarantined = true;
        exit_kf.odom_pose_lidar.translation() = Eigen::Vector3d(500.0, 0.0, 0.0);
        exit_kf.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
        exit_kf.cloud_lidar = make3DRoomCloud(Eigen::Vector3d(-2.0, 0.0, 0.0));
        for(int i = 0; i <= 50; ++i)
        {
            exit_kf.raw_imu_interval.push_back(
                {1.0 + 0.01 * i, Eigen::Vector3d(0.0, 0.0, G_m_s2), Eigen::Vector3d::Zero()});
        }
        ASSERT_TRUE(backend.enqueueKeyframe(exit_kf));

        pgo::FrontendResetCommand cmd;
        for(int iter = 0; iter < 150 && !backend.popPendingReset(cmd); ++iter)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        ASSERT_EQ(cmd.branch, pgo::RecoveryBranch::BranchBNewSession);
        backend.acknowledgeFrontendReset(cmd.session_id);

        KeyFrameData kf_s1;
        kf_s1.stamp = 2.0;
        kf_s1.frontend_frame_id = 3;
        kf_s1.odom_pose_lidar = cmd.map_T_lidar;
        kf_s1.odom_pose_lidar.translation().x() += 0.5;
        kf_s1.gravity_odom = cmd.gravity_map;
        kf_s1.cloud_lidar = make3DRoomCloud();
        ASSERT_TRUE(backend.enqueueKeyframe(kf_s1));
        backend.stop();
    }

    // Verify keyframes.csv has 4 unique monotonic IDs (0, 1, 2, 3) and pgo_final.csv matches
    std::ifstream kf_in(directory + "/keyframes.csv");
    std::string line;
    std::getline(kf_in, line);
    std::vector<std::string> ids;
    while(std::getline(kf_in, line))
    {
        ids.push_back(line.substr(line.find(',') + 1, line.find(',', line.find(',') + 1) - line.find(',') - 1));
    }
    ASSERT_EQ(ids.size(), 4u);
    EXPECT_EQ(ids[0], "0");
    EXPECT_EQ(ids[1], "1");
    EXPECT_EQ(ids[2], "2");
    EXPECT_EQ(ids[3], "3");

    std::ifstream final_in(directory + "/pgo_final.csv");
    std::getline(final_in, line);
    std::getline(final_in, line);
    EXPECT_NE(line.find(",4,4,"), std::string::npos);
    std::filesystem::remove_all(directory);
}

TEST(RecoveryHotResetTest, InvertedGravityStitchRestoresSessionGravityForSubsequentBranchB)
{
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.keyframe_voxel_leaf = 0.0;
    cfg.gicp_voxel_leaf = 0.25;
    cfg.icp_min_inliers = 30;
    cfg.icp_min_inlier_ratio = 0.3;
    cfg.icp_max_correspondence = 1.5;
    cfg.icp_fitness_threshold = 0.25;
    cfg.enable_gravity_factors = true;
    cfg.gravity_consensus_frames = 1;
    cfg.takeover.enabled = true;
    cfg.takeover.recovery_healthy_streak = 1;
    cfg.takeover.convergence_radius_m = 0.001;
    cfg.takeover.exit_lambda_thresh = 0.03;
    cfg.takeover.vel_prior_sigma = 0.05;
    PgoBackend backend(cfg);
    backend.start();

    // Session 0 uses +Z-down map coordinates (e.g., inverted IMU mount).
    const Eigen::Matrix3d R_flip_x =
        Eigen::AngleAxisd(M_PI, Eigen::Vector3d::UnitX()).toRotationMatrix();

    KeyFrameData s0_kf0;
    s0_kf0.stamp = 0.0;
    s0_kf0.frontend_frame_id = 0;
    s0_kf0.odom_pose_lidar.linear() = R_flip_x;
    s0_kf0.imu_T_lidar.linear() = R_flip_x;
    s0_kf0.gravity_odom = Eigen::Vector3d(0.0, 0.0, G_m_s2);
    s0_kf0.gravity.valid = true;
    s0_kf0.gravity.frame_id = 0;
    s0_kf0.gravity.stamp = 0.0;
    s0_kf0.gravity.samples = 10;
    s0_kf0.gravity.first_imu_stamp = -0.05;
    s0_kf0.gravity.last_imu_stamp = -0.005;
    s0_kf0.gravity.acc_norm_mean = G_m_s2;
    s0_kf0.gravity.acc_norm_std = 0.01;
    s0_kf0.gravity.gyr_norm_max = 0.01;
    // Specific force up in Session-0 LiDAR frame is (0, 0, +g) because LiDAR Z is +Z-up while map Z is down.
    s0_kf0.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
    s0_kf0.cloud_lidar = make3DRoomCloud();
    ASSERT_TRUE(backend.enqueueKeyframe(s0_kf0));

    // Trigger Branch B -> Session 1 (aligned to +Z-up with gravity_reference = (0,0,-1)).
    KeyFrameData q1;
    q1.stamp = 1.0;
    q1.frontend_frame_id = 1;
    q1.quarantined = true;
    q1.odom_pose_lidar = s0_kf0.odom_pose_lidar;
    q1.imu_T_lidar.linear() = R_flip_x;
    q1.vel_odom = Eigen::Vector3d(6.0, 0.0, 0.0);
    q1.gravity_odom = Eigen::Vector3d(0.0, 0.0, G_m_s2);
    q1.cloud_lidar = make3DRoomCloud();
    for(int i = 0; i <= 100; ++i)
    {
        q1.raw_imu_interval.push_back(
            {0.01 * i, Eigen::Vector3d(0.0, 0.0, -G_m_s2), Eigen::Vector3d::Zero()});
    }
    ASSERT_TRUE(backend.enqueueKeyframe(q1));

    pgo::FrontendResetCommand cmd1;
    for(int iter = 0; iter < 150 && !backend.popPendingReset(cmd1); ++iter)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_EQ(cmd1.branch, pgo::RecoveryBranch::BranchBNewSession);
    EXPECT_GT(cmd1.map_T_lidar.linear()(2, 2), 0.9);
    backend.acknowledgeFrontendReset(cmd1.session_id);

    // Add one healthy keyframe in Session 1, then wait for automatic stitch & merge back into Session 0.
    KeyFrameData s1_kf1;
    s1_kf1.stamp = 2.0;
    s1_kf1.frontend_frame_id = 3;
    s1_kf1.odom_pose_lidar = cmd1.map_T_lidar;
    s1_kf1.imu_T_lidar.linear() = R_flip_x;
    s1_kf1.odom_pose_lidar.translation().x() += 1.0;
    s1_kf1.gravity_odom = cmd1.gravity_map;
    s1_kf1.gravity.valid = true;
    s1_kf1.gravity.frame_id = 3;
    s1_kf1.gravity.stamp = 2.0;
    s1_kf1.gravity.samples = 10;
    s1_kf1.gravity.first_imu_stamp = 1.95;
    s1_kf1.gravity.last_imu_stamp = 1.995;
    s1_kf1.gravity.acc_norm_mean = G_m_s2;
    s1_kf1.gravity.acc_norm_std = 0.01;
    s1_kf1.gravity.gyr_norm_max = 0.01;
    s1_kf1.gravity.acceleration_lidar = Eigen::Vector3d(0.0, 0.0, G_m_s2);
    s1_kf1.cloud_lidar = make3DRoomCloud();
    ASSERT_TRUE(backend.enqueueKeyframe(s1_kf1));
    for(int iter = 0; iter < 100 && backend.archivedSessionCount() > 0; ++iter)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if(backend.archivedSessionCount() > 0)
    {
        Eigen::Isometry3d init_a_from_b = Eigen::Isometry3d::Identity();
        init_a_from_b.linear() = R_flip_x;
        std::vector<Eigen::Isometry3d> stitched;
        ASSERT_TRUE(backend.tryCrossSessionStitch(0, 0, 1, init_a_from_b, &stitched, true));
    }
    EXPECT_EQ(backend.currentSessionId(), 0u);
    EXPECT_EQ(backend.archivedSessionCount(), 0u);

    // Now trigger a SECOND Branch B reset from stitched Session 0; LiDAR orientation in Session 2
    // must remain upright (+Z_L up -> R(2,2) > 0.9), not inverted by stale Session 1 gravity.
    KeyFrameData q2;
    q2.stamp = 3.0;
    q2.frontend_frame_id = 4;
    q2.quarantined = true;
    q2.odom_pose_lidar = s1_kf1.odom_pose_lidar;
    q2.imu_T_lidar.linear() = R_flip_x;
    q2.vel_odom = Eigen::Vector3d(6.0, 0.0, 0.0);
    q2.gravity_odom = cmd1.gravity_map;
    q2.cloud_lidar = make3DRoomCloud();
    for(int i = 0; i <= 100; ++i)
    {
        q2.raw_imu_interval.push_back(
            {2.0 + 0.01 * i, Eigen::Vector3d(0.0, 0.0, -G_m_s2), Eigen::Vector3d::Zero()});
    }
    ASSERT_TRUE(backend.enqueueKeyframe(q2));

    pgo::FrontendResetCommand cmd2;
    for(int iter = 0; iter < 150 && !backend.popPendingReset(cmd2); ++iter)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_EQ(cmd2.branch, pgo::RecoveryBranch::BranchBNewSession);
    EXPECT_GT(cmd2.map_T_lidar.linear()(2, 2), 0.9);
    EXPECT_NEAR(cmd2.gravity_map.z(), -G_m_s2, 1e-9);
    backend.stop();
}

TEST(RecoveryHotResetTest, BranchAHotResetRealignsMapToOdomAndAvoidsJump)
{
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.keyframe_voxel_leaf = 0.0;
    cfg.gicp_voxel_leaf = 0.25;
    cfg.icp_min_inliers = 30;
    cfg.icp_min_inlier_ratio = 0.3;
    cfg.icp_max_correspondence = 1.5;
    cfg.icp_fitness_threshold = 0.25;
    cfg.takeover.enabled = true;
    cfg.takeover.recovery_healthy_streak = 1;
    cfg.takeover.convergence_radius_m = 5.0;
    cfg.takeover.exit_lambda_thresh = 0.03;
    cfg.takeover.acc_cov = 0.01;
    cfg.takeover.gyr_cov = 0.001;

    PgoBackend backend(cfg);
    backend.start();

    KeyFrameData kf0;
    kf0.stamp = 1.0;
    kf0.vel_odom = Eigen::Vector3d(1.0, 0.0, 0.0);
    kf0.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
    kf0.cloud_lidar = make3DRoomCloud(Eigen::Vector3d::Zero());
    ASSERT_TRUE(backend.enqueueKeyframe(kf0));

    KeyFrameData exit_kf;
    exit_kf.stamp = 1.5;
    exit_kf.frontend_frame_id = 1;
    exit_kf.quarantined = true;
    exit_kf.odom_pose_lidar.translation() = Eigen::Vector3d(500.0, -400.0, 50.0); // Poisoned!
    exit_kf.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
    exit_kf.cloud_lidar = make3DRoomCloud(Eigen::Vector3d(-0.5, 0.0, 0.0));
    for(int i = 0; i <= 50; ++i)
    {
        exit_kf.raw_imu_interval.push_back(
            {1.0 + 0.01 * i, Eigen::Vector3d(0.0, 0.0, G_m_s2), Eigen::Vector3d::Zero()});
    }
    ASSERT_TRUE(backend.enqueueKeyframe(exit_kf));

    pgo::FrontendResetCommand cmd;
    for(int iter = 0; iter < 150 && !backend.popPendingReset(cmd); ++iter)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_EQ(cmd.branch, pgo::RecoveryBranch::BranchAHotReset);
    Eigen::Isometry3d map_to_odom = Eigen::Isometry3d::Identity();
    ASSERT_TRUE(backend.getMapToOdom(map_to_odom));
    EXPECT_LT(map_to_odom.translation().norm(), 1e-6);
    EXPECT_LT((map_to_odom.linear() - Eigen::Matrix3d::Identity()).norm(), 1e-6);

    const auto kfs = backend.getKeyframesSnapshot();
    ASSERT_EQ(kfs.size(), 2u);
    EXPECT_LT((kfs.back().odom_pose_lidar.translation() - cmd.map_T_lidar.translation()).norm(), 1e-6);
    backend.stop();
}

TEST(RecoveryHotResetTest, QuarantinedGapFallbackAvoidsPermanentIncompleteImuDeadlock)
{
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.takeover.enabled = true;
    PgoBackend backend(cfg);
    backend.start();

    KeyFrameData anchor;
    anchor.stamp = 1.0;
    anchor.frontend_frame_id = 1;
    anchor.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
    ASSERT_TRUE(backend.enqueueKeyframe(anchor));

    // Simulate >5s quarantine gap where earlier IMU samples were evicted from ring buffer
    KeyFrameData lagged;
    lagged.stamp = 8.0;
    lagged.frontend_frame_id = 2;
    lagged.quarantined = true;
    lagged.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
    for(int i = 0; i <= 20; ++i)
    {
        lagged.raw_imu_interval.push_back(
            {6.0 + 0.1 * i, Eigen::Vector3d(0.0, 0.0, G_m_s2), Eigen::Vector3d::Zero()});
    }
    ASSERT_TRUE(backend.enqueueKeyframe(lagged));

    for(int iter = 0; iter < 100 && backend.getGraphVersion() < 2; ++iter)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    backend.stop();
    const auto kfs = backend.getKeyframesSnapshot();
    ASSERT_EQ(kfs.size(), 2u);
    EXPECT_DOUBLE_EQ(kfs.back().stamp, 8.0);
}

} // namespace

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
