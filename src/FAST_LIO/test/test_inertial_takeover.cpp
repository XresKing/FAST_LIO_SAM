#include "inertial_takeover.hpp"
#include "pose_graph.hpp"
#include <gtest/gtest.h>
#include <Eigen/Cholesky>
#include <chrono>
#include <thread>

namespace
{

pgo::GeometrySnapshot makeDegenerateX(double stamp, std::uint64_t frame_id)
{
    pgo::GeometrySnapshot g;
    g.valid = true;
    g.stamp = stamp;
    g.frame_id = frame_id;
    g.effective_points = 120;
    g.L_char = 5.0;
    g.lambda_t = Eigen::Vector3d(0.001, 0.5, 0.5);
    g.lambda_r = Eigen::Vector3d(0.4, 0.4, 0.4);
    g.V_t_imu = Eigen::Matrix3d::Identity();
    g.V_r_imu = Eigen::Matrix3d::Identity();
    return g;
}

TEST(InertialTakeoverTest, SubspaceNisDetectsDegenerateJumpAndMatchCollapse)
{
    pgo::TakeoverConfig cfg;
    cfg.enabled = true;
    cfg.min_healthy_matches = 15;
    cfg.lambda_thresh_trans = 0.02;
    cfg.lambda_thresh_rot = 0.02;

    const auto geom = makeDegenerateX(1.0, 10);
    const Eigen::Isometry3d delta_imu = Eigen::Isometry3d::Identity();
    const pgo::Matrix6 sigma_imu = pgo::Matrix6::Identity() * 1e-4;

    Eigen::Isometry3d delta_ok = Eigen::Isometry3d::Identity();
    delta_ok.translation() = Eigen::Vector3d(0.005, 0.0, 0.0);
    const auto res_ok = pgo::evaluateSubspaceNis(delta_imu, sigma_imu, delta_ok, geom, 120, cfg);
    EXPECT_FALSE(res_ok.triggered);
    EXPECT_EQ(res_ok.dof, 1);

    Eigen::Isometry3d delta_jump = Eigen::Isometry3d::Identity();
    delta_jump.translation() = Eigen::Vector3d(0.30, 0.0, 0.0);
    const auto res_jump = pgo::evaluateSubspaceNis(delta_imu, sigma_imu, delta_jump, geom, 120, cfg);
    EXPECT_TRUE(res_jump.triggered);
    EXPECT_EQ(res_jump.dof, 1);
    EXPECT_GT(res_jump.gamma_subspace, res_jump.chi2_threshold);

    const auto res_sparse = pgo::evaluateSubspaceNis(delta_imu, sigma_imu, delta_ok, geom, 4, cfg);
    EXPECT_TRUE(res_sparse.triggered);
    EXPECT_TRUE(res_sparse.match_collapsed);
}

TEST(InertialTakeoverTest, SafeBiasReUndistortionRemovesMotionStretch)
{
    pgo::RawScanEntry scan;
    scan.beg_stamp = 10.0;
    scan.end_stamp = 10.1;
    scan.frame_id = 42;
    scan.raw_cloud.reset(new pcl::PointCloud<PointType>());

    // Vehicle moves at v_x = 2.0 m/s along +X, observing a vertical wall at world x = 10.0m.
    // At scan end t = 10.1, world_x_lidar = 0.2m, so the wall in scan-end LiDAR frame is at x = 9.8m.
    for(int i = 0; i <= 10; ++i)
    {
        const double tau = 0.01 * i; // 0 .. 0.1s
        PointType pt{};
        pt.x = static_cast<float>(10.0 - 2.0 * tau);
        pt.y = static_cast<float>(0.5 * (i - 5));
        pt.z = 1.0f;
        pt.curvature = static_cast<float>(tau * 1000.0);
        scan.raw_cloud->push_back(pt);
    }

    const Eigen::Vector3d true_ba(0.05, -0.02, 0.01);
    const Eigen::Vector3d true_bg(0.01, 0.0, -0.005);
    std::vector<pgo::RawImuSample> imu;
    for(int i = 0; i <= 20; ++i)
    {
        pgo::RawImuSample s;
        s.stamp = 10.0 + 0.005 * i;
        s.acc = Eigen::Vector3d(0.0, 0.0, G_m_s2) + true_ba;
        s.gyr = true_bg;
        imu.push_back(s);
    }

    Eigen::Isometry3d end_pose = Eigen::Isometry3d::Identity();
    end_pose.translation() = Eigen::Vector3d(0.2, 0.0, 0.0);
    const auto clean = pgo::deskewScanWithSafeBias(
        scan, imu, end_pose, Eigen::Vector3d(2.0, 0.0, 0.0),
        Eigen::Vector3d(0.0, 0.0, -G_m_s2), Eigen::Isometry3d::Identity(),
        true_bg, true_ba);

    ASSERT_EQ(clean->size(), scan.raw_cloud->size());
    for(const auto& pt : clean->points)
    {
        EXPECT_NEAR(pt.x, 9.8f, 1e-3f);
    }
}

TEST(InertialTakeoverTest, CompleteImuIntervalRejectsMissingCoverageAndBadOrdering)
{
    std::vector<pgo::RawImuSample> samples(3);
    for(int i = 0; i < 3; ++i)
    {
        samples[i].stamp = 1.0 + 0.1 * i;
        samples[i].acc = Eigen::Vector3d(0.0, 0.0, G_m_s2);
    }
    EXPECT_TRUE(pgo::hasCompleteImuInterval(samples, 1.05, 1.15));
    EXPECT_FALSE(pgo::hasCompleteImuInterval(samples, 0.95, 1.15));
    EXPECT_FALSE(pgo::hasCompleteImuInterval(samples, 1.05, 1.25));
    std::swap(samples[0], samples[1]);
    EXPECT_FALSE(pgo::hasCompleteImuInterval(samples, 1.05, 1.15));
}

TEST(InertialTakeoverTest, ScanEndBetweenImuSamplesUsesRetainedRightBracket)
{
    pgo::RawSensorWindow window;
    pgo::TakeoverConfig config;
    const auto params = pgo::makeLidarPreintegrationParams(Eigen::Vector3d(0, 0, -G_m_s2), Eigen::Isometry3d::Identity(), config);
    for(int i = 0; i <= 40; ++i)
    {
        pgo::RawImuSample sample;
        sample.stamp = 1.0 + i * 0.005;
        sample.acc = Eigen::Vector3d(0, 0, G_m_s2);
        window.pushImu(sample);
    }
    const auto slice = window.extractImu(1.003, 1.197);
    ASSERT_TRUE(pgo::hasCompleteImuInterval(slice, 1.003, 1.197));
    const auto pim = pgo::integrateImuInterval(slice, 1.003, 1.197, params, gtsam::imuBias::ConstantBias());
    EXPECT_NEAR(pim.deltaTij(), 0.194, 1e-12);
    const auto predicted = pim.predict(gtsam::NavState(), gtsam::imuBias::ConstantBias());
    EXPECT_LT(predicted.v().norm(), 1e-8);
    EXPECT_LT(predicted.pose().translation().norm(), 1e-8);
}

TEST(InertialTakeoverTest, RollingAnchorAndEvidenceCannotLatchOnEvictedHistoryOrOneOutlier)
{
    pgo::QuarantineEvidence evidence;
    EXPECT_TRUE(pgo::QuarantineEvidence::anchorExpired(16.0, 1.0));
    EXPECT_FALSE(pgo::QuarantineEvidence::anchorExpired(1.9, 1.0));
    EXPECT_FALSE(evidence.observe(true, false));
    EXPECT_FALSE(evidence.observe(false, false));
    EXPECT_FALSE(evidence.observe(true, false));
    EXPECT_FALSE(evidence.observe(true, false));
    EXPECT_TRUE(evidence.observe(true, false));
    evidence.reset();
    EXPECT_TRUE(evidence.observe(true, true));
}

TEST(InertialTakeoverTest, RejectedIntervalDoesNotConsumeIdOrPolluteGraph)
{
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.takeover.enabled = true;
    PgoBackend backend(cfg);
    backend.start();
    KeyFrameData anchor;
    anchor.stamp = 1.0;
    anchor.frontend_frame_id = 1;
    ASSERT_TRUE(backend.enqueueKeyframe(anchor));
    KeyFrameData missing;
    missing.stamp = 1.2;
    missing.frontend_frame_id = 2;
    missing.quarantined = true;
    ASSERT_TRUE(backend.enqueueKeyframe(missing));
    for(int i = 0; i < 100; ++i)
    {
        bool accepted = true;
        if(backend.getFrameResult(2, accepted))
        {
            EXPECT_FALSE(accepted);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    missing.raw_imu_interval = {{1.0, Eigen::Vector3d(0, 0, G_m_s2), Eigen::Vector3d::Zero()},
                                {1.2, Eigen::Vector3d(0, 0, G_m_s2), Eigen::Vector3d::Zero()}};
    missing.frontend_frame_id = 3;
    ASSERT_TRUE(backend.enqueueKeyframe(missing));
    backend.stop();
    const auto frames = backend.getKeyframesSnapshot();
    ASSERT_EQ(frames.size(), 2u);
    EXPECT_EQ(frames.back().id, 1u);
    EXPECT_EQ(backend.getGraphVersion(), 2u);
}

TEST(InertialTakeoverTest, BackendQuarantineRejectsPoisonedOdomAndGrowsBlindCovariance)
{
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.keyframe_voxel_leaf = 0.0;
    cfg.takeover.enabled = true;
    cfg.takeover.acc_cov = 0.01;
    cfg.takeover.gyr_cov = 0.001;
    PgoBackend backend(cfg);
    backend.start();

    KeyFrameData kf0;
    kf0.stamp = 1.0;
    kf0.vel_odom = Eigen::Vector3d(1.0, 0.0, 0.0);
    kf0.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
    kf0.cloud_lidar.reset(new pcl::PointCloud<PointType>());
    PointType p0{};
    p0.x = 2.0f;
    kf0.cloud_lidar->push_back(p0);
    ASSERT_TRUE(backend.enqueueKeyframe(kf0));

    for(int k = 1; k <= 3; ++k)
    {
        KeyFrameData qkf;
        qkf.stamp = 1.0 + 0.3 * k;
        qkf.quarantined = true;
        // Poisoned frontend odom flies off to +500m, must be completely ignored!
        qkf.odom_pose_lidar.translation() = Eigen::Vector3d(500.0 * k, -300.0 * k, 200.0 * k);
        qkf.gravity_odom = Eigen::Vector3d(0.0, 0.0, -G_m_s2);
        qkf.cloud_lidar.reset(new pcl::PointCloud<PointType>());
        qkf.cloud_lidar->push_back(p0);

        qkf.raw_scan.beg_stamp = qkf.stamp - 0.1;
        qkf.raw_scan.end_stamp = qkf.stamp;
        qkf.raw_scan.frame_id = static_cast<std::uint64_t>(k);
        qkf.raw_scan.raw_cloud.reset(new pcl::PointCloud<PointType>());
        PointType rp{};
        rp.x = 5.0f;
        rp.curvature = 100.0f;
        qkf.raw_scan.raw_cloud->push_back(rp);

        for(int i = 0; i <= 30; ++i)
        {
            pgo::RawImuSample s;
            s.stamp = (1.0 + 0.3 * (k - 1)) + 0.01 * i;
            s.acc = Eigen::Vector3d(0.0, 0.0, G_m_s2);
            s.gyr = Eigen::Vector3d::Zero();
            qkf.raw_imu_interval.push_back(s);
        }
        ASSERT_TRUE(backend.enqueueKeyframe(qkf));
    }

    for(int iter = 0; iter < 100 && backend.getGraphVersion() < 4; ++iter)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    Eigen::Isometry3d blind_pose = Eigen::Isometry3d::Identity();
    Eigen::Vector3d blind_vel = Eigen::Vector3d::Zero();
    Eigen::Matrix3d blind_cov = Eigen::Matrix3d::Zero();
    ASSERT_TRUE(backend.getBlindFlightState(blind_pose, blind_vel, blind_cov));
    EXPECT_NEAR(blind_pose.translation().x(), 0.9, 0.05);
    EXPECT_NEAR(blind_pose.translation().y(), 0.0, 0.05);
    EXPECT_NEAR(blind_pose.translation().z(), 0.0, 0.05);
    EXPECT_NEAR(blind_vel.x(), 1.0, 0.05);

    Eigen::LLT<Eigen::Matrix3d> llt(blind_cov);
    EXPECT_EQ(llt.info(), Eigen::Success);
    EXPECT_GT(blind_cov.trace(), 0.0);

    Eigen::Isometry3d map_to_odom = Eigen::Isometry3d::Identity();
    ASSERT_TRUE(backend.getMapToOdom(map_to_odom));
    EXPECT_LT(map_to_odom.translation().norm(), 1e-6);

    backend.stop();
}

TEST(InertialTakeoverTest, MuSubspaceNisAndStarvationGuard)
{
    pgo::TakeoverConfig cfg;
    cfg.enabled = true;
    cfg.use_mu_subspace = true;
    cfg.mu_thresh = 0.30;
    cfg.enable_mu_starvation_guard = true;
    cfg.mu_starvation_thresh = 0.25;
    cfg.mu_starvation_max_matches = 60;
    cfg.min_healthy_matches = 15;

    auto geom = makeDegenerateX(1.0, 10);
    geom.mu_valid = true;
    geom.A_prior_imu = pgo::Matrix6::Identity();
    // Mode 0 is pure translation along x (index 0 in [t_imu, r_imu]); other modes healthy (>= 1.0)
    geom.V_mu = pgo::Matrix6::Identity();
    geom.mu << 0.10, 1.5, 1.5, 1.5, 1.5, 1.5;

    const Eigen::Isometry3d delta_imu = Eigen::Isometry3d::Identity();
    const pgo::Matrix6 sigma_imu = pgo::Matrix6::Identity() * 1e-4;

    Eigen::Isometry3d delta_jump_x = Eigen::Isometry3d::Identity();
    delta_jump_x.translation() = Eigen::Vector3d(0.30, 0.0, 0.0);
    const auto res_jump = pgo::evaluateSubspaceNis(delta_imu, sigma_imu, delta_jump_x, geom, 120, cfg);
    EXPECT_TRUE(res_jump.triggered);
    EXPECT_EQ(res_jump.dof, 1);
    EXPECT_FALSE(res_jump.mu_starved);

    // Feature starvation (45 matches <= 60 and mu_min = 0.10 < 0.25) triggers starvation evidence (debounced, not instant collapse)
    const auto res_starved = pgo::evaluateSubspaceNis(delta_imu, sigma_imu, delta_imu, geom, 45, cfg);
    EXPECT_TRUE(res_starved.triggered);
    EXPECT_TRUE(res_starved.mu_starved);
    EXPECT_FALSE(res_starved.match_collapsed);

    // Healthy match count (120 > 60) with no pose jump does NOT false-trigger starvation guard
    const auto res_ok = pgo::evaluateSubspaceNis(delta_imu, sigma_imu, delta_imu, geom, 120, cfg);
    EXPECT_FALSE(res_ok.triggered);
    EXPECT_FALSE(res_ok.mu_starved);
}

} // namespace

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
