#include "dynamic_keyframe.hpp"
#include "pose_graph.hpp"
#include <gtsam/geometry/Pose3.h>
#include <gtest/gtest.h>
#include <chrono>
#include <thread>

namespace
{

pgo::GeometrySnapshot makeCorridorGeometry(double stamp, std::uint64_t frame_id,
                                           double lam_x, double lam_yz = 0.5,
                                           int points = 300)
{
    pgo::GeometrySnapshot g;
    g.valid = true;
    g.stamp = stamp;
    g.frame_id = frame_id;
    g.effective_points = points;
    g.L_char = 5.0;
    g.lambda_t = Eigen::Vector3d(lam_x, lam_yz, lam_yz);
    g.lambda_r = Eigen::Vector3d(0.4, 0.4, 0.4);
    g.V_t_imu = Eigen::Matrix3d::Identity();
    g.V_r_imu = Eigen::Matrix3d::Identity();
    g.information_imu.setZero();
    g.information_imu(0, 0) = points * lam_x;
    g.information_imu(1, 1) = points * lam_yz;
    g.information_imu(2, 2) = points * lam_yz;
    g.information_imu(3, 3) = points * 0.4 * g.L_char * g.L_char;
    g.information_imu(4, 4) = points * 0.4 * g.L_char * g.L_char;
    g.information_imu(5, 5) = points * 0.4 * g.L_char * g.L_char;
    g.information_imu /= 0.001; // Match frontend H^T H / laser variance.
    return g;
}

TEST(DynamicKeyframeTest, LieGroupOperatorsMatchGtsamExact)
{
    Eigen::Isometry3d imu_T_lidar = Eigen::Isometry3d::Identity();
    imu_T_lidar.linear() = gtsam::Rot3::RzRyRx(0.25, -0.4, 0.6).matrix();
    imu_T_lidar.translation() = Eigen::Vector3d(0.3, -0.15, 0.2);

    const pgo::Matrix6 J_li = pgo::imuToLidarJacobian(imu_T_lidar);
    const pgo::Matrix6 J_il = pgo::lidarToImuJacobian(imu_T_lidar);
    EXPECT_LT((J_li * J_il - pgo::Matrix6::Identity()).norm(), 1e-12);
    EXPECT_LT((J_il * J_li - pgo::Matrix6::Identity()).norm(), 1e-12);

    for(const double angle : {0.0, 1e-9, 0.35, 2.4, M_PI - 1e-6})
    {
        Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
        T.linear() = Eigen::AngleAxisd(angle, Eigen::Vector3d(1.0, -2.0, 0.5).normalized()).toRotationMatrix();
        T.translation() = Eigen::Vector3d(1.2, -0.7, 0.4);
        const gtsam::Pose3 gt_pose(gtsam::Rot3(T.linear()), T.translation());

        const Eigen::Matrix<double, 6, 1> xi = pgo::se3Log(T);
        const gtsam::Vector6 gt_xi = gtsam::Pose3::Logmap(gt_pose);
        if(angle < M_PI - 1e-5)
        {
            EXPECT_LT((xi - gt_xi).norm(), 1e-9);
        }
        else
        {
            const gtsam::Pose3 roundtrip = gtsam::Pose3::Expmap(xi);
            EXPECT_LT(gt_pose.between(roundtrip).translation().norm(), 1e-7);
        }

        const pgo::Matrix6 Ad = pgo::se3Adjoint(T);
        EXPECT_LT((Ad - gt_pose.AdjointMap()).norm(), 1e-11);
    }
}

TEST(DynamicKeyframeTest, MatrixDeterminantLemmaMatchesExactPosteriorEntropy)
{
    pgo::Matrix6 sigma_local = pgo::Matrix6::Zero();
    sigma_local.diagonal() << 0.01, 0.02, 0.03, 0.25, 0.04, 0.05;
    pgo::Matrix6 step_cov = pgo::Matrix6::Identity() * 0.005;

    Eigen::Isometry3d delta = Eigen::Isometry3d::Identity();
    delta.linear() = Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    delta.translation() = Eigen::Vector3d(0.8, 0.1, 0.0);

    // Rank-deficient measurement information (x-translation is completely unobservable)
    pgo::Matrix6 omega_new = pgo::Matrix6::Zero();
    omega_new.diagonal() << 100.0, 120.0, 80.0, 0.0, 50.0, 60.0;

    const double lemma_gain =
        pgo::computeDifferentialEntropyGain(omega_new, sigma_local, delta, step_cov);

    const pgo::Matrix6 Ad_inv = pgo::se3Adjoint(delta.inverse());
    const pgo::Matrix6 sigma_pred = Ad_inv * sigma_local * Ad_inv.transpose() + step_cov;
    const pgo::Matrix6 info_prior = sigma_pred.inverse();
    const pgo::Matrix6 info_post = info_prior + omega_new;
    const double exact_gain =
        0.5 * (std::log(info_post.determinant()) - std::log(info_prior.determinant()));

    EXPECT_NEAR(lemma_gain, exact_gain, 1e-10);
}
TEST(DynamicKeyframeTest, GeodesicStretchesInCorridorAndDensifiesInRichScene)
{
    pgo::DynamicKeyframeGate gate;
    gate.config.enabled = true;
    gate.config.info_distance_thresh = 0.50;
    gate.config.max_time_interval = 2.0;

    const Eigen::Isometry3d origin = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d moved_x = Eigen::Isometry3d::Identity();
    moved_x.translation() = Eigen::Vector3d(1.5, 0.0, 0.0);

    const auto corridor = makeCorridorGeometry(0.5, 5, 0.0005, 0.5, 300);
    pgo::Matrix6 sigma_graph = pgo::Matrix6::Zero();
    sigma_graph.diagonal() << 1e-4, 1e-4, 1e-4, 2e-3, 2e-3, 2e-3;
    const pgo::Matrix6 step_cov = sigma_graph * 0.5;
    const auto d_corridor = gate.evaluate(
        true, origin, 0.0, moved_x, 0.5, corridor,
        sigma_graph, true, step_cov,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
    EXPECT_NEAR(d_corridor.info_distance, 0.0, 1e-9);
    EXPECT_EQ(d_corridor.action, pgo::KeyframeAction::Skip);

    const auto d_timeout = gate.evaluate(
        true, origin, 0.0, moved_x, 2.1, corridor,
        sigma_graph, true, step_cov,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
    EXPECT_EQ(d_timeout.action, pgo::KeyframeAction::InsertNormal);

    Eigen::Isometry3d moved_rich = Eigen::Isometry3d::Identity();
    moved_rich.translation() = Eigen::Vector3d(0.6, 0.0, 0.0);
    const auto rich = makeCorridorGeometry(2.5, 25, 0.5, 0.5, 900);
    const auto d_rich = gate.evaluate(
        true, origin, 2.1, moved_rich, 2.5, rich,
        sigma_graph, true, step_cov,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
    EXPECT_GT(d_rich.info_distance, gate.config.info_distance_thresh);
    EXPECT_NE(d_rich.action, pgo::KeyframeAction::Skip);
}

TEST(DynamicKeyframeTest, EntropyBoundsAndGradientAnchorsWithSafeBiasFreeze)
{
    pgo::DynamicKeyframeGate gate;
    gate.config.enabled = true;
    gate.config.info_distance_thresh = 0.30;
    gate.config.min_time_interval = 0.0; // Exercise anchors independently of rate limiting.
    gate.config.entropy_low_thresh = 0.20;
    gate.config.entropy_high_thresh = 3.00;
    gate.config.lambda_degen_thresh = 0.02;
    gate.config.grad_enter_thresh = 0.50;
    gate.config.grad_exit_thresh = 0.50;

    const Eigen::Isometry3d origin = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d cur = Eigen::Isometry3d::Identity();
    cur.translation() = Eigen::Vector3d(0.0, 0.8, 0.0);

    const Eigen::Vector3d healthy_bg(0.01, -0.02, 0.005);
    const Eigen::Vector3d healthy_ba(0.05, -0.04, 0.02);
    const auto g0 = makeCorridorGeometry(1.0, 10, 0.40, 0.40, 300);
    const auto init_dec = gate.evaluate(
        false, origin, 0.0, origin, 1.0, g0,
        pgo::Matrix6::Zero(), false, pgo::Matrix6::Zero(), healthy_bg, healthy_ba);
    EXPECT_EQ(init_dec.action, pgo::KeyframeAction::InsertNormal);
    EXPECT_TRUE(gate.safeBias().valid);
    EXPECT_TRUE(gate.safeBias().bg.isApprox(healthy_bg));

    const auto g_enter = makeCorridorGeometry(1.1, 11, 0.03, 0.40, 300);
    const auto enter_dec = gate.evaluate(
        true, origin, 1.0, cur, 1.1, g_enter,
        pgo::Matrix6::Identity() * 1e-4, true, pgo::Matrix6::Identity() * 1e-5,
        healthy_bg, healthy_ba);
    EXPECT_EQ(enter_dec.action, pgo::KeyframeAction::InsertEntryAnchor);
    gate.notifyAcceptedNode(1.1, enter_dec.action);

    const auto g_deg = makeCorridorGeometry(1.5, 15, 0.002, 0.40, 300);
    const Eigen::Vector3d poisoned_bg(2.5, -3.0, 1.0);
    (void)gate.evaluate(
        true, cur, 1.1, cur, 1.5, g_deg,
        pgo::Matrix6::Identity() * 1e-4, true, pgo::Matrix6::Identity() * 1e-5,
        poisoned_bg, Eigen::Vector3d::Constant(9.0));
    EXPECT_TRUE(gate.inDegenerateRegime());
    EXPECT_TRUE(gate.safeBias().bg.isApprox(healthy_bg));

    const auto g_exit = makeCorridorGeometry(1.6, 16, 0.35, 0.40, 300);
    const auto exit_dec = gate.evaluate(
        true, cur, 1.1, cur, 1.6, g_exit,
        pgo::Matrix6::Identity() * 0.1, true, pgo::Matrix6::Identity() * 1e-3,
        healthy_bg, healthy_ba);
    EXPECT_EQ(exit_dec.action, pgo::KeyframeAction::InsertExitAnchor);
    EXPECT_TRUE(exit_dec.high_leverage_links);
    gate.notifyAcceptedNode(1.6, exit_dec.action);

    const auto g_norm = makeCorridorGeometry(2.2, 22, 0.40, 0.40, 300);
    gate.config.laser_point_cov = 1.0;
    const auto merge_dec = gate.evaluate(
        true, origin, 1.6, cur, 2.2, g_norm,
        pgo::Matrix6::Identity() * 1e-6, true, pgo::Matrix6::Identity() * 1e-6,
        healthy_bg, healthy_ba);
    EXPECT_EQ(merge_dec.action, pgo::KeyframeAction::MergeToLatest);

    gate.config.laser_point_cov = 0.0025;
    const auto high_dec = gate.evaluate(
        true, origin, 1.6, cur, 2.8, g_norm,
        pgo::Matrix6::Identity() * 1.0, true, pgo::Matrix6::Identity() * 0.1,
        healthy_bg, healthy_ba);
    EXPECT_EQ(high_dec.action, pgo::KeyframeAction::InsertHighLeverage);
    EXPECT_TRUE(high_dec.high_leverage_links);

    // Next frame with smaller info distance triggers auxiliary short-range densification
    gate.config.high_leverage_aux_info_thresh = 0.05;
    Eigen::Isometry3d aux_pose = cur;
    aux_pose.translation() = Eigen::Vector3d(0.0, 0.9, 0.0);
    const auto aux_dec = gate.evaluate(
        true, cur, 2.8, aux_pose, 2.9, g_norm,
        pgo::Matrix6::Identity() * 0.01, true, pgo::Matrix6::Identity() * 0.001,
        healthy_bg, healthy_ba);
    EXPECT_EQ(aux_dec.action, pgo::KeyframeAction::InsertNormal);
    EXPECT_TRUE(aux_dec.high_leverage_links);
}

TEST(DynamicKeyframeTest, CovarianceCapFallbackAndDecoupledDegeneracyNormalization)
{
    pgo::DynamicKeyframeGate gate;
    gate.config.enabled = true;
    gate.config.info_distance_thresh = 5.0; // unreachable geodesically
    gate.config.min_time_interval = 0.0; // Isolate covariance fallback from the rate limiter.
    gate.config.max_odom_cov_trace = 0.25;
    gate.config.lambda_degen_thresh = 0.02;
    gate.config.lambda_degen_thresh_trans = 0.075;
    gate.config.lambda_degen_thresh_rot = 0.046;

    const auto g_trans_deg = makeCorridorGeometry(1.0, 10, 0.0375, 0.5, 300); // 0.0375 / 0.075 = 0.5 < 1
    double lam = 0.0, rate = 0.0;
    gate.updateScanMetrics(g_trans_deg, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), lam, rate);
    EXPECT_NEAR(lam, 0.01, 1e-9);

    const Eigen::Isometry3d origin = Eigen::Isometry3d::Identity();
    const auto g_ok = makeCorridorGeometry(1.2, 12, 0.5, 0.5, 300);
    const auto cov_dec = gate.evaluate(
        true, origin, 1.0, origin, 1.2, g_ok,
        pgo::Matrix6::Identity() * 0.01, true, pgo::Matrix6::Identity() * 0.1,
        Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
    EXPECT_NE(cov_dec.action, pgo::KeyframeAction::Skip);
}
TEST(DynamicKeyframeTest, BackendMarginalCovarianceAndCloudMergeWithoutNodeGrowth)
{
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.keyframe_voxel_leaf = 0.0;
    PgoBackend backend(cfg);
    backend.start();

    KeyFrameData kf0;
    kf0.stamp = 1.0;
    kf0.cloud_lidar.reset(new pcl::PointCloud<PointType>());
    PointType p0{};
    p0.x = 1.0f;
    kf0.cloud_lidar->push_back(p0);
    ASSERT_TRUE(backend.enqueueKeyframe(kf0));

    for(int iter = 0; iter < 50 && backend.getGraphVersion() < 1; ++iter)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    pgo::Matrix6 cov = pgo::Matrix6::Zero();
    EXPECT_TRUE(backend.getLatestMarginalCovariance(cov));
    EXPECT_GT(cov.trace(), 0.0);
    PgoSnapshot immutable_snapshot;
    ASSERT_TRUE(backend.getSnapShot(immutable_snapshot));
    const auto immutable_cloud = immutable_snapshot.keyframes[0].cloud_lidar;

    KeyFrameData merge_kf;
    merge_kf.stamp = 1.2;
    merge_kf.merge_into_latest = true;
    merge_kf.odom_pose_lidar.translation() = Eigen::Vector3d(2.0, 0.0, 0.0);
    merge_kf.cloud_lidar.reset(new pcl::PointCloud<PointType>());
    PointType p1{};
    p1.x = 0.5f;
    merge_kf.cloud_lidar->push_back(p1);
    ASSERT_TRUE(backend.enqueueKeyframe(merge_kf));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    backend.stop();

    const auto kfs = backend.getKeyframesSnapshot();
    ASSERT_EQ(kfs.size(), 1u);
    ASSERT_EQ(kfs[0].cloud_lidar->size(), 2u);
    ASSERT_EQ(immutable_cloud->size(), 1u);
    EXPECT_NEAR(kfs[0].cloud_lidar->points[1].x, 2.5f, 1e-5f);
}

TEST(DynamicKeyframeTest, GeometricDistanceDoesNotDependOnLaserNoiseAndRateIsBounded)
{
    const auto origin = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d moved = origin;
    moved.translation().y() = 1.0;
    double distances[2];
    for(int k = 0; k < 2; ++k)
    {
        pgo::DynamicKeyframeGate gate;
        gate.config.enabled = true;
        gate.config.laser_point_cov = k == 0 ? 0.001 : 0.01;
        auto geometry = makeCorridorGeometry(1.0, 10, 0.5);
        geometry.information_imu *= 0.001 / gate.config.laser_point_cov;
        const auto decision = gate.evaluate(true, origin, 0.0, moved, 1.0, geometry,
                                           pgo::Matrix6::Zero(), false, pgo::Matrix6::Zero(),
                                           Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
        distances[k] = decision.info_distance;
        const auto too_soon = gate.evaluate(true, origin, 0.9, moved, 1.0, geometry,
                                           pgo::Matrix6::Identity(), true, pgo::Matrix6::Identity(),
                                           Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
        EXPECT_EQ(too_soon.action, pgo::KeyframeAction::Skip);
        EXPECT_FALSE(too_soon.high_leverage_links);
    }
    EXPECT_NEAR(distances[0], distances[1], 1e-12);
}

TEST(DynamicKeyframeTest, EffectiveMetricIsPointDensityInvariantWhenNormalized)
{
    pgo::DynamicKeyframeConfig cfg;
    cfg.enabled = true;
    cfg.normalize_by_effective_points = true;

    const auto g300 = makeCorridorGeometry(1.0, 10, 0.5, 0.5, 300);
    const auto g3000 = makeCorridorGeometry(1.0, 10, 0.5, 0.5, 3000);
    const pgo::Matrix6 h300 = pgo::computeEffectiveLidarMetric(g300, cfg);
    const pgo::Matrix6 h3000 = pgo::computeEffectiveLidarMetric(g3000, cfg);
    EXPECT_TRUE(h300.isApprox(h3000, 1e-10));
}

TEST(DynamicKeyframeTest, MuRegimeDrivesAnchorsAndSafeBiasFreeze)
{
    pgo::DynamicKeyframeGate gate;
    gate.config.enabled = true;
    gate.config.use_mu_regime = true;
    gate.config.normalize_by_effective_points = true;
    gate.config.mu_degen_thresh = 0.30;
    gate.config.mu_grad_enter_thresh = 1.0;
    gate.config.mu_grad_exit_thresh = 1.0;
    gate.config.min_time_interval = 0.0;

    auto makeMuGeom = [&](double stamp, std::uint64_t fid, double mu0)
    {
        auto g = makeCorridorGeometry(stamp, fid, 0.5, 0.5, 300);
        g.mu_valid = true;
        g.A_prior_imu = pgo::Matrix6::Identity();
        g.mu << mu0, 2.0, 2.0, 2.0, 2.0, 2.0;
        return g;
    };

    const Eigen::Isometry3d origin = Eigen::Isometry3d::Identity();
    const Eigen::Vector3d healthy_bg(0.01, -0.01, 0.005);
    const Eigen::Vector3d healthy_ba(0.02, 0.01, -0.02);

    const auto d0 = gate.evaluate(
        false, origin, 0.0, origin, 1.0, makeMuGeom(1.0, 1, 1.5),
        pgo::Matrix6::Zero(), false, pgo::Matrix6::Zero(), healthy_bg, healthy_ba);
    EXPECT_EQ(d0.action, pgo::KeyframeAction::InsertNormal);
    EXPECT_TRUE(gate.safeBias().valid);

    // Rapid mu_min drop triggers entry anchor
    const auto d1 = gate.evaluate(
        true, origin, 1.0, origin, 1.1, makeMuGeom(1.1, 2, 0.4),
        pgo::Matrix6::Identity() * 1e-3, true, pgo::Matrix6::Identity() * 1e-4,
        healthy_bg, healthy_ba);
    EXPECT_EQ(d1.action, pgo::KeyframeAction::InsertEntryAnchor);
    gate.notifyAcceptedNode(1.1, d1.action);

    // Inside degenerate regime, safe bias remains frozen at healthy value
    (void)gate.evaluate(
        true, origin, 1.1, origin, 1.5, makeMuGeom(1.5, 3, 0.1),
        pgo::Matrix6::Identity() * 1e-3, true, pgo::Matrix6::Identity() * 1e-4,
        Eigen::Vector3d::Constant(9.0), Eigen::Vector3d::Constant(9.0));
    EXPECT_TRUE(gate.inDegenerateRegime());
    EXPECT_TRUE(gate.safeBias().bg.isApprox(healthy_bg));

    // Rebound triggers exit anchor
    const auto d3 = gate.evaluate(
        true, origin, 1.1, origin, 1.6, makeMuGeom(1.6, 4, 1.2),
        pgo::Matrix6::Identity() * 1e-3, true, pgo::Matrix6::Identity() * 1e-4,
        healthy_bg, healthy_ba);
    EXPECT_EQ(d3.action, pgo::KeyframeAction::InsertExitAnchor);
}

} // namespace

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
