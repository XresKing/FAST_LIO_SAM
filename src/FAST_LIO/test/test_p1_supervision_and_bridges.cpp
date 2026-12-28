#include <gtest/gtest.h>

#include "pgo_measurements.hpp"
#include "plane_covariance.hpp"
#include "plane_registration.hpp"
#include "pose_graph.hpp"
#include "structural_priors.hpp"

#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Rot3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>

#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

namespace
{
std::string makeTempDir(const char* name)
{
    const auto p = std::filesystem::temp_directory_path() / name;
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    std::filesystem::create_directories(p, ec);
    return p.string();
}

pcl::PointCloud<pcl::PointXYZINormal>::Ptr makeCorridorCloud()
{
    pcl::PointCloud<pcl::PointXYZINormal>::Ptr c(new pcl::PointCloud<pcl::PointXYZINormal>());
    for(double x = -3.0; x <= 3.0; x += 0.25)
    {
        for(double z = -1.2; z <= 2.4; z += 0.25)
        {
            pcl::PointXYZINormal l{}, r{};
            l.x = static_cast<float>(x);
            l.y = 2.5f;
            l.z = static_cast<float>(z);
            l.intensity = 20.0f;
            r.x = static_cast<float>(x);
            r.y = -2.5f;
            r.z = static_cast<float>(z);
            r.intensity = 20.0f;
            c->push_back(l);
            c->push_back(r);
        }
    }
    return c;
}

pgo::GeometrySnapshot makeGeo(double lam_t, double lam_r, double mu0, double mean_res,
                              double inlier_ratio, int eff_pts = 400, bool valid = true)
{
    pgo::GeometrySnapshot g;
    g.valid = valid;
    g.effective_points = eff_pts;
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

pgo::PlaneRegistrationResult makeSyntheticBridge(const gtsam::Pose3& T_AB)
{
    pgo::PlaneRegistrationResult reg;
    reg.success = true;
    reg.reject_reason = "verified";
    reg.T_AB = T_AB;
    reg.rank = 5;
    reg.effective_rank = 5;
    reg.W_r.resize(6, 5);
    reg.W_r.setZero();
    // Observable modes: roll, pitch, yaw, y, z (axial x unconstrained)
    reg.W_r(0, 0) = 1.0;
    reg.W_r(1, 1) = 1.0;
    reg.W_r(2, 2) = 1.0;
    reg.W_r(4, 3) = 1.0;
    reg.W_r(5, 4) = 1.0;
    reg.precisions_r = Eigen::VectorXd::Constant(5, 100.0);
    reg.delta_S = reg.W_r * reg.precisions_r.asDiagonal() * reg.W_r.transpose();
    return reg;
}

}  // namespace

// 1. All 5 supervision regimes are classified cleanly and monotonically.
TEST(P1SupervisionAndBridges, ThreeQuantityRegimeClassificationAll5States)
{
    pgo::SupervisionConfig cfg;
    cfg.enable_three_quantity_gate = true;
    cfg.geom_obs_trans_thresh = 0.065;
    cfg.geom_obs_rot_thresh = 0.015;
    cfg.mu_native_floor = 0.30;
    cfg.trust_res_ref_m = 0.030;
    cfg.trust_res_scale_m = 0.030;
    cfg.trust_min_inlier_ratio = 0.35;
    cfg.trust_min_score = 0.35;
    cfg.min_effective_points = 30;

    double trust = -1.0;
    EXPECT_EQ(pgo::classifySupervisionRegime(makeGeo(0.20, 0.04, 2.0, 0.025, 0.70, 500), cfg, &trust),
              pgo::SupervisionRegime::WellConditionedHighTrust);
    EXPECT_GT(trust, 0.9);

    EXPECT_EQ(pgo::classifySupervisionRegime(makeGeo(0.20, 0.04, 2.0, 0.090, 0.70, 500), cfg, &trust),
              pgo::SupervisionRegime::WellConditionedLowTrust);
    EXPECT_LT(trust, cfg.trust_min_score);

    EXPECT_EQ(pgo::classifySupervisionRegime(makeGeo(0.03, 0.002, 0.20, 0.020, 0.70, 450), cfg, &trust),
              pgo::SupervisionRegime::DegradedHighTrust);
    EXPECT_GT(trust, 0.9);

    // Low geom, high mu (hallway-like) is still DegradedHighTrust when residual trust is high.
    EXPECT_EQ(pgo::classifySupervisionRegime(makeGeo(0.13, 0.009, 1.24, 0.020, 0.70, 300), cfg, &trust),
              pgo::SupervisionRegime::DegradedHighTrust);

    EXPECT_EQ(pgo::classifySupervisionRegime(makeGeo(0.03, 0.002, 0.20, 0.085, 0.20, 200), cfg, &trust),
              pgo::SupervisionRegime::DegradedLowTrust);
    EXPECT_LT(trust, cfg.trust_min_score);

    EXPECT_EQ(pgo::classifySupervisionRegime(makeGeo(0.01, 0.001, 0.05, 0.020, 0.50, 12), cfg, &trust),
              pgo::SupervisionRegime::PhysicallyUnobservable);
    EXPECT_DOUBLE_EQ(trust, 0.0);

    EXPECT_EQ(pgo::classifySupervisionRegime(makeGeo(0.20, 0.04, 2.0, 0.020, 0.70, 500, false), cfg, &trust),
              pgo::SupervisionRegime::PhysicallyUnobservable);
    EXPECT_DOUBLE_EQ(trust, 0.0);
}

// 2. Well-conditioned scenes block plane/cylinder injection and trigger zero-intervention native bypass.
TEST(P1SupervisionAndBridges, WellConditionedSceneBlocksStructuralInterventionNativeBypass)
{
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.enable_loop_factors = false;
    cfg.enable_gravity_factors = false;
    cfg.native_fidelity_bypass_en = true;
    cfg.diagnostics_directory = makeTempDir("p1_test_native_bypass");
    cfg.structural.enable_plane_priors = true;
    cfg.structural.plane_min_track_obs = 2;
    cfg.structural.supervision.enable_three_quantity_gate = true;

    const auto cloud = makeCorridorCloud();
    PgoBackend backend(cfg);
    backend.start();
    std::vector<Eigen::Vector3d> expected_pos;
    for(int i = 0; i < 6; ++i)
    {
        KeyFrameData kf;
        kf.frontend_frame_id = static_cast<std::uint64_t>(i + 1);
        kf.stamp = 10.0 + 1.0 * i;
        kf.odom_pose_lidar = Eigen::Isometry3d::Identity();
        kf.odom_pose_lidar.translation() = Eigen::Vector3d(0.8 * i, 0.0, 0.0);
        expected_pos.push_back(kf.odom_pose_lidar.translation());
        kf.cloud_lidar = cloud;
        // High geometric observability + high mu + low residual -> WellConditionedHighTrust
        kf.geometry = makeGeo(0.18, 0.04, 2.0, 0.022, 0.75, 1000);
        kf.geometry.stamp = kf.stamp;
        kf.geometry.frame_id = kf.frontend_frame_id;
        ASSERT_TRUE(backend.enqueueKeyframe(std::move(kf)));
    }
    backend.stop();
    EXPECT_EQ(backend.nonOdomInterventions(), 0u);
    const auto poses = backend.getOptimizedPoses();
    ASSERT_EQ(poses.size(), expected_pos.size());
    for(std::size_t i = 0; i < poses.size(); ++i)
    {
        EXPECT_TRUE(poses[i].translation().isApprox(expected_pos[i], 1e-12));
    }
}

// 3. Low-trust degraded scans refuse structural plane injection (DegradedLowTrust != DegradedHighTrust).
TEST(P1SupervisionAndBridges, LowTrustDegradedSceneRefusesStructuralInjection)
{
    pgo::StructuralPriorConfig cfg;
    cfg.enable_plane_priors = true;
    cfg.plane_min_track_obs = 2;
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

        const auto geo_low = makeGeo(0.03, 0.002, 0.25, 0.095, 0.20, 200);
        const auto rep = manager.processKeyframe(
            k, 0.8 * k, pose, cloud, geo_low, nullptr, false, isam, gk, vk, est, nullptr);
        EXPECT_EQ(rep.planes_extracted, 0);
        EXPECT_EQ(rep.plane_factors_added, 0);
        isam.update(gk, vk);
        est = isam.calculateEstimate();
    }
    EXPECT_EQ(manager.totalPlaneFactorsAdded(), 0u);
}

// 4. Bridge consistency gate accepts consistent relative poses and rejects curved/biased registrations.
TEST(P1SupervisionAndBridges, BridgeConsistencyGateAcceptsConsistentAndRejectsCurvedBias)
{
    pgo::PlaneRegistrationConfig cfg;
    cfg.enable_consistency_gate = true;
    cfg.consistency_chi2_scale = 1.0;
    cfg.max_prior_rot_diff_deg = 3.0;
    cfg.max_prior_trans_diff_m = 0.20;

    const gtsam::Pose3 prior_odom(gtsam::Rot3(), gtsam::Point3(8.0, 0.0, 0.0));
    const gtsam::Pose3 prior_graph(gtsam::Rot3(), gtsam::Point3(8.0, 0.0, 0.0));
    pgo::Matrix6 prior_cov = pgo::Matrix6::Zero();
    prior_cov.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * 0.0025;
    prior_cov.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity() * 0.04;

    // Consistent registration (small 0.04 m / 0.5 deg offset)
    {
        const gtsam::Pose3 T_ok(
            gtsam::Rot3::RzRyRx(0.005, 0.005, 0.0), gtsam::Point3(8.0, 0.04, 0.02));
        auto reg = makeSyntheticBridge(T_ok);
        EXPECT_TRUE(pgo::applyBridgeConsistencyGate(reg, prior_graph, prior_cov, prior_odom, cfg));
        EXPECT_TRUE(reg.success);
        EXPECT_LT(reg.prior_consistency_chi2, reg.prior_consistency_thresh);
    }

    // Curved pitch bias (5 deg > 3.0 deg sanity cap)
    {
        const double pitch_rad = 5.0 * M_PI / 180.0;
        const gtsam::Pose3 T_rot_bias(gtsam::Rot3::Ry(pitch_rad), gtsam::Point3(8.0, 0.0, 0.0));
        auto reg = makeSyntheticBridge(T_rot_bias);
        EXPECT_FALSE(pgo::applyBridgeConsistencyGate(reg, prior_graph, prior_cov, prior_odom, cfg));
        EXPECT_FALSE(reg.success);
        EXPECT_EQ(reg.reject_reason, "prior_consistency_exceeded");
        EXPECT_GT(reg.prior_rot_diff_deg, 4.9);
    }

    // Biased lateral translation exceeding chi^2 gate (0.6 m with sigma ~0.22 m -> chi2 ~ 7.2, > 0.20 m cap)
    {
        const gtsam::Pose3 T_trn_bias(gtsam::Rot3(), gtsam::Point3(8.0, 0.60, 0.0));
        auto reg = makeSyntheticBridge(T_trn_bias);
        EXPECT_FALSE(pgo::applyBridgeConsistencyGate(reg, prior_graph, prior_cov, prior_odom, cfg));
        EXPECT_FALSE(reg.success);
        EXPECT_EQ(reg.reject_reason, "prior_consistency_exceeded");
    }
}

// 5. Bridge consistency gate is invariant under rigid world-frame rotations (relative A_T_B).
TEST(P1SupervisionAndBridges, BridgeThreeConditionRotationInvariance)
{
    pgo::PlaneRegistrationConfig cfg;
    cfg.enable_consistency_gate = true;
    cfg.max_prior_rot_diff_deg = 3.0;
    cfg.max_prior_trans_diff_m = 0.20;

    const gtsam::Pose3 A1(gtsam::Rot3(), gtsam::Point3(1.0, 2.0, 3.0));
    const gtsam::Pose3 T_reg(gtsam::Rot3::RzRyRx(0.01, -0.01, 0.02), gtsam::Point3(8.0, 0.05, -0.03));
    const gtsam::Pose3 B1 = A1.compose(T_reg);
    const gtsam::Pose3 prior_rel(gtsam::Rot3(), gtsam::Point3(8.0, 0.0, 0.0));
    pgo::Matrix6 prior_cov = pgo::Matrix6::Identity() * 0.02;

    const gtsam::Pose3 W_rot(gtsam::Rot3::RzRyRx(0.4, -0.3, 1.1), gtsam::Point3(-50.0, 30.0, 12.0));
    const gtsam::Pose3 T_reg_rot = W_rot.compose(A1).between(W_rot.compose(B1));

    auto reg1 = makeSyntheticBridge(T_reg);
    auto reg2 = makeSyntheticBridge(T_reg_rot);
    EXPECT_TRUE(pgo::applyBridgeConsistencyGate(reg1, prior_rel, prior_cov, prior_rel, cfg));
    EXPECT_TRUE(pgo::applyBridgeConsistencyGate(reg2, prior_rel, prior_cov, prior_rel, cfg));
    EXPECT_NEAR(reg1.prior_consistency_chi2, reg2.prior_consistency_chi2, 1e-10);
    EXPECT_NEAR(reg1.prior_rot_diff_deg, reg2.prior_rot_diff_deg, 1e-10);
    EXPECT_NEAR(reg1.prior_trans_diff_m, reg2.prior_trans_diff_m, 1e-10);
}

// 6. Co-source conservative sigma scaling inflates plane covariance by scale^2 cleanly.
TEST(P1SupervisionAndBridges, CoSourceSigmaScaleConservativelyInflatesCovariance)
{
    const Eigen::Vector3d n(0.0, 1.0, 0.0);
    const Eigen::Vector3d q(0.0, -2.5, 0.0);
    std::vector<Eigen::Vector3d> pts;
    Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero();
    for(double x = -2.0; x <= 2.0; x += 0.5)
    {
        for(double z = -1.0; z <= 1.0; z += 0.5)
        {
            Eigen::Vector3d p(x, -2.5, z);
            pts.push_back(p);
            const Eigen::Vector3d d = p - q;
            scatter += d * d.transpose();
        }
    }
    scatter /= static_cast<double>(pts.size());
    const auto est = pgo::computePlaneTangentCovariance(pts, q, n, scatter);
    ASSERT_TRUE(est.valid);

    const double cosource_scale = 2.0;
    const Eigen::Matrix3d scaled =
        pgo::scalePlaneTangentCovariance(est.cov_tangent, n, q, cosource_scale, cosource_scale);
    EXPECT_TRUE(scaled.isApprox(est.cov_tangent * (cosource_scale * cosource_scale), 1e-10));
}
