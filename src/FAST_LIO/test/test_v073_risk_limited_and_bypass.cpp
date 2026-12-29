#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <vector>

#include "pose_graph.hpp"
#include "risk_limited_fusion.hpp"

namespace
{

pgo::Matrix6 makeSpd6(const Eigen::Matrix<double, 6, 1>& diag_vals)
{
    Eigen::AngleAxisd aa(0.3, Eigen::Vector3d(1.0, -2.0, 0.5).normalized());
    pgo::Matrix6 Q = pgo::Matrix6::Zero();
    Q.topLeftCorner<3, 3>() = aa.toRotationMatrix();
    Q.bottomRightCorner<3, 3>() = aa.toRotationMatrix();
    pgo::Matrix6 M = Q * diag_vals.asDiagonal() * Q.transpose();
    return 0.5 * (M + M.transpose());
}

KeyFrameData makeSyntheticKf(std::uint64_t frame_id,
                             double stamp,
                             double x,
                             double y,
                             double z,
                             double mu_min = 1.0)
{
    KeyFrameData kf;
    kf.frontend_frame_id = frame_id;
    kf.stamp = stamp;
    kf.odom_pose_lidar = Eigen::Isometry3d::Identity();
    kf.odom_pose_lidar.translation() = Eigen::Vector3d(x, y, z);
    kf.cloud_lidar.reset(new pcl::PointCloud<pcl::PointXYZINormal>());
    pcl::PointXYZINormal p;
    p.x = 1.0f; p.y = 0.0f; p.z = 0.0f;
    kf.cloud_lidar->push_back(p);
    kf.geometry.valid = true;
    kf.geometry.mu_valid = true;
    kf.geometry.mu = Eigen::Matrix<double, 6, 1>::Constant(mu_min);
    kf.in_degenerate_regime = (mu_min < 0.30);
    kf.interval.start_stamp = std::max(0.0, stamp - 1.0);
    kf.interval.end_stamp = stamp;
    kf.interval.last_frame_id = frame_id;
    kf.interval.samples = 1;
    return kf;
}

bool waitForAccepted(PgoBackend& backend, std::uint64_t frame_id, int max_tries = 200)
{
    bool accepted = false;
    for(int i = 0; i < max_tries; ++i)
    {
        if(backend.getFrameResult(frame_id, accepted))
            return accepted;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return false;
}

} // namespace

TEST(RiskLimitedFusionTest, LoopDirectionalMseIdentityAndSignFlip)
{
    pgo::RiskLimitedConfig cfg;
    cfg.enabled = true;
    cfg.loop_min_worst_eig_margin = 0.0;
    cfg.loop_min_trace_gain = 1e-6;

    Eigen::Matrix<double, 6, 1> p_diag, r_diag;
    p_diag << 0.01, 0.01, 0.01, 0.25, 0.25, 0.25;
    r_diag << 0.002, 0.002, 0.002, 0.04, 0.04, 0.04;
    const pgo::Matrix6 P = makeSpd6(p_diag);
    const pgo::Matrix6 R = makeSpd6(r_diag);
    const pgo::Matrix6 S = P + R;
    const pgo::Matrix6 K = P * S.inverse();
    const pgo::Matrix6 I6 = pgo::Matrix6::Identity();
    const pgo::Matrix6 P_post = (I6 - K) * P * (I6 - K).transpose() + K * R * K.transpose();

    // Small bias (well inside P + R): admitted and exact algebraic identity holds.
    const pgo::Matrix6 B_small = 0.1 * S;
    const pgo::Matrix6 M_direct = P - P_post - K * B_small * K.transpose();
    const pgo::Matrix6 M_equiv = K * (S - B_small) * K.transpose();
    EXPECT_LT((M_direct - M_equiv).cwiseAbs().maxCoeff(), 1e-12);

    const pgo::RiskEvaluationResult r_small =
        pgo::evaluateLoopRiskLimited(P, R, B_small, 10.0, nullptr, cfg);
    ASSERT_TRUE(r_small.valid);
    EXPECT_TRUE(r_small.admitted);
    EXPECT_GT(r_small.min_active_mse_margin, 0.0);

    // Large systematic bias along one direction (> P + R): sign flips negative -> rejected.
    pgo::Matrix6 B_large = B_small;
    B_large(3, 3) += 1.5;
    const pgo::RiskEvaluationResult r_large =
        pgo::evaluateLoopRiskLimited(P, R, B_large, 10.0, nullptr, cfg);
    ASSERT_TRUE(r_large.valid);
    EXPECT_FALSE(r_large.admitted);
    EXPECT_LT(r_large.min_active_mse_margin, 0.0);
    EXPECT_EQ(r_large.rejection_reason, "risk_mse_margin_negative");

    // Weakly conditioned outdoor registration (like Offroad1: fitness=0.076, norm_eig_ratio=0.011)
    pgo::Matrix6 H_weak = pgo::Matrix6::Identity() * 100.0;
    H_weak.topLeftCorner<3, 3>() *= 100.0; // scale by L_c^2
    H_weak(3, 3) = 1.1; // weak translation ratio ~0.011
    const pgo::Matrix6 B_offroad =
        pgo::buildLoopBiasEllipsoid(H_weak, 10.0, 0.0764, 0.98, 0.30, cfg);
    EXPECT_GT(B_offroad(3, 3), 1.0); // unaveraged, un-clamped weak-axis bias exceeds R_max=0.25
    const pgo::RiskEvaluationResult r_offroad =
        pgo::evaluateLoopRiskLimited(P, R, B_offroad, 10.0, nullptr, cfg);
    EXPECT_FALSE(r_offroad.admitted);
}

TEST(RiskLimitedFusionTest, PlaneRiskGateRejectsTightPriorAdmitsDegenerate)
{
    pgo::RiskLimitedConfig cfg;
    cfg.enabled = true;
    cfg.enable_plane_risk_gate = true;
    cfg.plane_min_worst_eig_margin = 0.0;

    // 3x6 Jacobian observing translation z directly.
    Eigen::Matrix<double, 3, 6> H = Eigen::Matrix<double, 3, 6>::Zero();
    H(0, 0) = 1.0;
    H(1, 1) = 1.0;
    H(2, 5) = 1.0;

    Eigen::Matrix3d R_plane = Eigen::Vector3d(1e-4, 1e-4, 1e-4).asDiagonal();
    const Eigen::Matrix3d B_plane =
        pgo::buildPlaneBiasEllipsoid(0.04, 1.5, false, 2.5, cfg);

    // Very tight prior pose covariance: plane bias exceeds S = H P H^T + R -> reject!
    pgo::Matrix6 P_tight = pgo::Matrix6::Identity() * 1e-5;
    const pgo::RiskEvaluationResult res_tight =
        pgo::evaluatePlaneRiskLimited(P_tight, H, R_plane, B_plane, 5.0, cfg);
    ASSERT_TRUE(res_tight.valid);
    EXPECT_FALSE(res_tight.admitted);
    EXPECT_LT(res_tight.min_active_mse_margin, 0.0);

    // Grown weak-axis prior variance (corridor drift): S > B -> admit!
    pgo::Matrix6 P_weak = pgo::Matrix6::Identity() * 1e-2;
    P_weak(5, 5) = 0.10;
    const pgo::RiskEvaluationResult res_weak =
        pgo::evaluatePlaneRiskLimited(P_weak, H, R_plane, B_plane, 5.0, cfg);
    ASSERT_TRUE(res_weak.valid);
    EXPECT_TRUE(res_weak.admitted);
    EXPECT_GT(res_weak.min_active_mse_margin, 0.0);
}

TEST(StatefulFidelityBypassTest, EnterRollbackToNativeAndExitToRigidFrozen)
{
    PgoConfig cfg;
    cfg.enabled = true;
    cfg.enable_loop_factors = true;
    cfg.enable_mu_loop_covariance = false;
    cfg.native_fidelity_bypass_en = true;
    cfg.bypass_exit_window_kfs = 3;
    cfg.bypass_exit_trans_tol_m = 0.005;
    cfg.bypass_exit_rot_tol_deg = 0.15;
    cfg.bypass_identity_snap_trans_m = 0.002;
    cfg.bypass_identity_snap_rot_deg = 0.05;
    cfg.risk_limited.enabled = true;
    cfg.risk_limited.enable_loop_rollback = true;
    cfg.risk_limited.loop_rollback_max_res = 25.0;
    cfg.structural.enable_plane_priors = false;
    cfg.structural.enable_cylinder_priors = false;
    cfg.enable_gravity_factors = false;
    cfg.odom_covariance.enabled = false;
    cfg.loop_candidate_num = 0;

    PgoBackend backend(cfg);
    backend.start();

    // Feed 5 keyframes along X; verify initial NativeBypass (exact odom pose).
    for(std::uint64_t i = 1; i <= 5; ++i)
    {
        ASSERT_TRUE(backend.enqueueKeyframe(makeSyntheticKf(i, static_cast<double>(i), static_cast<double>(i - 1), 0.0, 0.0)));
        ASSERT_TRUE(waitForAccepted(backend, i));
    }
    EXPECT_EQ(backend.fidelityBypassMode(), PgoBackend::FidelityBypassMode::NativeBypass);
    Eigen::Isometry3d m2o = Eigen::Isometry3d::Identity();
    ASSERT_TRUE(backend.getMapToOdom(m2o));
    EXPECT_LT(m2o.translation().norm(), 1e-12);

    // 1. Inject a wildly corrupted loop -> must be rolled back immediately and stay NativeBypass!
    LoopConstraint bad_loop;
    bad_loop.source_id = 4;
    bad_loop.target_id = 0;
    bad_loop.relative_pose = Eigen::Isometry3d::Identity();
    bad_loop.relative_pose.translation() = Eigen::Vector3d(50.0, 0.0, 0.0);
    bad_loop.fitness_score = 0.01;
    bad_loop.converged = true;
    bad_loop.verified = true;
    backend.applyLoopConstraintForTest(makeSyntheticKf(5, 5.0, 4.0, 0.0, 0.0), bad_loop);
    EXPECT_EQ(backend.loopRolledBackCount(), 1u);
    EXPECT_EQ(backend.nonOdomInterventions(), 0u);
    EXPECT_EQ(backend.fidelityBypassMode(), PgoBackend::FidelityBypassMode::NativeBypass);

    // 2. Inject a consistent small-correction loop -> enters Enhanced mode.
    LoopConstraint good_loop;
    good_loop.source_id = 4;
    good_loop.target_id = 0;
    good_loop.relative_pose = Eigen::Isometry3d::Identity();
    good_loop.relative_pose.translation() = Eigen::Vector3d(4.15, 0.0, 0.0);
    good_loop.fitness_score = 0.01;
    good_loop.converged = true;
    good_loop.verified = true;
    backend.applyLoopConstraintForTest(makeSyntheticKf(5, 5.0, 4.0, 0.0, 0.0), good_loop);
    EXPECT_EQ(backend.loopRolledBackCount(), 1u);
    EXPECT_EQ(backend.fidelityBypassMode(), PgoBackend::FidelityBypassMode::Enhanced);
    EXPECT_GE(backend.fidelityEnterCount(), 1u);

    Eigen::Isometry3d m2o_enhanced = Eigen::Isometry3d::Identity();
    ASSERT_TRUE(backend.getMapToOdom(m2o_enhanced));
    EXPECT_GT(m2o_enhanced.translation().norm(), 0.01);

    // 3. Feed nominal healthy keyframes -> exits Enhanced into RigidFrozenBypass with C0 continuity!
    for(std::uint64_t i = 6; i <= 10; ++i)
    {
        ASSERT_TRUE(backend.enqueueKeyframe(makeSyntheticKf(i, static_cast<double>(i), static_cast<double>(i - 1), 0.0, 0.0, 1.0)));
        ASSERT_TRUE(waitForAccepted(backend, i));
    }
    EXPECT_EQ(backend.fidelityBypassMode(), PgoBackend::FidelityBypassMode::RigidFrozenBypass);
    EXPECT_GE(backend.fidelityExitCount(), 1u);

    Eigen::Isometry3d m2o_frozen = Eigen::Isometry3d::Identity();
    ASSERT_TRUE(backend.getMapToOdom(m2o_frozen));
    EXPECT_LT((m2o_frozen.translation() - m2o_enhanced.translation()).norm(), 0.01);

    backend.stop();
}
