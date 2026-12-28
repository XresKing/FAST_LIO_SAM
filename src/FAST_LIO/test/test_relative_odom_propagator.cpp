#include "relative_odom_propagator.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <vector>

namespace
{

Eigen::Matrix3d so3Exp(const Eigen::Vector3d& omega)
{
    const double angle = omega.norm();
    if(angle < 1e-12)
    {
        return Eigen::Matrix3d::Identity() + pgo::skew(omega);
    }
    return Eigen::AngleAxisd(angle, omega / angle).toRotationMatrix();
}

Eigen::Vector3d so3Log(const Eigen::Matrix3d& R)
{
    const Eigen::AngleAxisd aa(R);
    return aa.angle() * aa.axis();
}

Eigen::Matrix<double, 6, 1> se3LocalCoordRight(const Eigen::Isometry3d& T_ref,
                                               const Eigen::Isometry3d& T_pert)
{
    const Eigen::Isometry3d dT = T_ref.inverse() * T_pert;
    Eigen::Matrix<double, 6, 1> xi;
    xi.head<3>() = so3Log(dT.linear());
    // For infinitesimal dT = Exp([w, v]), dT.translation() = v + O(||xi||^2).
    xi.tail<3>() = dT.translation();
    return xi;
}

} // namespace

TEST(RelativeOdomPropagatorTest, PureBlindImuFollowsPolynomialTimeScaling)
{
    const Eigen::Isometry3d T0 = Eigen::Isometry3d::Identity();
    const Eigen::Matrix3d R_wi = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d acc(0.0, 0.0, 9.81);
    const Eigen::Vector3d zero = Eigen::Vector3d::Zero();
    const Eigen::Vector3d cov_acc = Eigen::Vector3d::Constant(0.4);
    const Eigen::Vector3d cov_gyr = Eigen::Vector3d::Constant(0.1);

    // 1. Pure accelerometer white noise (at fixed 200 Hz IMU rate): var(p) ~ O(T^3), var(theta) ~ O(T).
    pgo::RelativeOdomPropagator prop_1s;
    pgo::RelativeOdomPropagator prop_2s;
    prop_1s.resetAtKeyframe(0.0, T0, pgo::RelativeOdomPropagator::Matrix9::Zero());
    prop_2s.resetAtKeyframe(0.0, T0, pgo::RelativeOdomPropagator::Matrix9::Zero());

    const double dt = 0.005;
    for(int i = 0; i < 200; ++i)
    {
        prop_1s.propagateImuStep(dt, R_wi, acc, zero, cov_acc, zero, zero);
    }
    for(int i = 0; i < 400; ++i)
    {
        prop_2s.propagateImuStep(dt, R_wi, acc, zero, cov_acc, zero, zero);
    }

    const double var_p_1s = prop_1s.covariance15()(0, 0);
    const double var_p_2s = prop_2s.covariance15()(0, 0);
    EXPECT_GT(var_p_1s, 0.0);
    EXPECT_NEAR(var_p_2s / var_p_1s, 8.0, 0.15); // 2^3 = 8

    // 2. Pure initial accelerometer bias uncertainty: var(p) = (0.5 * sigma_ba * T^2)^2 ~ O(T^4).
    pgo::RelativeOdomPropagator::Matrix9 P_vb = pgo::RelativeOdomPropagator::Matrix9::Zero();
    const double sigma_ba = 0.05;
    P_vb.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * (sigma_ba * sigma_ba);

    pgo::RelativeOdomPropagator prop_ba_1s;
    pgo::RelativeOdomPropagator prop_ba_2s;
    prop_ba_1s.resetAtKeyframe(0.0, T0, P_vb);
    prop_ba_2s.resetAtKeyframe(0.0, T0, P_vb);
    for(int i = 0; i < 200; ++i)
    {
        prop_ba_1s.propagateImuStep(dt, R_wi, acc, zero, zero, zero, zero);
    }
    for(int i = 0; i < 400; ++i)
    {
        prop_ba_2s.propagateImuStep(dt, R_wi, acc, zero, zero, zero, zero);
    }

    EXPECT_NEAR(prop_ba_1s.covariance15()(0, 0), std::pow(0.5 * sigma_ba * 1.0 * 1.0, 2), 1e-6);
    EXPECT_NEAR(prop_ba_2s.covariance15()(0, 0) / prop_ba_1s.covariance15()(0, 0), 16.0, 1e-3);

    // 3. Pure gyro noise: var(theta) ~ O(T).
    pgo::RelativeOdomPropagator prop_g1;
    pgo::RelativeOdomPropagator prop_g2;
    prop_g1.resetAtKeyframe(0.0, T0, pgo::RelativeOdomPropagator::Matrix9::Zero());
    prop_g2.resetAtKeyframe(0.0, T0, pgo::RelativeOdomPropagator::Matrix9::Zero());
    for(int i = 0; i < 200; ++i)
    {
        prop_g1.propagateImuStep(dt, R_wi, acc, cov_gyr, zero, zero, zero);
    }
    for(int i = 0; i < 400; ++i)
    {
        prop_g2.propagateImuStep(dt, R_wi, acc, cov_gyr, zero, zero, zero);
    }
    EXPECT_NEAR(prop_g2.covariance15()(3, 3) / prop_g1.covariance15()(3, 3), 2.0, 1e-6);
}

TEST(RelativeOdomPropagatorTest, CorridorNullspaceClampsLateralAndIntegratesAxialImu)
{
    const Eigen::Isometry3d T0 = Eigen::Isometry3d::Identity();
    const Eigen::Matrix3d R_wi = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d acc(0.0, 0.0, 9.81);
    const Eigen::Vector3d cov_gyr = Eigen::Vector3d::Constant(0.1);
    const Eigen::Vector3d cov_acc = Eigen::Vector3d::Constant(0.5);
    const Eigen::Vector3d cov_bg = Eigen::Vector3d::Constant(1e-4);
    const Eigen::Vector3d cov_ba = Eigen::Vector3d::Constant(1e-4);

    pgo::RelativeOdomPropagator::Matrix9 P_vb = pgo::RelativeOdomPropagator::Matrix9::Zero();
    P_vb.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (0.08 * 0.08); // 8 cm/s vel std
    P_vb.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * (0.005 * 0.005);
    P_vb.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * (0.03 * 0.03);

    pgo::RelativeOdomPropagator corridor_prop;
    pgo::RelativeOdomPropagator blind_prop;
    corridor_prop.resetAtKeyframe(0.0, T0, P_vb);
    blind_prop.resetAtKeyframe(0.0, T0, P_vb);

    // Ideal X-axis corridor: strong LiDAR Fisher information in Y, Z, and all 3 rotations,
    // strictly ZERO LiDAR information along X translation (index 0).
    pgo::Matrix6 I_corridor = pgo::Matrix6::Zero();
    I_corridor(1, 1) = 2.0e4; // ~7.1 mm std
    I_corridor(2, 2) = 2.0e4;
    I_corridor(3, 3) = 4.0e5; // ~1.58 mrad std
    I_corridor(4, 4) = 4.0e5;
    I_corridor(5, 5) = 4.0e5;

    const double dt = 0.005;
    for(int scan = 0; scan < 5; ++scan)
    {
        for(int step = 0; step < 20; ++step)
        {
            corridor_prop.propagateImuStep(dt, R_wi, acc, cov_gyr, cov_acc, cov_bg, cov_ba);
            blind_prop.propagateImuStep(dt, R_wi, acc, cov_gyr, cov_acc, cov_bg, cov_ba);
        }
        corridor_prop.updateLidarFisher(I_corridor);
    }

    const auto& C_corr = corridor_prop.covariance15();
    const auto& C_blind = blind_prop.covariance15();

    // Lateral Y/Z std must be tightly clamped by LiDAR (< 8 mm).
    EXPECT_LT(std::sqrt(C_corr(1, 1)), 0.008);
    EXPECT_LT(std::sqrt(C_corr(2, 2)), 0.008);

    // Axial X translation has zero direct LiDAR information (and tilt coupling is clamped by
    // pitch LiDAR info, so axial X remains governed by IMU velocity + accel + bias integration,
    // orders of magnitude larger than lateral Y/Z!).
    const double expected_axial_var_no_tilt =
        (0.08 * 0.5) * (0.08 * 0.5) + C_blind(0, 0) - C_blind(0, 0); // sanity anchor
    (void)expected_axial_var_no_tilt;
    EXPECT_GT(C_corr(0, 0), 15.0 * C_corr(1, 1));
    EXPECT_NEAR(std::sqrt(C_corr(0, 0)), 0.041, 0.006); // ~0.08 m/s * 0.5 s = 4.0 cm
}

TEST(RelativeOdomPropagatorTest, TerminalExtrinsicMappingMatchesFiniteDifferenceOnSE3)
{
    Eigen::Isometry3d T_wi_a = Eigen::Isometry3d::Identity();
    T_wi_a.linear() = so3Exp(Eigen::Vector3d(0.1, -0.2, 0.4));
    T_wi_a.translation() = Eigen::Vector3d(1.0, -2.0, 0.5);

    Eigen::Isometry3d T_wi_b = Eigen::Isometry3d::Identity();
    T_wi_b.linear() = so3Exp(Eigen::Vector3d(0.15, -0.1, 0.7));
    T_wi_b.translation() = Eigen::Vector3d(2.2, -1.5, 0.6);

    Eigen::Isometry3d T_il = Eigen::Isometry3d::Identity();
    T_il.linear() = so3Exp(Eigen::Vector3d(0.03, -0.04, 1.57));
    T_il.translation() = Eigen::Vector3d(-0.01, -0.02, 0.06);

    const Eigen::Isometry3d T_wl_a = T_wi_a * T_il;
    const Eigen::Isometry3d T_wl_b = T_wi_b * T_il;
    const Eigen::Isometry3d Z_ab_nom = T_wl_a.inverse() * T_wl_b;

    // Numerical Jacobian from world-anchored relative error [dp_rel_W, dtheta_rel_W] at b
    // to right-local LiDAR relative pose error on Z_ab = T_wl_a^{-1} T_wl_b.
    const double eps = 1e-7;
    pgo::Matrix6 J_num = pgo::Matrix6::Zero();
    for(int j = 0; j < 6; ++j)
    {
        Eigen::Matrix<double, 6, 1> dz = Eigen::Matrix<double, 6, 1>::Zero();
        dz(j) = eps;
        Eigen::Isometry3d T_wi_b_pert = Eigen::Isometry3d::Identity();
        // dtheta_rel_W = R_b * dtheta_b  =>  R_b_pert = R_b * Exp(R_b^T * dtheta_rel_W)
        T_wi_b_pert.linear() =
            T_wi_b.linear() * so3Exp(T_wi_b.linear().transpose() * dz.tail<3>());
        T_wi_b_pert.translation() = T_wi_b.translation() + dz.head<3>();

        const Eigen::Isometry3d Z_ab_pert = T_wl_a.inverse() * (T_wi_b_pert * T_il);
        J_num.col(j) = se3LocalCoordRight(Z_ab_nom, Z_ab_pert) / eps;
    }

    pgo::RelativeOdomPropagator prop;
    prop.resetAtKeyframe(0.0, T_wl_a, pgo::RelativeOdomPropagator::Matrix9::Identity() * 0.01);
    prop.propagateImuStep(0.1, T_wi_b.linear(), Eigen::Vector3d(0.2, -0.1, 9.8),
                          Eigen::Vector3d::Constant(0.1),
                          Eigen::Vector3d::Constant(0.4),
                          Eigen::Vector3d::Constant(1e-4),
                          Eigen::Vector3d::Constant(1e-4));

    pgo::Matrix6 cov_analytic = pgo::Matrix6::Zero();
    ASSERT_TRUE(prop.terminalLidarRightCovariance(
        T_wi_b.linear(), T_il, T_wl_b, cov_analytic));

    const pgo::Matrix6 cov_fd =
        J_num * prop.covariance15().topLeftCorner<6, 6>() * J_num.transpose();
    EXPECT_LT((cov_analytic - cov_fd).cwiseAbs().maxCoeff(), 1e-8);
}

TEST(RelativeOdomPropagatorTest, DroppedKeyframeMergeMatchesAdjointChainComposition)
{
    Eigen::Isometry3d T0 = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d T1 = Eigen::Isometry3d::Identity();
    T1.linear() = so3Exp(Eigen::Vector3d(0.0, 0.0, 0.25));
    T1.translation() = Eigen::Vector3d(1.0, 0.1, 0.0);

    Eigen::Isometry3d T2 = Eigen::Isometry3d::Identity();
    T2.linear() = so3Exp(Eigen::Vector3d(0.02, -0.01, 0.55));
    T2.translation() = Eigen::Vector3d(1.9, 0.5, 0.05);

    const Eigen::Isometry3d T_il = Eigen::Isometry3d::Identity();

    pgo::RelativeOdomPropagator seg1;
    seg1.resetAtKeyframe(0.0, T0, pgo::RelativeOdomPropagator::Matrix9::Zero());
    seg1.propagateImuStep(0.1, T1.linear(), Eigen::Vector3d(0.0, 0.0, 9.81),
                          Eigen::Vector3d::Constant(0.1),
                          Eigen::Vector3d::Constant(0.5),
                          Eigen::Vector3d::Zero(),
                          Eigen::Vector3d::Zero());
    pgo::Matrix6 cov_01 = pgo::Matrix6::Zero();
    ASSERT_TRUE(seg1.terminalLidarRightCovariance(T1.linear(), T_il, T1, cov_01));

    pgo::RelativeOdomPropagator seg2;
    seg2.resetAtKeyframe(0.5, T1, pgo::RelativeOdomPropagator::Matrix9::Zero());
    seg2.propagateImuStep(0.1, T2.linear(), Eigen::Vector3d(0.1, 0.0, 9.81),
                          Eigen::Vector3d::Constant(0.1),
                          Eigen::Vector3d::Constant(0.5),
                          Eigen::Vector3d::Zero(),
                          Eigen::Vector3d::Zero());
    pgo::Matrix6 cov_12 = pgo::Matrix6::Zero();
    ASSERT_TRUE(seg2.terminalLidarRightCovariance(T2.linear(), T_il, T2, cov_12));

    seg2.prependDroppedInterval(cov_01, T0, T1);
    pgo::Matrix6 cov_02_merged = pgo::Matrix6::Zero();
    ASSERT_TRUE(seg2.terminalLidarRightCovariance(T2.linear(), T_il, T2, cov_02_merged));

    const pgo::Matrix6 expected = pgo::propagateChainCovariance(
        {T0.inverse() * T1, T1.inverse() * T2}, {cov_01, cov_12});
    EXPECT_LT((cov_02_merged - expected).cwiseAbs().maxCoeff(), 1e-10);
    EXPECT_TRUE(seg2.effectiveStartPoseLidar().isApprox(T0, 1e-12));
}

TEST(RelativeOdomPropagatorTest, EmpiricalBayesFisherIsWeightInvariantAndDensityNormalized)
{
    std::vector<Eigen::Vector3d> dense_pts;
    std::vector<Eigen::Vector3d> sparse_pts;
    for(int az = 0; az < 24; ++az)
    {
        const double phi = -M_PI + (az + 0.5) * (2.0 * M_PI / 24.0);
        for(int sub = 0; sub < 4; ++sub)
        {
            const double r = 6.0 + 0.2 * sub;
            const Eigen::Vector3d p(r * std::cos(phi), r * std::sin(phi), -1.0);
            dense_pts.push_back(p);
            if(sub == 0)
            {
                sparse_pts.push_back(p);
            }
        }
    }
    const int patches_dense = pgo::RelativeOdomPropagator::countSphericalPatches(dense_pts, 24, 12, 1.5);
    const int patches_sparse = pgo::RelativeOdomPropagator::countSphericalPatches(sparse_pts, 24, 12, 1.5);
    EXPECT_EQ(patches_dense, 24);
    EXPECT_EQ(patches_sparse, 24);

    // Range-scale invariance with default solid-angle macro-facets on S^2 (10, 6, 0.0):
    std::vector<Eigen::Vector3d> scaled_pts;
    scaled_pts.reserve(dense_pts.size());
    for(const auto& p : dense_pts)
    {
        scaled_pts.push_back(5.0 * p);
    }
    const int sa_base = pgo::RelativeOdomPropagator::countSphericalPatches(dense_pts);
    const int sa_scaled = pgo::RelativeOdomPropagator::countSphericalPatches(scaled_pts);
    EXPECT_EQ(sa_base, sa_scaled);
    EXPECT_LE(sa_base, 10);

    // Doubling/quadrupling points on the exact same 24 macro-patches with identical per-point
    // geometry and RMS residual (3 cm) must yield the EXACT same Fisher information!
    const pgo::Matrix6 G_sparse = pgo::Matrix6::Identity() * 24.0;
    const pgo::Matrix6 G_dense = pgo::Matrix6::Identity() * 96.0;
    const double r2 = 0.03 * 0.03;

    const pgo::Matrix6 I_sparse = pgo::RelativeOdomPropagator::computeEmpiricalBayesFisherWorld(
        G_sparse, Eigen::Matrix3d::Identity(), 24, patches_sparse, 24.0 * r2, 24.0, 0.015);
    const pgo::Matrix6 I_dense = pgo::RelativeOdomPropagator::computeEmpiricalBayesFisherWorld(
        G_dense, Eigen::Matrix3d::Identity(), 96, patches_dense, 96.0 * r2, 96.0, 0.015);
    EXPECT_LT((I_sparse - I_dense).cwiseAbs().maxCoeff(), 1e-9);

    // Scaling all measurement weights w_i by an arbitrary factor c > 0 must leave I_world invariant.
    const double c2 = 7.5 * 7.5;
    const pgo::Matrix6 I_weighted = pgo::RelativeOdomPropagator::computeEmpiricalBayesFisherWorld(
        c2 * G_dense, Eigen::Matrix3d::Identity(), 96, patches_dense, c2 * 96.0 * r2, c2 * 96.0, 0.015);
    EXPECT_LT((I_weighted - I_dense).cwiseAbs().maxCoeff(), 1e-9);
}

TEST(RelativeOdomPropagatorTest, NonFinitePriorFallsBackToConservativeCapNotZero)
{
    pgo::RelativeOdomPropagator prop;
    pgo::RelativeOdomPropagator::PriorCapConfig cap;
    cap.max_vel_sigma_mps = 0.25;
    cap.max_bg_sigma_rps = 0.04;
    cap.max_ba_sigma_mps2 = 0.18;

    pgo::RelativeOdomPropagator::Matrix9 nan_prior =
        pgo::RelativeOdomPropagator::Matrix9::Identity() * 0.01;
    nan_prior(2, 2) = std::numeric_limits<double>::quiet_NaN();

    prop.resetAtKeyframe(0.0, Eigen::Isometry3d::Identity(), nan_prior, cap);
    EXPECT_EQ(prop.priorFallbackHits(), 1u);
    const auto P_vb = prop.covariance15().bottomRightCorner<9, 9>();
    EXPECT_TRUE(P_vb.allFinite());
    EXPECT_NEAR(P_vb(0, 0), 0.25 * 0.25, 1e-12);
    EXPECT_NEAR(P_vb(3, 3), 0.04 * 0.04, 1e-12);
    EXPECT_NEAR(P_vb(6, 6), 0.18 * 0.18, 1e-12);
    // Must strictly be positive definite, never zero!
    EXPECT_GT(P_vb.eigenvalues().real().minCoeff(), 0.0);
}
