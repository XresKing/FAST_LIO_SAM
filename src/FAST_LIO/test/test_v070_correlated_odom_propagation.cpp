#include "pgo_measurements.hpp"
#include "relative_odom_propagator.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace
{

Eigen::Matrix3d so3Exp(const Eigen::Vector3d& omega)
{
    const double angle = omega.norm();
    if(angle < 1e-12)
        return Eigen::Matrix3d::Identity() + pgo::skew(omega);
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
    xi.tail<3>() = dT.translation();
    return xi;
}

// Runs a synthetic 4.0 s degenerate X-axis corridor segmented at keyframe interval kf_dt_s.
// Returns (independent_chain_cov, correlated_chain_cov, true_single_pass_cov).
struct SpacingResult
{
    pgo::Matrix6 indep_cov = pgo::Matrix6::Zero();
    pgo::Matrix6 corr_cov = pgo::Matrix6::Zero();
    pgo::Matrix15 corr_joint_15 = pgo::Matrix15::Zero();
    pgo::Matrix6 single_pass_cov = pgo::Matrix6::Zero();
    std::vector<Eigen::Isometry3d> deltas;
    std::vector<pgo::CorrelatedOdomSummary> summaries;
};

SpacingResult runCorridorSpacing(double kf_dt_s, bool with_lidar_updates, bool exact_zero_g_static = false)
{
    SpacingResult out;
    const double total_s = 4.0;
    const double imu_dt = 0.01;
    const int total_steps = static_cast<int>(std::llround(total_s / imu_dt));
    const int kf_steps = static_cast<int>(std::llround(kf_dt_s / imu_dt));
    const Eigen::Matrix3d R_wi = Eigen::Matrix3d::Identity();
    const Eigen::Isometry3d T_il = Eigen::Isometry3d::Identity();
    const Eigen::Vector3d acc = exact_zero_g_static ? Eigen::Vector3d::Zero() : Eigen::Vector3d(0.0, 0.0, 9.81);
    const double speed_x = exact_zero_g_static ? 0.0 : 1.0;
    const Eigen::Vector3d cov_gyr = Eigen::Vector3d::Constant(0.02);
    const Eigen::Vector3d cov_acc = Eigen::Vector3d::Constant(0.08);
    const Eigen::Vector3d cov_bg = Eigen::Vector3d::Constant(1e-5);
    const Eigen::Vector3d cov_ba = Eigen::Vector3d::Constant(1e-4);

    // Initial inertial uncertainty with STRONG accel bias + velocity error (classic corridor drift driver).
    pgo::Matrix9 P_vb0 = pgo::Matrix9::Zero();
    P_vb0.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * (0.05 * 0.05);
    P_vb0.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * (0.004 * 0.004);
    P_vb0.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * (0.06 * 0.06);

    // Ideal X-axis corridor Fisher: strong Y/Z and rotations, strictly ZERO on X translation.
    pgo::Matrix6 I_corridor = pgo::Matrix6::Zero();
    I_corridor(1, 1) = 2.0e4;
    I_corridor(2, 2) = 2.0e4;
    I_corridor(3, 3) = 4.0e5;
    I_corridor(4, 4) = 4.0e5;
    I_corridor(5, 5) = 4.0e5;

    // 1. Single-pass continuous ground-truth linear covariance over full [0, 4s]
    pgo::RelativeOdomPropagator full_prop;
    full_prop.resetAtKeyframe(0.0, Eigen::Isometry3d::Identity(), P_vb0);
    for(int step = 1; step <= total_steps; ++step)
    {
        full_prop.propagateImuStep(imu_dt, R_wi, acc, cov_gyr, cov_acc, cov_bg, cov_ba);
        if(with_lidar_updates && (step % 10 == 0))
            full_prop.updateLidarFisher(I_corridor);
    }
    Eigen::Isometry3d T_end = Eigen::Isometry3d::Identity();
    T_end.translation().x() = speed_x * total_s;
    EXPECT_TRUE(full_prop.terminalLidarRightCovariance(R_wi, T_il, T_end, out.single_pass_cov));

    // 2. Segmented keyframe chain at spacing kf_dt_s
    std::vector<Eigen::Isometry3d> deltas;
    std::vector<pgo::Matrix6> step_covs;
    std::vector<pgo::CorrelatedOdomSummary> summaries;
    pgo::Matrix9 current_P_vb = P_vb0;

    for(int seg_start = 0; seg_start < total_steps; seg_start += kf_steps)
    {
        const int seg_end = std::min(total_steps, seg_start + kf_steps);
        Eigen::Isometry3d T_a = Eigen::Isometry3d::Identity();
        T_a.translation().x() = speed_x * (seg_start * imu_dt);
        Eigen::Isometry3d T_b = Eigen::Isometry3d::Identity();
        T_b.translation().x() = speed_x * (seg_end * imu_dt);

        pgo::RelativeOdomPropagator seg;
        seg.resetAtKeyframe(seg_start * imu_dt, T_a, current_P_vb);
        for(int step = seg_start + 1; step <= seg_end; ++step)
        {
            seg.propagateImuStep(imu_dt, R_wi, acc, cov_gyr, cov_acc, cov_bg, cov_ba);
            if(with_lidar_updates && (step % 10 == 0))
                seg.updateLidarFisher(I_corridor);
        }
        pgo::CorrelatedOdomSummary sum;
        EXPECT_TRUE(seg.terminalCorrelatedSummary(R_wi, T_il, T_b, sum));
        deltas.push_back(T_a.inverse() * T_b);
        step_covs.push_back(sum.cov_lidar);
        summaries.push_back(sum);

        // Next segment starts with the true evolved marginal P_vb (note: independent chain ignores cross-corr!)
        current_P_vb = seg.covariance15().bottomRightCorner<9, 9>();
    }

    out.indep_cov = pgo::propagateChainCovariance(deltas, step_covs);
    out.corr_cov = pgo::propagateCorrelatedChainCovariance(
        deltas, step_covs, summaries, &out.corr_joint_15);
    out.deltas = deltas;
    out.summaries = summaries;
    return out;
}

} // namespace

TEST(V070CorrelatedOdomTest, KeyframeSpacingInvarianceAndMonteCarloNEES)
{
    const std::vector<double> spacings = {0.2, 0.5, 1.0, 2.0};

    // Part A: Exact 9-DoF Markov regime (acc=0, T=I) pure-IMU invariance < 1e-10 across all spacings!
    for(double dt_kf : spacings)
    {
        const SpacingResult r = runCorridorSpacing(dt_kf, false, true);
        const double rel_corr =
            (r.corr_cov - r.single_pass_cov).norm() / std::max(1e-12, r.single_pass_cov.norm());
        EXPECT_LT(rel_corr, 1e-10) << "Pure IMU correlated chain failed at kf_dt=" << dt_kf;
    }

    // Part B: Degenerate corridor WITH LiDAR updates (M1 independent shrinks non-physically!)
    const SpacingResult r_02 = runCorridorSpacing(0.2, true);
    const SpacingResult r_20 = runCorridorSpacing(2.0, true);
    const double var_x_true = r_02.single_pass_cov(3, 3); // trans_x in [rot(0..2), trans(3..5)]
    const double var_x_indep_02 = r_02.indep_cov(3, 3);
    const double var_x_indep_20 = r_20.indep_cov(3, 3);
    std::cout << "[M1.5 CorridorSpacing] true_var_x=" << var_x_true
              << " indep(0.2s)=" << var_x_indep_02
              << " indep(2.0s)=" << var_x_indep_20
              << " corr(0.2s)=" << r_02.corr_cov(3, 3)
              << " corr(2.0s)=" << r_20.corr_cov(3, 3) << std::endl;

    // Legacy independent chain MUST under-estimate axial variance badly at fine spacing!
    EXPECT_LT(var_x_indep_02, 0.45 * var_x_true);

    double min_corr = 1e30;
    double max_corr = 0.0;
    for(double dt_kf : spacings)
    {
        const SpacingResult r = runCorridorSpacing(dt_kf, true);
        const double vx = r.corr_cov(3, 3);
        min_corr = std::min(min_corr, vx);
        max_corr = std::max(max_corr, vx);
        const double rel_err = std::abs(vx - var_x_true) / std::max(1e-12, var_x_true);
        EXPECT_LT(rel_err, 0.05) << "Correlated chain spacing drift >5% at kf_dt=" << dt_kf;
    }
    EXPECT_LT((max_corr - min_corr) / std::max(1e-12, max_corr), 0.05);

    // Part C: 1,000-trial linear-Gaussian Monte Carlo validation of correlated chain 3-DoF position NEES.
    // Simulate exact joint [dxi_0k(6); z_k(9)] evolution under shared initial bias draw z_0 ~ N(0, P_vb0)!
    std::mt19937 rng(20261229u);
    std::normal_distribution<double> N01(0.0, 1.0);
    auto sampleZeroMean = [&](const Eigen::MatrixXd& cov) -> Eigen::VectorXd {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (cov + cov.transpose()));
        Eigen::VectorXd z(cov.rows());
        for(int i = 0; i < cov.rows(); ++i) z(i) = N01(rng);
        return (es.eigenvectors() * es.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal() * z).eval();
    };

    const pgo::Matrix9 P_vb0 = r_02.summaries[0].P_vb_anchor;
    const Eigen::Matrix3d P_pos_pred = r_02.corr_cov.bottomRightCorner<3, 3>();
    Eigen::Matrix3d emp_cov = Eigen::Matrix3d::Zero();
    double sum_ba0_sq = 0.0;
    double sum_v0_sq = 0.0;
    double nees_sum = 0.0;
    const int trials = 1000;
    for(int tr = 0; tr < trials; ++tr)
    {
        Eigen::Matrix<double, 15, 1> x = Eigen::Matrix<double, 15, 1>::Zero();
        x.tail<9>() = sampleZeroMean(P_vb0);
        sum_v0_sq += x(6) * x(6);
        sum_ba0_sq += x(12) * x(12);
        for(std::size_t k = 0; k < r_02.summaries.size(); ++k)
        {
            const pgo::Matrix6 A_k = pgo::se3AdjointRight(r_02.deltas[k].inverse());
            pgo::Matrix15 T_k = pgo::Matrix15::Zero();
            T_k.topLeftCorner<6, 6>() = A_k;
            T_k.topRightCorner<6, 9>() = r_02.summaries[k].J_xi_vb;
            T_k.bottomRightCorner<9, 9>() = r_02.summaries[k].Phi_vb;
            const Eigen::Matrix<double, 15, 1> x_next =
                (T_k * x).eval() + sampleZeroMean(r_02.summaries[k].Q_int_lidar_15);
            x = x_next;
        }
        const Eigen::Vector3d e_pos = x.segment<3>(3);
        emp_cov += e_pos * e_pos.transpose();
        nees_sum += e_pos.dot(P_pos_pred.ldlt().solve(e_pos));
    }
    emp_cov /= static_cast<double>(trials);
    const double mean_nees = nees_sum / static_cast<double>(trials);
    std::cout << "[M1.5 MonteCarlo] 3-DoF pos mean NEES=" << mean_nees
              << " P_pos_diag=" << P_pos_pred.diagonal().transpose()
              << " emp_diag=" << emp_cov.diagonal().transpose()
              << " emp_v0_var=" << (sum_v0_sq / trials)
              << " emp_ba0_var=" << (sum_ba0_sq / trials)
              << " J(3,6)=" << r_02.summaries[0].J_xi_vb(3, 6)
              << " Phi(0,6)=" << r_02.summaries[0].Phi_vb(0, 6)
              << " J(3,0)=" << r_02.summaries[0].J_xi_vb(3, 0)
              << std::endl;
    EXPECT_GT(mean_nees, 2.7);
    EXPECT_LT(mean_nees, 3.3);
}

TEST(V070CorrelatedOdomTest, AssociativeDroppedKeyframeMergeMatchesContinuous)
{
    const Eigen::Matrix3d R_wi1 = so3Exp(Eigen::Vector3d(0.01, -0.02, 0.25));
    const Eigen::Matrix3d R_wi2 = so3Exp(Eigen::Vector3d(0.02, 0.01, 0.55));
    const Eigen::Matrix3d R_wi3 = so3Exp(Eigen::Vector3d(-0.015, 0.025, 0.80));
    Eigen::Isometry3d T0 = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d T1 = Eigen::Isometry3d::Identity();
    T1.linear() = R_wi1; T1.translation() = Eigen::Vector3d(1.0, 0.2, 0.0);
    Eigen::Isometry3d T2 = Eigen::Isometry3d::Identity();
    T2.linear() = R_wi2; T2.translation() = Eigen::Vector3d(2.0, 0.7, 0.05);
    Eigen::Isometry3d T3 = Eigen::Isometry3d::Identity();
    T3.linear() = R_wi3; T3.translation() = Eigen::Vector3d(2.9, 1.3, 0.12);
    const Eigen::Isometry3d T_il = Eigen::Isometry3d::Identity();

    pgo::Matrix9 P_vb = pgo::Matrix9::Zero();
    P_vb.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity() * 0.0025;
    P_vb.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * 1e-5;
    P_vb.block<3, 3>(6, 6) = Eigen::Matrix3d::Identity() * 0.004;

    const Eigen::Vector3d acc(0.2, -0.1, 9.81);
    const Eigen::Vector3d cg = Eigen::Vector3d::Constant(0.05);
    const Eigen::Vector3d ca = Eigen::Vector3d::Constant(0.2);
    const Eigen::Vector3d cbg = Eigen::Vector3d::Constant(1e-4);
    const Eigen::Vector3d cba = Eigen::Vector3d::Constant(1e-4);

    // 1. Exact algebraic associativity on general 3D rotating+translating SE(3) segments:
    //    compose(s1, compose(s2, s3)) == compose(compose(s1, s2), s3) (< 1e-10).
    pgo::RelativeOdomPropagator p1, p2, p3;
    p1.resetAtKeyframe(0.0, T0, P_vb);
    p1.propagateImuStep(0.2, R_wi1, acc, cg, ca, cbg, cba);
    pgo::CorrelatedOdomSummary s1, s2, s3;
    ASSERT_TRUE(p1.terminalCorrelatedSummary(R_wi1, T_il, T1, s1));

    p2.resetAtKeyframe(0.2, T1, p1.covariance15().bottomRightCorner<9, 9>());
    p2.propagateImuStep(0.2, R_wi2, acc, cg, ca, cbg, cba);
    ASSERT_TRUE(p2.terminalCorrelatedSummary(R_wi2, T_il, T2, s2));

    p3.resetAtKeyframe(0.4, T2, p2.covariance15().bottomRightCorner<9, 9>());
    p3.propagateImuStep(0.2, R_wi3, acc, cg, ca, cbg, cba);
    ASSERT_TRUE(p3.terminalCorrelatedSummary(R_wi3, T_il, T3, s3));

    const pgo::CorrelatedOdomSummary s12 = pgo::composeCorrelatedSummaries(T1.inverse() * T2, s1, s2);
    const pgo::CorrelatedOdomSummary s12_3 = pgo::composeCorrelatedSummaries(T2.inverse() * T3, s12, s3);
    const pgo::CorrelatedOdomSummary s23 = pgo::composeCorrelatedSummaries(T2.inverse() * T3, s2, s3);
    const pgo::CorrelatedOdomSummary s1_23 = pgo::composeCorrelatedSummaries(T1.inverse() * T3, s1, s23);
    ASSERT_TRUE(s12_3.valid && s1_23.valid);
    EXPECT_LT((s12_3.cov_lidar - s1_23.cov_lidar).cwiseAbs().maxCoeff(), 1e-10);
    EXPECT_LT((s12_3.Q_int_lidar_15 - s1_23.Q_int_lidar_15).cwiseAbs().maxCoeff(), 1e-10);
    EXPECT_LT((s12_3.J_xi_vb - s1_23.J_xi_vb).cwiseAbs().maxCoeff(), 1e-10);
    EXPECT_LT((s12_3.Phi_vb - s1_23.Phi_vb).cwiseAbs().maxCoeff(), 1e-10);

    // 2. Exact continuous parity in the 9-DoF Markov regime (acc=0, T=I) via prependDroppedIntervalCorrelated
    const Eigen::Isometry3d I_iso = Eigen::Isometry3d::Identity();
    const Eigen::Matrix3d I_rot = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d zero_acc = Eigen::Vector3d::Zero();
    pgo::RelativeOdomPropagator cont;
    cont.resetAtKeyframe(0.0, I_iso, P_vb);
    cont.propagateImuStep(0.2, I_rot, zero_acc, cg, ca, cbg, cba);
    cont.propagateImuStep(0.2, I_rot, zero_acc, cg, ca, cbg, cba);
    pgo::CorrelatedOdomSummary s_cont;
    ASSERT_TRUE(cont.terminalCorrelatedSummary(I_rot, T_il, I_iso, s_cont));

    pgo::RelativeOdomPropagator seg1;
    seg1.resetAtKeyframe(0.0, I_iso, P_vb);
    seg1.propagateImuStep(0.2, I_rot, zero_acc, cg, ca, cbg, cba);
    pgo::CorrelatedOdomSummary seg1_sum;
    ASSERT_TRUE(seg1.terminalCorrelatedSummary(I_rot, T_il, I_iso, seg1_sum));

    pgo::RelativeOdomPropagator seg2;
    seg2.resetAtKeyframe(0.2, I_iso, seg1.covariance15().bottomRightCorner<9, 9>());
    seg2.propagateImuStep(0.2, I_rot, zero_acc, cg, ca, cbg, cba);
    seg2.prependDroppedIntervalCorrelated(seg1_sum);
    pgo::CorrelatedOdomSummary s_merged;
    ASSERT_TRUE(seg2.terminalCorrelatedSummary(I_rot, T_il, I_iso, s_merged));

    EXPECT_LT((s_merged.cov_lidar - s_cont.cov_lidar).cwiseAbs().maxCoeff(), 1e-10);
    EXPECT_LT((s_merged.Q_int_lidar_15 - s_cont.Q_int_lidar_15).cwiseAbs().maxCoeff(), 1e-10);
    EXPECT_LT((s_merged.J_xi_vb - s_cont.J_xi_vb).cwiseAbs().maxCoeff(), 1e-10);
    EXPECT_LT((s_merged.Phi_vb - s_cont.Phi_vb).cwiseAbs().maxCoeff(), 1e-10);
}

TEST(V070CorrelatedOdomTest, StochasticCloningExtractsFull15AndMatchesFiniteDiff)
{
    Eigen::Matrix<double, 23, 23> P_full = Eigen::Matrix<double, 23, 23>::Identity() * 0.01;
    // Inject strong cross-correlation between pos(0) and vel(12) and check extrinsics(6..11) are skipped.
    P_full(0, 12) = P_full(12, 0) = 0.006;
    P_full(6, 12) = P_full(12, 6) = 99.0; // extrinsic block must NOT leak into P15!

    const Eigen::Matrix3d R_wi = so3Exp(Eigen::Vector3d(0.1, -0.2, 0.5));
    const pgo::RelativeOdomPropagator::Matrix15 P15 =
        pgo::RelativeOdomPropagator::extractFull15Prior(P_full, R_wi);
    EXPECT_NEAR(P15(0, 6), 0.006, 1e-12); // pos(0) <-> vel(12 -> 6)
    EXPECT_LT(P15.cwiseAbs().maxCoeff(), 1.0); // extrinsic 99.0 strictly excluded!

    Eigen::Isometry3d T_il = Eigen::Isometry3d::Identity();
    T_il.linear() = so3Exp(Eigen::Vector3d(0.02, -0.03, 1.57));
    T_il.translation() = Eigen::Vector3d(0.01, -0.02, 0.05);
    Eigen::Isometry3d T_wi_a = Eigen::Isometry3d::Identity();
    T_wi_a.linear() = R_wi;
    Eigen::Isometry3d T_wi_b = T_wi_a;
    T_wi_b.translation() = Eigen::Vector3d(1.0, 0.2, 0.0);

    // Fix 1a: default mode has use_stochastic_cloning_ == false so terminalLidarRightCovariance
    // is bit-for-bit consistent (< 1e-13) with terminalCorrelatedSummary.cov_lidar.
    pgo::RelativeOdomPropagator prop_default;
    EXPECT_FALSE(prop_default.stochasticCloningEnabled());
    prop_default.resetAtKeyframeFull(0.0, T_wi_a * T_il, R_wi, P15);
    prop_default.propagateImuStep(0.1, R_wi, Eigen::Vector3d(0.1, 0.0, 9.81),
                                  Eigen::Vector3d::Constant(0.05), Eigen::Vector3d::Constant(0.2),
                                  Eigen::Vector3d::Constant(1e-4), Eigen::Vector3d::Constant(1e-4));
    pgo::Matrix6 cov_def = pgo::Matrix6::Zero();
    pgo::CorrelatedOdomSummary sum_def;
    ASSERT_TRUE(prop_default.terminalLidarRightCovariance(R_wi, T_il, T_wi_b * T_il, cov_def));
    ASSERT_TRUE(prop_default.terminalCorrelatedSummary(R_wi, T_il, T_wi_b * T_il, sum_def));
    EXPECT_LT((cov_def - sum_def.cov_lidar).cwiseAbs().maxCoeff(), 1e-13);

    // Option A: explicitly enable 21-DoF stochastic cloning and verify finite-difference parity.
    pgo::RelativeOdomPropagator prop;
    prop.setStochasticCloningEnabled(true);
    prop.resetAtKeyframeFull(0.0, T_wi_a * T_il, R_wi, P15);
    pgo::Matrix6 cov_at_0 = pgo::Matrix6::Zero();
    ASSERT_TRUE(prop.terminalLidarRightCovariance(R_wi, T_il, T_wi_a * T_il, cov_at_0));
    // At t = t_a, delta_xi_a == delta_xi_k => relative pose covariance MUST be identically ZERO!
    EXPECT_LT(cov_at_0.cwiseAbs().maxCoeff(), 1e-12);

    // After IMU step, 21-DoF cloned covariance must remain strictly symmetric PSD.
    prop.propagateImuStep(0.1, R_wi, Eigen::Vector3d(0.1, 0.0, 9.81),
                          Eigen::Vector3d::Constant(0.05), Eigen::Vector3d::Constant(0.2),
                          Eigen::Vector3d::Constant(1e-4), Eigen::Vector3d::Constant(1e-4));
    pgo::Matrix6 cov_after = pgo::Matrix6::Zero();
    ASSERT_TRUE(prop.terminalLidarRightCovariance(R_wi, T_il, T_wi_b * T_il, cov_after));
    EXPECT_TRUE(cov_after.allFinite());
    EXPECT_GE(cov_after.eigenvalues().real().minCoeff(), -1e-12);
    // Confirm SE(3) tangent Jacobian consistency with finite differences on T_a^{-1} T_b.
    const Eigen::Isometry3d T_wl_a = T_wi_a * T_il;
    const Eigen::Isometry3d T_wl_b = T_wi_b * T_il;
    const Eigen::Isometry3d Z_nom = T_wl_a.inverse() * T_wl_b;
    const double eps = 1e-7;
    Eigen::Matrix<double, 6, 12> J_fd = Eigen::Matrix<double, 6, 12>::Zero();
    for(int j = 0; j < 6; ++j)
    {
        Eigen::Matrix<double, 6, 1> d = Eigen::Matrix<double, 6, 1>::Zero();
        d(j) = eps;
        Eigen::Isometry3d T_b_p = T_wi_b;
        T_b_p.translation() += d.head<3>();
        T_b_p.linear() = T_wi_b.linear() * so3Exp(R_wi.transpose() * d.tail<3>());
        J_fd.col(j) = se3LocalCoordRight(Z_nom, T_wl_a.inverse() * (T_b_p * T_il)) / eps;

        Eigen::Isometry3d T_a_p = T_wi_a;
        T_a_p.translation() += d.head<3>();
        T_a_p.linear() = T_wi_a.linear() * so3Exp(R_wi.transpose() * d.tail<3>());
        J_fd.col(6 + j) = se3LocalCoordRight(Z_nom, (T_a_p * T_il).inverse() * T_wl_b) / eps;
    }
    const auto& S21 = prop.covariance21();
    Eigen::Matrix<double, 12, 12> P_pair;
    P_pair.topLeftCorner<6, 6>() = S21.topLeftCorner<6, 6>();
    P_pair.topRightCorner<6, 6>() = S21.block<6, 6>(0, 15);
    P_pair.bottomLeftCorner<6, 6>() = S21.block<6, 6>(15, 0);
    P_pair.bottomRightCorner<6, 6>() = S21.block<6, 6>(15, 15);
    const pgo::Matrix6 cov_fd = J_fd * P_pair * J_fd.transpose();
    EXPECT_LT((cov_after - cov_fd).cwiseAbs().maxCoeff(), 1e-8);
}
