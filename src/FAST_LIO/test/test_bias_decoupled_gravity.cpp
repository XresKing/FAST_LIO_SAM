#include "structural_priors.hpp"

#include <gtest/gtest.h>
#include <gtsam/base/numericalDerivative.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/AttitudeFactor.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <cmath>

namespace
{
constexpr double kDeg2Rad = M_PI / 180.0;
} // namespace

TEST(BiasDecoupledGravityTest, AnalyticalJacobiansMatchNumericalDerivatives)
{
    const gtsam::Pose3 pose(
        gtsam::Rot3::RzRyRx(0.23, -0.31, 1.12), gtsam::Point3(12.5, -4.2, 1.7));
    const gtsam::Pose3 pose0(
        gtsam::Rot3::RzRyRx(-0.08, 0.14, 0.45), gtsam::Point3(0.0, 0.0, 0.0));
    const gtsam::Vector2 b_tilt(0.021, -0.017);
    const Eigen::Vector3d g_nom_l(-0.015, 0.02, -1.0);
    const Eigen::Vector3d meas_l(0.01, 0.03, -0.999);
    const Eigen::Matrix<double, 3, 2> B_l = pgo::buildPerpBasis(g_nom_l);
    const Eigen::Matrix3d R_0 = pose0.rotation().matrix();
    const Eigen::Vector3d g_ref_w = (R_0 * g_nom_l.normalized()).normalized();
    const Eigen::Matrix<double, 3, 2> M_w = R_0 * B_l;
    const auto noise = gtsam::noiseModel::Isotropic::Sigma(2, 0.01);

    pgo::BiasDecoupledGravityFactor factor(
        gtsam::Symbol('x', 3), gtsam::Symbol('g', 0),
        g_ref_w, M_w, meas_l, B_l, noise);

    gtsam::Matrix H1_ana, H2_ana;
    (void)factor.evaluateError(pose, b_tilt, H1_ana, H2_ana);

    const auto eval_fn = [&](const gtsam::Pose3& p, const gtsam::Vector2& b) -> gtsam::Vector {
        return factor.evaluateError(p, b);
    };
    const gtsam::Matrix H1_num = gtsam::numericalDerivative21<gtsam::Vector, gtsam::Pose3, gtsam::Vector2>(
        eval_fn, pose, b_tilt, 1e-6);
    const gtsam::Matrix H2_num = gtsam::numericalDerivative22<gtsam::Vector, gtsam::Pose3, gtsam::Vector2>(
        eval_fn, pose, b_tilt, 1e-6);

    ASSERT_EQ(H1_ana.rows(), 2);
    ASSERT_EQ(H1_ana.cols(), 6);
    ASSERT_EQ(H2_ana.rows(), 2);
    ASSERT_EQ(H2_ana.cols(), 2);
    EXPECT_LT((H1_ana - H1_num).cwiseAbs().maxCoeff(), 1e-8);
    EXPECT_LT((H2_ana - H2_num).cwiseAbs().maxCoeff(), 1e-8);
}

TEST(BiasDecoupledGravityTest, StraightLineWithConstantTiltBiasHasZeroZBending)
{
    constexpr int N = 50;
    constexpr double step_m = 2.0; // 100 m straight corridor along +X
    const double tilt_bias_rad = 1.5 * kDeg2Rad;
    const gtsam::Rot3 R_tilt_bias = gtsam::Rot3::Ry(tilt_bias_rad);
    const Eigen::Vector3d g_true_w(0.0, 0.0, -1.0);
    // Biased body accelerometer measurement for level pose (R_wl = I):
    const Eigen::Vector3d g_meas_l = (R_tilt_bias.inverse().matrix() * g_true_w).normalized();
    const Eigen::Matrix3d R_0 = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d g_ref_biased_w = (R_0 * g_meas_l).normalized();
    const Eigen::Matrix<double, 3, 2> B_l = pgo::buildPerpBasis(g_meas_l);
    const Eigen::Matrix<double, 3, 2> M_w = R_0 * B_l;

    // 1. Baseline: naive Pose3AttitudeFactor with true g_true_w pulls Z dramatically (> 1.0 m).
    {
        gtsam::NonlinearFactorGraph g;
        gtsam::Values init;
        for(int k = 0; k < N; ++k)
        {
            const gtsam::Pose3 p(gtsam::Rot3(), gtsam::Point3(k * step_m, 0.0, 0.0));
            init.insert(gtsam::Symbol('x', k), p);
            if(k == 0)
            {
                g.add(gtsam::PriorFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', 0), p, gtsam::noiseModel::Isotropic::Sigma(6, 1e-6)));
            }
            else
            {
                g.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k),
                    gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(step_m, 0.0, 0.0)),
                    gtsam::noiseModel::Diagonal::Sigmas((gtsam::Vector6() << 0.002, 0.002, 0.002, 0.01, 0.01, 0.01).finished())));
                g.add(gtsam::Pose3AttitudeFactor(
                    gtsam::Symbol('x', k), gtsam::Unit3(g_true_w),
                    gtsam::noiseModel::Isotropic::Sigma(2, 0.5 * kDeg2Rad),
                    gtsam::Unit3(g_meas_l)));
            }
        }
        const gtsam::Values opt = gtsam::LevenbergMarquardtOptimizer(g, init).optimize();
        const double z_err_naive = std::abs(opt.at<gtsam::Pose3>(gtsam::Symbol('x', N - 1)).z());
        EXPECT_GT(z_err_naive, 1.0);
    }

    // 2. Coupled 2-DoF decoupled factor keeps straight-line Z deviation < 1 mm!
    {
        gtsam::NonlinearFactorGraph g;
        gtsam::Values init;
        const gtsam::Symbol g_sym('g', 0);
        init.insert<gtsam::Vector2>(g_sym, gtsam::Vector2::Zero());
        g.add(gtsam::PriorFactor<gtsam::Vector2>(
            g_sym, gtsam::Vector2(gtsam::Vector2::Zero()),
            gtsam::noiseModel::Isotropic::Sigma(2, 2.0 * kDeg2Rad)));
        for(int k = 0; k < N; ++k)
        {
            const gtsam::Pose3 p(gtsam::Rot3(), gtsam::Point3(k * step_m, 0.0, 0.0));
            init.insert(gtsam::Symbol('x', k), p);
            if(k == 0)
            {
                g.add(gtsam::PriorFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', 0), p, gtsam::noiseModel::Isotropic::Sigma(6, 1e-6)));
            }
            else
            {
                g.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k),
                    gtsam::Pose3(gtsam::Rot3(), gtsam::Point3(step_m, 0.0, 0.0)),
                    gtsam::noiseModel::Diagonal::Sigmas((gtsam::Vector6() << 0.002, 0.002, 0.002, 0.01, 0.01, 0.01).finished())));
                g.add(pgo::BiasDecoupledGravityFactor(
                    gtsam::Symbol('x', k), g_sym,
                    g_ref_biased_w, M_w, g_meas_l, B_l,
                    gtsam::noiseModel::Isotropic::Sigma(2, 0.5 * kDeg2Rad)));
            }
        }
        const gtsam::Values opt = gtsam::LevenbergMarquardtOptimizer(g, init).optimize();
        double max_z_err = 0.0;
        for(int k = 0; k < N; ++k)
        {
            max_z_err = std::max(max_z_err, std::abs(opt.at<gtsam::Pose3>(gtsam::Symbol('x', k)).z()));
        }
        EXPECT_LT(max_z_err, 1e-3);
    }
}

TEST(BiasDecoupledGravityTest, UTurnRecoversTiltBiasAndStraightensPitchBend)
{
    // 100 m outbound (+X) + 100 m return (-X), mimicking hallway.bag:
    // constant 1.5 deg body pitch tilt bias AND smooth pitch drift creating ~3.0 m Z sag!
    constexpr int N_leg = 50;
    constexpr double step_m = 2.0;
    constexpr int N_tot = 2 * N_leg;
    const double bias_rad = 1.5 * kDeg2Rad;
    const gtsam::Rot3 R_bias = gtsam::Rot3::Ry(bias_rad);
    const Eigen::Vector3d g_true_w(0.0, 0.0, -1.0);

    std::vector<gtsam::Pose3> gt_poses;
    std::vector<gtsam::Pose3> drifted_poses;
    const double d_pitch = (0.06 / N_leg); // ~3.4 deg cumulative pitch drift -> ~3.0 m Z sag
    for(int k = 0; k < N_tot; ++k)
    {
        const bool outbound = (k < N_leg);
        const double yaw = outbound ? 0.0 : M_PI;
        const double x_gt = outbound ? (k * step_m) : ((N_leg - 1) * step_m - (k - N_leg) * step_m);
        const double y_gt = outbound ? 0.0 : -10.0;
        gt_poses.emplace_back(gtsam::Rot3::Rz(yaw), gtsam::Point3(x_gt, y_gt, 0.0));

        if(k == 0)
        {
            drifted_poses.emplace_back(gtsam::Rot3(), gtsam::Point3(0.0, 0.0, 0.0));
        }
        else if(k == N_leg)
        {
            const gtsam::Pose3 rel_turn(gtsam::Rot3::Rz(M_PI), gtsam::Point3(0.0, -10.0, 0.0));
            drifted_poses.push_back(drifted_poses.back().compose(rel_turn));
        }
        else
        {
            const gtsam::Pose3 rel_step(gtsam::Rot3::Ry(d_pitch), gtsam::Point3(step_m, 0.0, 0.0));
            drifted_poses.push_back(drifted_poses.back().compose(rel_step));
        }
    }

    double raw_max_z = 0.0;
    for(const auto& p : drifted_poses)
    {
        raw_max_z = std::max(raw_max_z, std::abs(p.z()));
    }
    ASSERT_GT(raw_max_z, 2.5);

    const auto meas_at = [&](int k) -> Eigen::Vector3d {
        return (R_bias.inverse().matrix() * gt_poses[k].rotation().matrix().transpose() * g_true_w).normalized();
    };
    const Eigen::Vector3d g_nom_l = meas_at(0);
    const Eigen::Matrix3d R_0 = gt_poses[0].rotation().matrix();
    const Eigen::Vector3d g_ref_biased_w = (R_0 * g_nom_l).normalized();
    const Eigen::Matrix<double, 3, 2> B_l = pgo::buildPerpBasis(g_nom_l);
    const Eigen::Matrix<double, 3, 2> M_w = R_0 * B_l;
    // True b_tilt satisfies g_nom_l = g_true_l + B_l * b_tilt => b_tilt = B_l^T (g_nom_l - g_true_l)
    const Eigen::Vector2d b_true = B_l.transpose() * (g_nom_l - R_0.transpose() * g_true_w);

    gtsam::NonlinearFactorGraph g;
    gtsam::Values init;
    const gtsam::Symbol g_sym('g', 0);
    init.insert<gtsam::Vector2>(g_sym, gtsam::Vector2::Zero());
    g.add(gtsam::PriorFactor<gtsam::Vector2>(
        g_sym, gtsam::Vector2(gtsam::Vector2::Zero()),
        gtsam::noiseModel::Isotropic::Sigma(2, 3.0 * kDeg2Rad)));

    for(int k = 0; k < N_tot; ++k)
    {
        init.insert(gtsam::Symbol('x', k), drifted_poses[k]);
        if(k == 0)
        {
            g.add(gtsam::PriorFactor<gtsam::Pose3>(
                gtsam::Symbol('x', 0), drifted_poses[0],
                gtsam::noiseModel::Isotropic::Sigma(6, 1e-6)));
        }
        else
        {
            g.add(gtsam::BetweenFactor<gtsam::Pose3>(
                gtsam::Symbol('x', k - 1), gtsam::Symbol('x', k),
                drifted_poses[k - 1].between(drifted_poses[k]),
                gtsam::noiseModel::Diagonal::Sigmas((gtsam::Vector6() << 0.005, 0.005, 0.005, 0.01, 0.01, 0.01).finished())));
        }
        if(k % 2 == 1)
        {
            g.add(pgo::BiasDecoupledGravityFactor(
                gtsam::Symbol('x', k), g_sym,
                g_ref_biased_w, M_w, meas_at(k), B_l,
                gtsam::noiseModel::Isotropic::Sigma(2, 0.4 * kDeg2Rad)));
        }
    }

    const gtsam::Values opt = gtsam::LevenbergMarquardtOptimizer(g, init).optimize();
    const gtsam::Vector2 b_est = opt.at<gtsam::Vector2>(g_sym);
    const Eigen::Vector3d g_w_est = (g_ref_biased_w - M_w * b_est).normalized();
    const double world_g_err_deg = std::acos(std::clamp(g_w_est.dot(g_true_w), -1.0, 1.0)) / kDeg2Rad;
    const double b_tilt_err_deg = (b_est - b_true).norm() / kDeg2Rad;
    double opt_max_z = 0.0;
    for(int k = 0; k < N_tot; ++k)
    {
        opt_max_z = std::max(opt_max_z, std::abs(opt.at<gtsam::Pose3>(gtsam::Symbol('x', k)).z()));
    }
    EXPECT_LT(world_g_err_deg, 0.25);
    EXPECT_LT(b_tilt_err_deg, 0.25);
    EXPECT_LT(opt_max_z, 0.30 * raw_max_z);
}
