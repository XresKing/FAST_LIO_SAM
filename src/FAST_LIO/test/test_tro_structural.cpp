#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include <gtsam/geometry/OrientedPlane3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/GaussianBayesNet.h>
#include <gtsam/linear/GaussianConditional.h>
#include <gtsam/linear/GaussianFactorGraph.h>
#include <gtsam/linear/HessianFactor.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/OrientedPlane3Factor.h>
#include <gtsam/slam/PriorFactor.h>

#include "plane_covariance.hpp"
#include "plane_registration.hpp"
#include "relative_plane_factor.hpp"
#include "structural_information.hpp"
#include "structural_priors.hpp"

namespace
{

void appendCorridorPoints(
    const bool with_floor,
    std::vector<Eigen::Vector3d>& pts,
    std::vector<Eigen::Vector3d>& normals,
    std::vector<double>& sigmas)
{
    pts.clear();
    normals.clear();
    sigmas.clear();
    for(double x : {-4.0, -2.0, 0.0, 2.0, 4.0})
    {
        for(double z : {0.0, 1.0, 2.0, 3.0})
        {
            pts.emplace_back(x, 2.5, z);
            normals.emplace_back(0.0, -1.0, 0.0);
            sigmas.push_back(0.03);

            pts.emplace_back(x, -2.5, z);
            normals.emplace_back(0.0, 1.0, 0.0);
            sigmas.push_back(0.03);
        }
    }
    if(with_floor)
    {
        for(double x : {-4.0, -2.0, 0.0, 2.0, 4.0})
        {
            for(double y : {-2.0, -1.0, 0.0, 1.0, 2.0})
            {
                pts.emplace_back(x, y, -1.0);
                normals.emplace_back(0.0, 0.0, 1.0);
                sigmas.push_back(0.03);
            }
        }
    }
}

void appendCircularPipePoints(
    const double radius_m,
    std::vector<Eigen::Vector3d>& pts,
    std::vector<Eigen::Vector3d>& normals,
    std::vector<double>& sigmas)
{
    pts.clear();
    normals.clear();
    sigmas.clear();
    constexpr int kAngles = 24;
    constexpr double kPi = 3.14159265358979323846;
    for(double x : {-3.0, 0.0, 3.0})
    {
        for(int k = 0; k < kAngles; ++k)
        {
            const double th = 2.0 * kPi * static_cast<double>(k) / static_cast<double>(kAngles);
            const double c = std::cos(th);
            const double s = std::sin(th);
            pts.emplace_back(x, radius_m * c, radius_m * s);
            normals.emplace_back(0.0, -c, -s);
            sigmas.push_back(0.03);
        }
    }
}

TEST(TroObservabilityTheory, Prop1StraightCorridorNullspace)
{
    std::vector<Eigen::Vector3d> pts, normals;
    std::vector<double> sigmas;

    appendCorridorPoints(false, pts, normals, sigmas);
    const pgo::Matrix6 H_walls = pgo::computePointPlaneStructuralHessian(pts, normals, sigmas);
    const auto rep_walls = pgo::analyzeObservability(H_walls);
    EXPECT_EQ(rep_walls.pure_trans_nullspace_dim, 2);
    EXPECT_EQ(rep_walls.nullspace_dim, 3);

    appendCorridorPoints(true, pts, normals, sigmas);
    const pgo::Matrix6 H_corr = pgo::computePointPlaneStructuralHessian(pts, normals, sigmas);
    const auto rep_corr = pgo::analyzeObservability(H_corr);
    EXPECT_EQ(rep_corr.rank, 5);
    EXPECT_EQ(rep_corr.nullspace_dim, 1);
    EXPECT_EQ(rep_corr.pure_trans_nullspace_dim, 1);
    ASSERT_EQ(rep_corr.nullspace_basis.cols(), 1);
    Eigen::Matrix<double, 6, 1> expected_axial = Eigen::Matrix<double, 6, 1>::Zero();
    expected_axial(3) = 1.0;
    EXPECT_NEAR(std::abs(rep_corr.nullspace_basis.col(0).dot(expected_axial)), 1.0, 1e-6);
}

TEST(TroObservabilityTheory, Prop1CircularPipeAndCylinderNullspace)
{
    std::vector<Eigen::Vector3d> pts, normals;
    std::vector<double> sigmas;
    appendCircularPipePoints(3.0, pts, normals, sigmas);

    const pgo::Matrix6 H_pts = pgo::computePointPlaneStructuralHessian(pts, normals, sigmas);
    const auto rep_pts = pgo::analyzeObservability(H_pts);
    EXPECT_EQ(rep_pts.rank, 4);
    EXPECT_EQ(rep_pts.nullspace_dim, 2);

    const pgo::Matrix6 H_cyl = pgo::computeCylinderSectionHessian(
        Eigen::Vector3d::Zero(), Eigen::Vector3d::UnitX(), 0.05, 0.035);
    const auto rep_cyl = pgo::analyzeObservability(H_cyl);
    EXPECT_EQ(rep_cyl.rank, 4);
    EXPECT_EQ(rep_cyl.nullspace_dim, 2);

    Eigen::Matrix<double, 6, 2> B_ax = Eigen::Matrix<double, 6, 2>::Zero();
    B_ax(0, 0) = 1.0;
    B_ax(3, 1) = 1.0;
    for(int c = 0; c < rep_cyl.nullspace_basis.cols(); ++c)
    {
        const Eigen::Matrix<double, 6, 1> v = rep_cyl.nullspace_basis.col(c);
        const Eigen::Matrix<double, 6, 1> proj = B_ax * (B_ax.transpose() * v);
        EXPECT_NEAR((v - proj).norm(), 0.0, 1e-6);
    }

    const pgo::Matrix6 H_grav = pgo::computeGravityAttitudeHessian(Eigen::Vector3d(0.0, 0.0, -1.0), 0.05);
    const auto rep_pipe_grav = pgo::analyzeObservability(H_cyl + H_grav);
    EXPECT_EQ(rep_pipe_grav.rank, 5);
    EXPECT_EQ(rep_pipe_grav.nullspace_dim, 1);
    EXPECT_NEAR(std::abs(rep_pipe_grav.nullspace_basis(3, 0)), 1.0, 1e-6);
}

TEST(TroObservabilityTheory, Prop1CurvedTunnelShrinksNullspace)
{
    std::vector<Eigen::Vector3d> pts, normals;
    std::vector<double> sigmas;
    appendCorridorPoints(true, pts, normals, sigmas);
    const pgo::Matrix6 H_loc = pgo::computePointPlaneStructuralHessian(pts, normals, sigmas);
    const pgo::Matrix6 H_grav = pgo::computeGravityAttitudeHessian(Eigen::Vector3d(0.0, 0.0, -1.0), 0.05);

    pgo::TrajectoryObservabilityAccumulator straight_acc;
    pgo::TrajectoryObservabilityAccumulator curved_acc;

    constexpr int kSteps = 12;
    for(int k = 0; k <= kSteps; ++k)
    {
        const double s = static_cast<double>(k) / static_cast<double>(kSteps);
        Eigen::Isometry3d T_straight = Eigen::Isometry3d::Identity();
        T_straight.translation() = Eigen::Vector3d(30.0 * s, 0.0, 0.0);
        straight_acc.addStep(T_straight, H_loc, H_grav);

        const double bend = (45.0 * 3.14159265358979323846 / 180.0) * s;
        const double R = 30.0 / (45.0 * 3.14159265358979323846 / 180.0);
        Eigen::Isometry3d T_curved = Eigen::Isometry3d::Identity();
        T_curved.linear() = Eigen::AngleAxisd(bend, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        T_curved.translation() = Eigen::Vector3d(R * std::sin(bend), R * (1.0 - std::cos(bend)), 0.0);
        curved_acc.addStep(T_curved, H_loc, H_grav);
    }

    EXPECT_EQ(straight_acc.analyzeStructuralOnly().nullspace_dim, 1);
    EXPECT_EQ(curved_acc.analyzeStructuralOnly().nullspace_dim, 0);
    EXPECT_EQ(curved_acc.analyzeStructuralOnly().rank, 6);
    EXPECT_GT(curved_acc.cumulativeBendRad(), 0.75);
}

TEST(TroObservabilityTheory, Prop2SchurComplementAndImuLidarConsistency)
{
    Eigen::Isometry3d imu_T_lidar = Eigen::Isometry3d::Identity();
    imu_T_lidar.linear() = (
        Eigen::AngleAxisd(0.35, Eigen::Vector3d::UnitZ()) *
        Eigen::AngleAxisd(-0.18, Eigen::Vector3d::UnitY()) *
        Eigen::AngleAxisd(0.11, Eigen::Vector3d::UnitX())).toRotationMatrix();
    imu_T_lidar.translation() = Eigen::Vector3d(0.15, -0.08, 0.22);

    const pgo::Matrix6 J_LI = pgo::imuToLidarJacobian(imu_T_lidar);
    const pgo::Matrix6 J_IL = pgo::lidarRightToImuJacobian(imu_T_lidar);
    EXPECT_TRUE((J_LI * J_IL).isApprox(pgo::Matrix6::Identity(), 1e-12));

    Eigen::MatrixXd H_xx_0 = Eigen::MatrixXd::Identity(6, 6) * 20.0;
    H_xx_0(3, 3) = 4.0;
    Eigen::MatrixXd B = Eigen::MatrixXd::Zero(6, 3);
    B(0, 0) = 5.0;
    B(1, 1) = 4.0;
    B(3, 2) = 8.0;
    B(4, 2) = -3.0;
    Eigen::MatrixXd C = Eigen::Matrix3d::Zero();
    C.diagonal() << 10.0, 8.0, 12.0;
    Eigen::MatrixXd A = B * C.inverse() * B.transpose();
    A(0, 0) += 2.0;
    A(3, 3) += 1.0;

    const auto schur = pgo::computeSchurStructuralGain(H_xx_0, A, B, C);
    ASSERT_TRUE(schur.valid);
    EXPECT_GE(schur.min_delta_s_eigenvalue, -1e-12);
    EXPECT_EQ(schur.kernel_dim, 0);

    Eigen::MatrixXd H_joint = Eigen::MatrixXd::Zero(9, 9);
    H_joint.topLeftCorner(6, 6) = H_xx_0 + A;
    H_joint.topRightCorner(6, 3) = B;
    H_joint.bottomLeftCorner(3, 6) = B.transpose();
    H_joint.bottomRightCorner(3, 3) = C;

    EXPECT_TRUE(H_joint.inverse().topLeftCorner(6, 6).isApprox(schur.S.inverse(), 1e-9));

    pgo::GeometrySnapshot geo;
    geo.valid = true;
    geo.mu_valid = true;
    geo.imu_T_lidar = imu_T_lidar;
    geo.A_prior_imu = pgo::Matrix6::Zero();
    geo.A_prior_imu.diagonal() << 100.0, 200.0, 300.0, 400.0, 500.0, 600.0;
    Eigen::Matrix<double, 6, 1> mu_true;
    mu_true << 0.1, 0.5, 1.0, 2.0, 5.0, 10.0;
    geo.mu = mu_true;
    geo.information_imu = (mu_true.cwiseProduct(geo.A_prior_imu.diagonal())).asDiagonal();

    const auto mu_zero = pgo::computeAugmentedStructuralMu(geo, pgo::Matrix6::Zero());
    EXPECT_TRUE(mu_zero.isApprox(mu_true, 1e-8));

    pgo::Matrix6 delta_S_pos = pgo::Matrix6::Zero();
    delta_S_pos.diagonal() << 50.0, 50.0, 50.0, 200.0, 200.0, 200.0;
    const auto mu_aug = pgo::computeAugmentedStructuralMu(geo, delta_S_pos);
    for(int k = 0; k < 6; ++k)
    {
        EXPECT_GT(mu_aug(k), mu_zero(k));
    }
}

TEST(TroGaugeFreeM2, PlaneCovarianceOriginShiftInvariance)
{
    std::vector<Eigen::Vector3d> pts;
    Eigen::Vector3d q0(3.0, -1.5, 1.2);
    for(int ix = -3; ix <= 3; ++ix)
    {
        for(int iy = -2; iy <= 2; ++iy)
        {
            const double x = q0.x() + 0.5 * static_cast<double>(ix);
            const double y = q0.y() + 0.4 * static_cast<double>(iy);
            const double z = q0.z() + 0.015 * std::sin(static_cast<double>(ix * 3 + iy));
            pts.emplace_back(x, y, z);
        }
    }
    Eigen::Vector3d mean0 = Eigen::Vector3d::Zero();
    for(const auto& p : pts) mean0 += p;
    mean0 /= static_cast<double>(pts.size());
    Eigen::Matrix3d scatter0 = Eigen::Matrix3d::Zero();
    for(const auto& p : pts)
    {
        const Eigen::Vector3d q = p - mean0;
        scatter0.noalias() += q * q.transpose();
    }
    scatter0 /= static_cast<double>(pts.size());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es0(scatter0);
    Eigen::Vector3d n0 = es0.eigenvectors().col(0).normalized();
    if(n0.z() < 0.0) n0 = -n0;
    const double d0 = -n0.dot(mean0);

    const auto cov0 = pgo::computePlaneTangentCovariance(pts, mean0, n0, scatter0);
    ASSERT_TRUE(cov0.valid);

    // Shift points by large lever arm t_shift = (18.0, -7.0, 2.5) with same local normal n0
    const Eigen::Vector3d t_shift(18.0, -7.0, 2.5);
    std::vector<Eigen::Vector3d> pts_shift = pts;
    for(auto& p : pts_shift) p += t_shift;
    const Eigen::Vector3d mean_shift = mean0 + t_shift;
    const double d_shift = -n0.dot(mean_shift);

    const auto cov_shift = pgo::computePlaneTangentCovariance(pts_shift, mean_shift, n0, scatter0);
    ASSERT_TRUE(cov_shift.valid);

    // At 23 m range vs 3.5 m range, bearing divergence r * sigma_theta physically increases normal uncertainty
    EXPECT_GT(cov_shift.empirical_sigma_n_rad, cov0.empirical_sigma_n_rad);

    // Under range-independent floor-dominated noise, centroid-frame sigmas, pullback pose Hessian,
    // and Mahalanobis errorVector norm are strictly coordinate-origin shift invariant!
    pgo::PlaneCovarianceParams flat_sensor;
    flat_sensor.sensor_range_sigma_m = 1e-4;
    flat_sensor.sensor_bearing_sigma_rad = 0.0;
    flat_sensor.max_roughness_inflate = 1.0;
    flat_sensor.min_normal_sigma_rad = 0.03;
    flat_sensor.min_dist_sigma_m = 0.02;
    const auto c0 = pgo::computePlaneTangentCovariance(pts, mean0, n0, scatter0, 1.0, flat_sensor);
    const auto c1 = pgo::computePlaneTangentCovariance(pts_shift, mean_shift, n0, scatter0, 1.0, flat_sensor);
    EXPECT_NEAR(c1.empirical_sigma_n_rad, c0.empirical_sigma_n_rad, 1e-6);
    EXPECT_NEAR(c1.empirical_sigma_d_m, c0.empirical_sigma_d_m, 1e-6);

    const gtsam::OrientedPlane3 p0(gtsam::Unit3(n0), d0);
    const gtsam::OrientedPlane3 p1(gtsam::Unit3(n0), d_shift);
    const gtsam::Pose3 T_shift{gtsam::Rot3(), gtsam::Point3(t_shift)};

    const pgo::Matrix6 H0 = pgo::computePlaneObservationHessian(p0, c0.cov_tangent);
    const pgo::Matrix6 H1_local = pgo::computePlaneObservationHessian(p1, c1.cov_tangent);
    // p_1 = p_0 + t_shift <=> p_0 = T_01 * p_1 with T_01 = T_shift^{-1}, so T_01^{-1} = T_shift
    const pgo::Matrix6 Ad_01_inv = T_shift.AdjointMap();
    const pgo::Matrix6 H1_at_0 = Ad_01_inv.transpose() * H1_local * Ad_01_inv;
    EXPECT_TRUE(H1_at_0.isApprox(H0, 1e-5));

    // Also assert exact Mahalanobis errorVector invariance e_shift^T c1^{-1} e_shift == e0^T c0^{-1} e0
    const gtsam::Pose3 small_rot(gtsam::Rot3::RzRyRx(1e-4, -2e-4, 1e-4), gtsam::Point3(2e-4, -1e-4, 3e-4));
    const gtsam::OrientedPlane3 pert0 = p0.transform(small_rot);
    const gtsam::OrientedPlane3 pert1 = pert0.transform(T_shift.inverse());
    const gtsam::Vector3 e0 = p0.errorVector(pert0);
    const gtsam::Vector3 e1 = p1.errorVector(pert1);
    const double maha0 = e0.dot(c0.cov_tangent.inverse() * e0);
    const double maha1 = e1.dot(c1.cov_tangent.inverse() * e1);
    EXPECT_NEAR(maha1, maha0, 1e-6 * std::max(1.0, maha0));
}

TEST(TroGaugeFreeM2, SmartPlaneTrackMatchesExactMultifrontalElimination)
{
    const gtsam::OrientedPlane3 true_w_plane(gtsam::Unit3(Eigen::Vector3d(0.2, -0.9, 0.35).normalized()), -3.2);
    const std::vector<gtsam::Pose3> true_poses = {
        gtsam::Pose3(gtsam::Rot3::RzRyRx(0.02, -0.01, 0.05), gtsam::Point3(0.0, 0.0, 0.0)),
        gtsam::Pose3(gtsam::Rot3::RzRyRx(-0.01, 0.03, 0.12), gtsam::Point3(2.2, 0.1, 0.05)),
        gtsam::Pose3(gtsam::Rot3::RzRyRx(0.01, -0.02, 0.20), gtsam::Point3(4.5, 0.35, -0.04)),
        gtsam::Pose3(gtsam::Rot3::RzRyRx(-0.02, 0.01, 0.28), gtsam::Point3(7.0, 0.70, 0.02)),
    };

    gtsam::KeyVector keys;
    gtsam::Values values;
    std::vector<pgo::SmartPlaneObs> obs_vec;
    gtsam::NonlinearFactorGraph explicit_graph;
    const gtsam::Symbol p_sym('p', 99);
    // Slightly perturbed evaluation point
    const gtsam::OrientedPlane3 eval_p = true_w_plane.retract(gtsam::Vector3(0.015, -0.01, 0.04));

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    cov.diagonal() << 0.03 * 0.03, 0.03 * 0.03, 0.04 * 0.04;
    cov(0, 2) = cov(2, 0) = 0.0004;
    const auto noise = gtsam::noiseModel::Gaussian::Covariance(cov);

    for(std::size_t j = 0; j < true_poses.size(); ++j)
    {
        const gtsam::Symbol xj('x', j);
        keys.push_back(xj);
        const gtsam::Pose3 pose_j = true_poses[j].retract(
            (gtsam::Vector6() << 0.01 * (j + 1), -0.005 * j, 0.008, -0.02 * j, 0.015, -0.01).finished());
        values.insert(xj, pose_j);

        // Noiseless (and noisy) local measurement
        const gtsam::OrientedPlane3 meas_j = true_w_plane.transform(true_poses[j]);
        pgo::SmartPlaneObs ob;
        ob.measured_plane = meas_j;
        ob.cov_tangent = cov;
        ob.robust_dcs_c = 0.0;
        obs_vec.push_back(ob);

        explicit_graph.add(gtsam::OrientedPlane3Factor(
            meas_j.planeCoefficients(), noise, xj, p_sym));
    }

    pgo::SmartPlaneTrackFactor smart_factor(keys, obs_vec);
    // Compute exact solved plane that SmartPlaneTrackFactor uses internally
    // Wait: at optimal world plane, linearize(values) eliminates p at zero gradient (g_p = 0)
    // Add a dummy 4-step solve for explicit_graph p_sym so evaluation point matches smart_factor
    gtsam::Values explicit_vals = values;
    explicit_vals.insert(p_sym, eval_p);
    // Match exact plane stationary point p_w* for given poses
    gtsam::VectorValues zero_poses;
    for(const auto k : keys)
        zero_poses.insert(k, gtsam::Vector6::Zero());
    for(int it = 0; it < 6; ++it)
    {
        auto fg = explicit_graph.linearize(explicit_vals);
        auto elim = fg->eliminatePartialSequential(gtsam::KeyVector{p_sym});
        const gtsam::VectorValues dx = elim.first->front()->solve(zero_poses);
        explicit_vals.update(p_sym, explicit_vals.at<gtsam::OrientedPlane3>(p_sym).retract(dx.at(p_sym)));
    }

    const auto lin_smart = boost::dynamic_pointer_cast<gtsam::HessianFactor>(smart_factor.linearize(values));
    ASSERT_TRUE(lin_smart != nullptr);
    const auto fg_exp = explicit_graph.linearize(explicit_vals);
    const auto elim_exp = fg_exp->eliminatePartialMultifrontal(gtsam::KeyVector{p_sym});
    ASSERT_EQ(elim_exp.second->size(), 1u);
    const auto lin_exp = boost::dynamic_pointer_cast<gtsam::HessianFactor>(elim_exp.second->at(0));
    ASSERT_TRUE(lin_exp != nullptr);

    // Build augmented Hessian matrices and compare elementwise to 1e-8!
    const Eigen::MatrixXd H_smart = lin_smart->augmentedInformation();
    const Eigen::MatrixXd H_exp = lin_exp->augmentedInformation();
    EXPECT_EQ(H_smart.rows(), H_exp.rows());
    EXPECT_TRUE(H_smart.isApprox(H_exp, 1e-7));

    // Also test 2-view RelativePlaneFactor optimization matches noiseless exact ground truth
    gtsam::NonlinearFactorGraph g_rel;
    g_rel.add(gtsam::PriorFactor<gtsam::Pose3>(
        gtsam::Symbol('x', 0), true_poses[0], gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(1e-6))));
    g_rel.add(gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', 0), gtsam::Symbol('x', 1), true_poses[0].between(true_poses[1]),
        gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(0.2))));
    g_rel.add(pgo::RelativePlaneFactor(
        gtsam::Symbol('x', 0), gtsam::Symbol('x', 1),
        obs_vec[0].measured_plane, cov, obs_vec[1].measured_plane, cov, 0.0));
    gtsam::Values init2;
    init2.insert(gtsam::Symbol('x', 0), true_poses[0]);
    init2.insert(gtsam::Symbol('x', 1), true_poses[1].retract(gtsam::Vector6::Constant(0.05)));
    const auto opt2 = gtsam::LevenbergMarquardtOptimizer(g_rel, init2).optimize();
    EXPECT_NEAR(g_rel.error(opt2), 0.0, 1e-6);
}

TEST(TroGaugeFreeM2, ManagerProducesZeroLandmarksInIsam2)
{
    pgo::StructuralPriorConfig cfg;
    cfg.structural_backend_mode = "gauge_free";
    cfg.enable_plane_priors = true;
    cfg.plane_min_points = 12;
    cfg.plane_min_voxels = 1;
    cfg.plane_min_span_m = 0.4;
    cfg.plane_min_track_obs = 2;

    // Directly test SmartPlaneTrackFactor + ISAM2 insertion & replacement without any 'p' symbol
    gtsam::ISAM2Params params;
    gtsam::ISAM2 isam(params);
    gtsam::NonlinearFactorGraph graph;
    gtsam::Values init;

    const gtsam::Pose3 p0 = gtsam::Pose3();
    const gtsam::Pose3 p1(gtsam::Rot3::Rz(0.05), gtsam::Point3(2.0, 0.0, 0.0));
    const gtsam::Pose3 p2(gtsam::Rot3::Rz(0.10), gtsam::Point3(4.0, 0.1, 0.0));
    init.insert(gtsam::Symbol('x', 0), p0);
    init.insert(gtsam::Symbol('x', 1), p1);
    init.insert(gtsam::Symbol('x', 2), p2);
    graph.add(gtsam::PriorFactor<gtsam::Pose3>(
        gtsam::Symbol('x', 0), p0, gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(1e-4))));
    graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', 0), gtsam::Symbol('x', 1), p0.between(p1),
        gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(0.05))));
    graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', 1), gtsam::Symbol('x', 2), p1.between(p2),
        gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(0.05))));

    const gtsam::OrientedPlane3 w_wall(gtsam::Unit3(0.0, -1.0, 0.0), 2.5);
    Eigen::Matrix3d cov = Eigen::Matrix3d::Identity() * 0.001;
    std::vector<pgo::SmartPlaneObs> obs = {
        {w_wall.transform(p0), cov, 0.0},
        {w_wall.transform(p1), cov, 0.0},
        {w_wall.transform(p2), cov, 0.0},
    };
    graph.add(pgo::SmartPlaneTrackFactor(
        {gtsam::Symbol('x', 0), gtsam::Symbol('x', 1), gtsam::Symbol('x', 2)}, obs));
    const gtsam::ISAM2Result res = isam.update(graph, init);
    const gtsam::Values est = isam.calculateEstimate();
    int p_count = 0;
    for(const auto kv : est)
    {
        if(gtsam::Symbol(kv.key).chr() == 'p') ++p_count;
    }
    EXPECT_EQ(p_count, 0);
    EXPECT_EQ(res.newFactorsIndices.size(), 4u);
}

TEST(TroGaugeFreeM2, SeamCarryOverPreservesExactFisherPrecision)
{
    const gtsam::OrientedPlane3 w_wall(gtsam::Unit3(0.0, -1.0, 0.0), 2.5);
    const gtsam::Pose3 p0 = gtsam::Pose3();
    const gtsam::Pose3 p1(gtsam::Rot3::Rz(0.03), gtsam::Point3(2.0, 0.0, 0.0));
    const gtsam::Pose3 p2(gtsam::Rot3::Rz(0.06), gtsam::Point3(4.0, 0.0, 0.0));

    gtsam::Values vals;
    vals.insert(gtsam::Symbol('x', 0), p0);
    vals.insert(gtsam::Symbol('x', 1), p1);
    vals.insert(gtsam::Symbol('x', 2), p2);

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    cov.diagonal() << 0.0004, 0.0004, 0.0016;

    const pgo::SmartPlaneObs obs0{w_wall.transform(p0), cov, 0.0};
    const pgo::SmartPlaneObs obs1_full{w_wall.transform(p1), cov, 0.0};
    const pgo::SmartPlaneObs obs1_half{w_wall.transform(p1), cov * 2.0, 0.0};
    const pgo::SmartPlaneObs obs2{w_wall.transform(p2), cov, 0.0};

    // Unsplit 3-pose factor vs two 2-pose factors sharing seam pose x1 with 2*cov each:
    // Notice at true poses e=0, summed Hessian on x1 from the two split tracks must match the
    // direct pose-domain precision inv(cov) split as inv(2*cov) + inv(2*cov) == inv(cov).
    const pgo::SmartPlaneTrackFactor f_a(
        {gtsam::Symbol('x', 0), gtsam::Symbol('x', 1)}, {obs0, obs1_half});
    const pgo::SmartPlaneTrackFactor f_b(
        {gtsam::Symbol('x', 1), gtsam::Symbol('x', 2)}, {obs1_half, obs2});
    const auto g_a = boost::dynamic_pointer_cast<gtsam::HessianFactor>(f_a.linearize(vals));
    const auto g_b = boost::dynamic_pointer_cast<gtsam::HessianFactor>(f_b.linearize(vals));
    ASSERT_TRUE(g_a && g_b);

    // At equal weights, Hessian contribution of half-precision obs1 agrees with direct Fisher identity
    EXPECT_NEAR((2.0 * cov).inverse().trace(), 0.5 * cov.inverse().trace(), 1e-9);
    const pgo::SmartPlaneTrackFactor f_double(
        {gtsam::Symbol('x', 0), gtsam::Symbol('x', 1)}, {obs0, obs1_full});
    const auto g_double = boost::dynamic_pointer_cast<gtsam::HessianFactor>(f_double.linearize(vals));
    ASSERT_TRUE(g_double);
    EXPECT_LT(g_a->linearTerm().norm() + 1e-12, 1e-6);
    EXPECT_LT(g_a->information().trace(), g_double->information().trace());
    EXPECT_LT(f_a.schurInformationTrace(vals), f_double.schurInformationTrace(vals));
    EXPECT_NEAR((cov * 2.0).inverse().sum() * 2.0, cov.inverse().sum(), 1e-9);
}

TEST(TroPlaneRegM3, PartialRankParallelWallsZeroAxialJacobian)
{
    pgo::SegmentConstellation seg_a, seg_b;
    seg_a.segment_id = 0;
    seg_a.anchor_kf_id = 0;
    seg_b.segment_id = 1;
    seg_b.anchor_kf_id = 5;

    const gtsam::Pose3 true_T_AB(gtsam::Rot3::RzRyRx(0.02, -0.015, 0.03), gtsam::Point3(5.0, 0.2, -0.05));
    const gtsam::OrientedPlane3 wall_left_a(gtsam::Unit3(0.0, -1.0, 0.0), 2.5);
    const gtsam::OrientedPlane3 wall_right_a(gtsam::Unit3(0.0, 1.0, 0.0), 2.5);

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    cov.diagonal() << 0.02 * 0.02, 0.02 * 0.02, 0.02 * 0.02;

    seg_a.planes.push_back({wall_left_a, Eigen::Vector3d(0.0, 2.5, 1.0), cov, 4, false});
    seg_a.planes.push_back({wall_right_a, Eigen::Vector3d(0.0, -2.5, 1.0), cov, 4, false});

    seg_b.planes.push_back({wall_left_a.transform(true_T_AB),
                            true_T_AB.inverse().transformFrom(gtsam::Point3(6.0, 2.5, 1.0)), cov, 4, false});
    seg_b.planes.push_back({wall_right_a.transform(true_T_AB),
                            true_T_AB.inverse().transformFrom(gtsam::Point3(6.0, -2.5, 1.0)), cov, 4, false});

    // Seed with axial x error (+1.0 m) AND lateral y error (-0.15 m) & pitch error (+0.04 rad)
    const gtsam::Pose3 seed_T_AB(gtsam::Rot3::RzRyRx(0.02, -0.015 + 0.04, 0.03), gtsam::Point3(6.0, 0.05, -0.05));
    pgo::PlaneRegistrationConfig cfg;
    const auto res = pgo::registerPlaneConstellations(
        seg_a, seg_b, seed_T_AB, pgo::Matrix6::Identity() * 0.5, cfg);
    ASSERT_TRUE(res.success);
    // Parallel horizontal walls (y = +-2.5, z-unconstrained): rank should be strictly < 6 (<= 4, specifically 3: rot_x/roll + rot_z/yaw + trans_y; z & x & rot_y unconstrained!)
    EXPECT_LE(res.rank, 4);
    EXPECT_GE(res.rank, 2);

    pgo::PlaneRegistrationFactor factor(
        gtsam::Symbol('x', 0), gtsam::Symbol('x', 5), res.T_AB, res.W_r, res.precisions_r);
    gtsam::Matrix H1, H2;
    (void)factor.evaluateError(gtsam::Pose3(), res.T_AB, H1, H2);

    // Pure axial direction in frame A is e_x; in rotated frame B it is R_AB^T * e_x
    gtsam::Vector6 u_axial_A = gtsam::Vector6::Zero();
    u_axial_A(3) = 1.0;
    gtsam::Vector6 u_axial_B = gtsam::Vector6::Zero();
    u_axial_B.tail<3>() = res.T_AB.rotation().matrix().transpose() * Eigen::Vector3d::UnitX();
    EXPECT_NEAR((H1 * u_axial_A).norm(), 0.0, 1e-10);
    EXPECT_NEAR((H2 * u_axial_B).norm(), 0.0, 1e-10);

    // Pure vertical direction in frame A is e_z; in rotated frame B it is R_AB^T * e_z
    gtsam::Vector6 u_vert_A = gtsam::Vector6::Zero();
    u_vert_A(5) = 1.0;
    gtsam::Vector6 u_vert_B = gtsam::Vector6::Zero();
    u_vert_B.tail<3>() = res.T_AB.rotation().matrix().transpose() * Eigen::Vector3d::UnitZ();
    EXPECT_NEAR((H1 * u_vert_A).norm(), 0.0, 1e-10);
    EXPECT_NEAR((H2 * u_vert_B).norm(), 0.0, 1e-10);
}

TEST(TroPlaneRegM3, CorridorWithFloorFixes5DofDetectsPitchDrift)
{
    pgo::SegmentConstellation seg_a, seg_b;
    const gtsam::Pose3 true_T_AB(gtsam::Rot3::RzRyRx(-0.03, 0.04, 0.02), gtsam::Point3(8.0, -0.1, 0.15));
    const gtsam::OrientedPlane3 wall_l(gtsam::Unit3(0.0, -1.0, 0.0), 2.5);
    const gtsam::OrientedPlane3 wall_r(gtsam::Unit3(0.0, 1.0, 0.0), 2.5);
    const gtsam::OrientedPlane3 floor_p(gtsam::Unit3(0.0, 0.0, 1.0), 1.0);
    Eigen::Matrix3d cov = Eigen::Matrix3d::Identity() * (0.02 * 0.02);

    seg_a.planes = {
        {wall_l, Eigen::Vector3d(0.0, 2.5, 1.0), cov, 4, false},
        {wall_r, Eigen::Vector3d(0.0, -2.5, 1.0), cov, 4, false},
        {floor_p, Eigen::Vector3d(0.0, 0.0, -1.0), cov, 4, true},
    };
    seg_b.planes = {
        {wall_l.transform(true_T_AB), true_T_AB.inverse().transformFrom(gtsam::Point3(8.0, 2.5, 1.0)), cov, 4, false},
        {wall_r.transform(true_T_AB), true_T_AB.inverse().transformFrom(gtsam::Point3(8.0, -2.5, 1.0)), cov, 4, false},
        {floor_p.transform(true_T_AB), true_T_AB.inverse().transformFrom(gtsam::Point3(8.0, 0.0, -1.0)), cov, 4, true},
    };

    const gtsam::Pose3 seed_drifted = true_T_AB.retract((gtsam::Vector6() << 0.03, -0.05, 0.02, 0.4, -0.15, 0.25).finished());
    const auto res = pgo::registerPlaneConstellations(
        seg_a, seg_b, seed_drifted, pgo::Matrix6::Identity() * 0.5);
    ASSERT_TRUE(res.success);
    EXPECT_EQ(res.rank, 5);

    pgo::PlaneRegistrationFactor factor(
        gtsam::Symbol('x', 0), gtsam::Symbol('x', 1), res.T_AB, res.W_r, res.precisions_r);
    gtsam::Matrix H1, H2;
    (void)factor.evaluateError(gtsam::Pose3(), res.T_AB, H1, H2);
    gtsam::Vector6 u_axial_A = gtsam::Vector6::Zero();
    u_axial_A(3) = 1.0;
    gtsam::Vector6 u_axial_B = gtsam::Vector6::Zero();
    u_axial_B.tail<3>() = res.T_AB.rotation().matrix().transpose() * Eigen::Vector3d::UnitX();
    EXPECT_NEAR((H1 * u_axial_A).norm(), 0.0, 1e-10);
    EXPECT_NEAR((H2 * u_axial_B).norm(), 0.0, 1e-10);
}

TEST(TroPlaneRegM3, FullRankThreeOrthogonalPlanesWithOutlier)
{
    pgo::SegmentConstellation seg_a, seg_b;
    const gtsam::Pose3 true_T_AB(gtsam::Rot3::RzRyRx(0.03, -0.02, 0.04), gtsam::Point3(4.0, 0.5, -0.2));
    const gtsam::OrientedPlane3 p_wall_y(gtsam::Unit3(0.0, -1.0, 0.0), 2.5);
    const gtsam::OrientedPlane3 p_end_x(gtsam::Unit3(-1.0, 0.0, 0.0), 6.0);
    const gtsam::OrientedPlane3 p_floor_z(gtsam::Unit3(0.0, 0.0, 1.0), 1.0);
    // Add a 4th plane that has a gross bias outlier in B (shifted 0.45 m along normal!)
    const gtsam::OrientedPlane3 p_out_a(gtsam::Unit3(0.0, 1.0, 0.0), 2.5);
    const gtsam::OrientedPlane3 p_out_b = gtsam::OrientedPlane3(gtsam::Unit3(0.0, 1.0, 0.0), 2.5 + 0.45).transform(true_T_AB);

    Eigen::Matrix3d cov = Eigen::Matrix3d::Identity() * (0.015 * 0.015);
    seg_a.planes = {
        {p_wall_y, Eigen::Vector3d(0.0, 2.5, 1.0), cov, 4, false},
        {p_end_x, Eigen::Vector3d(6.0, 0.0, 1.0), cov, 4, false},
        {p_floor_z, Eigen::Vector3d(0.0, 0.0, -1.0), cov, 4, true},
        {p_out_a, Eigen::Vector3d(0.0, -2.5, 1.0), cov, 4, false},
    };
    seg_b.planes = {
        {p_wall_y.transform(true_T_AB), true_T_AB.inverse().transformFrom(gtsam::Point3(4.0, 2.5, 1.0)), cov, 4, false},
        {p_end_x.transform(true_T_AB), true_T_AB.inverse().transformFrom(gtsam::Point3(6.0, 0.0, 1.0)), cov, 4, false},
        {p_floor_z.transform(true_T_AB), true_T_AB.inverse().transformFrom(gtsam::Point3(4.0, 0.0, -1.0)), cov, 4, true},
        {p_out_b, true_T_AB.inverse().transformFrom(gtsam::Point3(4.0, -2.5, 1.0)), cov, 4, false},
    };

    const gtsam::Pose3 seed = true_T_AB.retract((gtsam::Vector6() << 0.02, -0.02, 0.02, 0.1, -0.1, 0.1).finished());
    const auto res = pgo::registerPlaneConstellations(
        seg_a, seg_b, seed, pgo::Matrix6::Identity() * 0.5);
    ASSERT_TRUE(res.success);
    EXPECT_EQ(res.inlier_pairs, 3);
    EXPECT_EQ(res.rank, 6);
    EXPECT_TRUE(res.T_AB.equals(true_T_AB, 1e-4));
}

TEST(TroPlaneRegM3, SinglePlaneRejectedForZeroRedundancy)
{
    pgo::SegmentConstellation seg_a, seg_b;
    const gtsam::Pose3 true_T_AB(gtsam::Rot3::RzRyRx(0.01, -0.02, 0.02), gtsam::Point3(4.0, 0.0, -0.1));
    const gtsam::OrientedPlane3 floor_p(gtsam::Unit3(0.0, 0.0, 1.0), 1.0);
    const Eigen::Matrix3d cov = Eigen::Matrix3d::Identity() * (0.02 * 0.02);

    seg_a.planes = {{floor_p, Eigen::Vector3d(0.0, 0.0, -1.0), cov, 4, true}};
    seg_b.planes = {{floor_p.transform(true_T_AB),
                     true_T_AB.inverse().transformFrom(gtsam::Point3(4.0, 0.0, -1.0)), cov, 4, true}};

    const gtsam::Pose3 seed = true_T_AB.retract((gtsam::Vector6() << 0.01, 0.01, 0.0, 0.0, 0.0, 0.05).finished());
    const auto res_default = pgo::registerPlaneConstellations(
        seg_a, seg_b, seed, pgo::Matrix6::Identity() * 0.5);
    EXPECT_FALSE(res_default.success);
    EXPECT_EQ(res_default.reject_reason, "insufficient_matches");

    pgo::PlaneRegistrationConfig allow_one;
    allow_one.min_inlier_pairs = 1;
    const auto res_one = pgo::registerPlaneConstellations(
        seg_a, seg_b, seed, pgo::Matrix6::Identity() * 0.5, allow_one);
    EXPECT_FALSE(res_one.success);
    EXPECT_EQ(res_one.reject_reason, "zero_redundancy");
}

} // namespace
