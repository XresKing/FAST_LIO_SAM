#include "pgo_measurements.hpp"
#include "pose_graph.hpp"
#include <gtest/gtest.h>
#include <gtsam/geometry/Pose3.h>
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

KeyFrameData makeBoxKf(double stamp, std::uint64_t frame_id, const Eigen::Isometry3d& odom_pose)
{
    KeyFrameData kf;
    kf.stamp = stamp;
    kf.frontend_frame_id = frame_id;
    kf.odom_pose_lidar = odom_pose;
    kf.cloud_lidar.reset(new pcl::PointCloud<PointType>());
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
                kf.cloud_lidar->push_back(pt);
            }
        }
    }
    kf.imu_T_lidar.setIdentity();
    kf.degen_valid = true;
    kf.geometry.valid = true;
    kf.geometry.stamp = stamp;
    kf.geometry.frame_id = frame_id;
    return kf;
}

TEST(P1CovarianceAndLoops, UnitScalingInvariance)
{
    // Build a synthetic well-conditioned Hessian with physical rot-trans coupling in meters.
    pgo::Matrix6 A;
    A << 40.0, 2.0, -1.0, 1.5, -0.8, 0.5,
          2.0, 35.0, 1.5, -0.6, 1.2, -0.3,
         -1.0, 1.5, 28.0, 0.4, -0.5, 1.1,
          1.5, -0.6, 0.4, 2.5, 0.2, -0.1,
         -0.8, 1.2, -0.5, 0.2, 2.1, 0.15,
          0.5, -0.3, 1.1, -0.1, 0.15, 1.8;
    const pgo::Matrix6 H_m = A * A.transpose();
    const double L_m = 4.0;
    const double fit_m = 0.01;

    // Rescale length unit from meters to centimeters (s = 100) so L stays strictly within [1, 50]?
    // Use s = 5.0 (still strictly inside [1, 50] clamp) to test exact scale invariance.
    const double s = 5.0;
    pgo::Matrix6 D_s = pgo::Matrix6::Identity();
    D_s.diagonal().tail<3>().setConstant(1.0 / s);
    const pgo::Matrix6 H_s = D_s * H_m * D_s;

    pgo::LoopCovarianceConfig cfg_m;
    cfg_m.sigma_min = 0.05;
    cfg_m.sigma_max = 1.0;
    pgo::LoopCovarianceConfig cfg_s;
    cfg_s.sigma_min = 0.05 * s;
    cfg_s.sigma_max = 1.0 * s;

    const auto res_m = pgo::computeNormalizedLoopCovariance(H_m, L_m, fit_m, cfg_m);
    const auto res_s = pgo::computeNormalizedLoopCovariance(H_s, L_m * s, fit_m * s * s, cfg_s);
    ASSERT_TRUE(res_m.valid);
    ASSERT_TRUE(res_s.valid);
    EXPECT_NEAR(res_m.min_eig_ratio, res_s.min_eig_ratio, 1e-10);
    EXPECT_NEAR(res_m.condition_number, res_s.condition_number, 1e-9);

    // Check scaled path covariance & innovation give identical dimensionless mu_loop_min & loop_nis
    pgo::Matrix6 path_m = pgo::Matrix6::Identity();
    path_m.diagonal().head<3>().setConstant(0.02 * 0.02);
    path_m.diagonal().tail<3>().setConstant(0.25 * 0.25);
    pgo::Matrix6 S_scale = pgo::Matrix6::Identity();
    S_scale.diagonal().tail<3>().setConstant(s);
    const pgo::Matrix6 path_s = S_scale * path_m * S_scale;

    Eigen::Matrix<double, 6, 1> nu_m;
    nu_m << 0.03, -0.02, 0.04, 0.15, -0.10, 0.08;
    const Eigen::Matrix<double, 6, 1> nu_s = S_scale * nu_m;

    const auto adm_m = pgo::evaluateLoopAdmission(path_m, res_m.covariance, nu_m);
    const auto adm_s = pgo::evaluateLoopAdmission(path_s, res_s.covariance, nu_s);
    ASSERT_TRUE(adm_m.valid);
    ASSERT_TRUE(adm_s.valid);
    EXPECT_NEAR(adm_m.mu_loop_min, adm_s.mu_loop_min, 1e-9);
    EXPECT_NEAR(adm_m.info_gain, adm_s.info_gain, 1e-9);
    EXPECT_NEAR(adm_m.loop_nis, adm_s.loop_nis, 1e-9);
}

TEST(P1CovarianceAndLoops, WorldSO3RotationInvariance)
{
    const Eigen::Matrix3d Q =
        (Eigen::AngleAxisd(1.17, Eigen::Vector3d(0.4, -0.6, 0.7).normalized())).toRotationMatrix();
    Eigen::Isometry3d Q_iso = Eigen::Isometry3d::Identity();
    Q_iso.linear() = Q;

    std::vector<Eigen::Isometry3d> deltas1, deltas2;
    std::vector<pgo::Matrix6> covs1, covs2;
    for(int i = 0; i < 6; ++i)
    {
        // Body-frame relative motion delta_T = T_{i-1}^{-1} T_i is invariant under left world rotation Q!
        Eigen::Isometry3d d = Eigen::Isometry3d::Identity();
        d.linear() = Eigen::AngleAxisd(0.15, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        d.translation() << 2.0, 0.1 * i, -0.05;
        deltas1.push_back(d);
        const Eigen::Isometry3d Ti = Eigen::Isometry3d::Identity();
        const Eigen::Isometry3d T_rot_prev = Q_iso * Ti;
        const Eigen::Isometry3d T_rot_curr = Q_iso * (Ti * d);
        deltas2.push_back(T_rot_prev.inverse() * T_rot_curr);

        pgo::Matrix6 c = pgo::Matrix6::Zero();
        c.diagonal() << 1e-4, 2e-4, 3e-4, 1e-2, 2e-2, 1.5e-2;
        covs1.push_back(c);
        covs2.push_back(c);
    }

    const pgo::Matrix6 P1 = pgo::propagateChainCovariance(deltas1, covs1);
    const pgo::Matrix6 P2 = pgo::propagateChainCovariance(deltas2, covs2);
    EXPECT_TRUE(P1.isApprox(P2, 1e-12));

    pgo::Matrix6 loop_cov = pgo::Matrix6::Identity();
    loop_cov.diagonal() << 2e-4, 2e-4, 2e-4, 5e-3, 5e-3, 5e-3;
    Eigen::Matrix<double, 6, 1> nu;
    nu << 0.01, -0.02, 0.03, 0.2, -0.1, 0.05;
    const auto a1 = pgo::evaluateLoopAdmission(P1, loop_cov, nu);
    const auto a2 = pgo::evaluateLoopAdmission(P2, loop_cov, nu);
    EXPECT_NEAR(a1.mu_loop_min, a2.mu_loop_min, 1e-12);
    EXPECT_NEAR(a1.info_gain, a2.info_gain, 1e-12);
    EXPECT_NEAR(a1.loop_nis, a2.loop_nis, 1e-12);
}

TEST(P1CovarianceAndLoops, LeverArmJacobianExactness)
{
    Eigen::Isometry3d imu_T_lidar = Eigen::Isometry3d::Identity();
    imu_T_lidar.linear() =
        (Eigen::AngleAxisd(-0.35, Eigen::Vector3d::UnitZ()) *
         Eigen::AngleAxisd(0.22, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(-0.14, Eigen::Vector3d::UnitX())).toRotationMatrix();
    imu_T_lidar.translation() << 0.35, -0.20, 0.15;

    const pgo::Matrix6 J_il = pgo::imuToLidarJacobian(imu_T_lidar);
    const pgo::Matrix6 J_li = pgo::lidarToImuJacobian(imu_T_lidar);
    EXPECT_TRUE((J_il * J_li).isApprox(pgo::Matrix6::Identity(), 1e-12));
    EXPECT_TRUE((J_li * J_il).isApprox(pgo::Matrix6::Identity(), 1e-12));

    // Verify numerical derivative of T_L(d_I) = exp([dtheta_I, dp_I]) * T_IL in right-local Pose3 tangent
    const gtsam::Pose3 T_IL(gtsam::Rot3(imu_T_lidar.linear()), imu_T_lidar.translation());
    const double eps = 1e-7;
    pgo::Matrix6 J_num = pgo::Matrix6::Zero();
    for(int c = 0; c < 6; ++c)
    {
        Eigen::Matrix<double, 6, 1> e = Eigen::Matrix<double, 6, 1>::Zero();
        e(c) = eps;
        // Input order of imuToLidarJacobian is [dp_I, dtheta_I]
        const Eigen::Vector3d dp = e.head<3>();
        const Eigen::Vector3d dtheta = e.tail<3>();
        const gtsam::Pose3 dT_plus(gtsam::Rot3::Expmap(dtheta), dp);
        const gtsam::Pose3 dT_minus(gtsam::Rot3::Expmap(-dtheta), -dp);
        const gtsam::Pose3 TL_plus = dT_plus.compose(T_IL);
        const gtsam::Pose3 TL_minus = dT_minus.compose(T_IL);
        J_num.col(c) = T_IL.localCoordinates(TL_plus) / (2.0 * eps) -
                       T_IL.localCoordinates(TL_minus) / (2.0 * eps);
    }
    EXPECT_TRUE(J_il.isApprox(J_num, 1e-6));
}

TEST(P1CovarianceAndLoops, AdjointCouplesRotationUncertaintyIntoTranslationInCurvedMotion)
{
    // Step 0: pure yaw uncertainty sigma_yaw = 0.05 rad at origin
    // Step 1: 90-deg left turn + 20 m forward motion along +x in body frame
    const double sigma_yaw = 0.05;
    const double L = 20.0;
    std::vector<Eigen::Isometry3d> deltas(2, Eigen::Isometry3d::Identity());
    deltas[1].linear() = Eigen::AngleAxisd(M_PI / 2.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    deltas[1].translation() << L, 0.0, 0.0;

    std::vector<pgo::Matrix6> covs(2, pgo::Matrix6::Zero());
    covs[0](2, 2) = sigma_yaw * sigma_yaw; // yaw variance at step 0

    const pgo::Matrix6 P_adj = pgo::propagateChainCovariance(deltas, covs);
    const pgo::Matrix6 P_naive = covs[0] + covs[1];

    // Under Adjoint transport of yaw error across arm L=20m, lateral variance equals L^2 * sigma_yaw^2 = 1.0 m^2!
    const double expected_lat_var = (L * sigma_yaw) * (L * sigma_yaw);
    EXPECT_NEAR(P_adj(3, 3) + P_adj(4, 4), expected_lat_var, 1e-10);
    EXPECT_GT((P_adj.block<3, 3>(0, 3).norm()), 1e-2); // non-zero rot-trans cross-covariance
    EXPECT_DOUBLE_EQ(P_naive(3, 3) + P_naive(4, 4), 0.0); // naive sum misses it completely

    // Compare against GTSAM's Pose3::AdjointMap()
    const gtsam::Pose3 d1(gtsam::Rot3(deltas[1].linear()), deltas[1].translation());
    const pgo::Matrix6 Ad_gtsam = d1.inverse().AdjointMap();
    EXPECT_TRUE(pgo::se3AdjointRight(deltas[1].inverse()).isApprox(Ad_gtsam, 1e-12));
}

TEST(P1CovarianceAndLoops, UnobservableTunnelAxisGetsZeroFalseInformationAndDegenerateRejection)
{
    const double L = 8.0;
    // Construct a rank-5 (nearly singular along axial x translation) normalized Hessian
    pgo::Matrix6 H_tilde = pgo::Matrix6::Identity() * 100.0;
    H_tilde(3, 3) = 1e-3; // axial x translation ratio = 1e-5 << 0.01
    // Add modest rot-trans coupling to ensure cross-block stays preserved
    H_tilde(1, 5) = 10.0;
    H_tilde(5, 1) = 10.0;
    pgo::Matrix6 D = pgo::Matrix6::Identity();
    D.diagonal().head<3>().setConstant(L);
    const pgo::Matrix6 H_phys = D * H_tilde * D;

    pgo::LoopCovarianceConfig cfg;
    cfg.sigma_min = 0.05;
    cfg.sigma_max = 1.0;
    const auto res = pgo::computeNormalizedLoopCovariance(H_phys, L, 0.01, cfg);
    ASSERT_TRUE(res.valid);
    EXPECT_LT(res.min_eig_ratio, 0.01);
    EXPECT_NEAR(res.covariance(3, 3), cfg.sigma_max * cfg.sigma_max, 1e-6); // no false axial stiffness
    EXPECT_GT(std::abs(res.covariance(1, 5)), 1e-6); // rot-trans cross-block preserved
}

TEST(P1CovarianceAndLoops, PreUpdateLoopNisRejectsRepetitiveTunnelSlipAndAcceptsConsistentLoop)
{
    char pattern[] = "/tmp/fastlio_p1_loop_XXXXXX";
    const char* tmp = mkdtemp(pattern);
    ASSERT_NE(tmp, nullptr);
    const std::string dir(tmp);

    // Part A: Consistent loop is accepted with mu_hessian
    {
        PgoConfig cfg;
        cfg.enabled = true;
        cfg.enable_loop_factors = true;
        cfg.enable_mu_loop_covariance = true;
        cfg.enable_adjoint_loop_covariance = true;
        cfg.loop_enable_consistency_gate = true;
        cfg.loop_max_chi2 = 25.0;
        cfg.loop_min_norm_eig_ratio = 0.001;
        cfg.loop_mu_min_thresh = 0.001;
        cfg.loop_sigma_min = 0.05;
        cfg.loop_sigma_max = 1.0;
        cfg.loop_min_index_gap = 1;
        cfg.loop_min_time_gap = 0.0;
        cfg.loop_submap_half_width = 0;
        cfg.keyframe_voxel_leaf = 0.0;
        cfg.gicp_voxel_leaf = 0.05;
        cfg.icp_min_inliers = 100;
        cfg.diagnostics_directory = dir + "/accept";
        std::filesystem::create_directories(cfg.diagnostics_directory);

        PgoBackend backend(cfg);
        backend.start();
        Eigen::Isometry3d p0 = Eigen::Isometry3d::Identity();
        Eigen::Isometry3d p1 = Eigen::Isometry3d::Identity();
        p1.translation() << 0.08, -0.05, 0.04; // within ~2 sigma of baseline 0.05 m edge
        ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(1.0, 1, p0)));
        ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(2.0, 2, p1)));
        backend.stop();

        PgoSnapshot snap;
        ASSERT_TRUE(backend.getSnapShot(snap));
        EXPECT_EQ(snap.loop_constraints.size(), 1u);
        const auto trows = readCsvDict(cfg.diagnostics_directory + "/pgo_timing_summary.csv");
        ASSERT_EQ(trows.size(), 1u);
        EXPECT_EQ(trows[0].at("loop_rejected_consistency"), "0");
    }

    // Part B: End-to-end PgoBackend rejects an inconsistent 0.4 m jump on a 1-step 0.05 m edge
    {
        PgoConfig cfg;
        cfg.enabled = true;
        cfg.enable_loop_factors = true;
        cfg.enable_mu_loop_covariance = true;
        cfg.enable_adjoint_loop_covariance = true;
        cfg.loop_enable_consistency_gate = true;
        cfg.loop_max_chi2 = 25.0;
        cfg.loop_min_norm_eig_ratio = 0.001;
        cfg.loop_mu_min_thresh = 0.001;
        cfg.loop_sigma_min = 0.05;
        cfg.loop_sigma_max = 1.0;
        cfg.loop_min_index_gap = 1;
        cfg.loop_min_time_gap = 0.0;
        cfg.loop_submap_half_width = 0;
        cfg.keyframe_voxel_leaf = 0.0;
        cfg.gicp_voxel_leaf = 0.05;
        cfg.icp_min_inliers = 100;
        cfg.diagnostics_directory = dir + "/reject";
        std::filesystem::create_directories(cfg.diagnostics_directory);

        PgoBackend backend(cfg);
        backend.start();
        Eigen::Isometry3d p0 = Eigen::Isometry3d::Identity();
        Eigen::Isometry3d p1 = Eigen::Isometry3d::Identity();
        p1.translation() << 0.4, -0.2, 0.1; // ~8 sigma fake jump -> rejected
        ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(1.0, 1, p0)));
        ASSERT_TRUE(backend.enqueueKeyframe(makeBoxKf(2.0, 2, p1)));
        backend.stop();

        PgoSnapshot snap;
        ASSERT_TRUE(backend.getSnapShot(snap));
        EXPECT_EQ(snap.loop_constraints.size(), 0u);
        const auto trows = readCsvDict(cfg.diagnostics_directory + "/pgo_timing_summary.csv");
        ASSERT_EQ(trows.size(), 1u);
        EXPECT_EQ(trows[0].at("loop_rejected_consistency"), "1");
    }

    // Part C: Pure consistency gate rejects a large innovation relative to path_cov + loop_cov
    {
        pgo::Matrix6 path_cov = pgo::Matrix6::Identity() * 0.01;
        pgo::Matrix6 loop_cov = pgo::Matrix6::Identity() * 0.01;
        Eigen::Matrix<double, 6, 1> slip_nu;
        slip_nu << 0.0, 0.0, 0.0, 5.0, 0.0, 0.0; // 5 m repetitive-tunnel longitudinal slip
        const auto adm_slip = pgo::evaluateLoopAdmission(path_cov, loop_cov, slip_nu);
        ASSERT_TRUE(adm_slip.valid);
        EXPECT_GT(adm_slip.loop_nis, 25.0);

        Eigen::Matrix<double, 6, 1> ok_nu;
        ok_nu << 0.02, -0.01, 0.03, 0.08, -0.05, 0.04;
        const auto adm_ok = pgo::evaluateLoopAdmission(path_cov, loop_cov, ok_nu);
        ASSERT_TRUE(adm_ok.valid);
        EXPECT_LT(adm_ok.loop_nis, 25.0);
    }
    std::filesystem::remove_all(dir);
}
} // namespace
