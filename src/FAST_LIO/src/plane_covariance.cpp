#include "plane_covariance.hpp"
#include "structural_priors.hpp"

#include <algorithm>
#include <cmath>

namespace pgo
{

Eigen::Matrix3d computeSensorPointCovariance(
    const Eigen::Vector3d& p_lidar,
    const double range_sigma_m,
    const double bearing_sigma_rad)
{
    const double sr = std::max(1e-4, range_sigma_m);
    const double r = p_lidar.allFinite() ? p_lidar.norm() : 0.0;
    if(r < 1e-3)
    {
        return Eigen::Matrix3d::Identity() * (sr * sr);
    }
    const Eigen::Vector3d dir = p_lidar / r;
    const double sb = std::max(1e-4, r * bearing_sigma_rad);
    const Eigen::Matrix3d perp = Eigen::Matrix3d::Identity() - dir * dir.transpose();
    Eigen::Matrix3d cov = (sr * sr) * (dir * dir.transpose()) + (sb * sb) * perp;
    return 0.5 * (cov + cov.transpose());
}

PlaneCovarianceEstimate computePlaneTangentCovariance(
    const std::vector<Eigen::Vector3d>& inlier_points_lidar,
    const Eigen::Vector3d& centroid_lidar,
    const Eigen::Vector3d& normal_lidar,
    const Eigen::Matrix3d& scatter_matrix,
    const double extra_scale,
    const PlaneCovarianceParams& params)
{
    PlaneCovarianceEstimate out;
    const std::size_t N = inlier_points_lidar.size();
    if(N < 3 || !centroid_lidar.allFinite() || !normal_lidar.allFinite() ||
       normal_lidar.norm() < 1e-9 || !scatter_matrix.allFinite())
    {
        return out;
    }

    const Eigen::Matrix3d sym_scatter = 0.5 * (scatter_matrix + scatter_matrix.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(sym_scatter);
    if(eig.info() != Eigen::Success || !eig.eigenvalues().allFinite() || !eig.eigenvectors().allFinite())
    {
        return out;
    }

    const double lambda3 = std::max(0.0, eig.eigenvalues()(0));
    const double lambda2 = std::max(lambda3 + 1e-5, eig.eigenvalues()(1));
    const double lambda1 = std::max(lambda2 + 1e-5, eig.eigenvalues()(2));
    out.eigenvalues = Eigen::Vector3d(lambda3, lambda2, lambda1);

    Eigen::Vector3d u3 = eig.eigenvectors().col(0).normalized();
    Eigen::Vector3d u2 = eig.eigenvectors().col(1).normalized();
    Eigen::Vector3d u1 = eig.eigenvectors().col(2).normalized();
    if(u3.dot(normal_lidar.normalized()) < 0.0)
        u3 = -u3;

    Eigen::Matrix3d U;
    U.col(0) = u1;
    U.col(1) = u2;
    U.col(2) = u3;

    Eigen::Matrix3d avg_pt_cov = Eigen::Matrix3d::Zero();
    const double inv_n = 1.0 / static_cast<double>(N);
    for(const auto& p : inlier_points_lidar)
    {
        avg_pt_cov.noalias() += computeSensorPointCovariance(
            p, params.sensor_range_sigma_m, params.sensor_bearing_sigma_rad);
    }
    avg_pt_cov *= inv_n;
    avg_pt_cov = 0.5 * (avg_pt_cov + avg_pt_cov.transpose());

    const double sensor_n_var = std::max(params.flatness_floor_lambda, u3.dot(avg_pt_cov * u3));
    const double rough_inflate = std::clamp(
        lambda3 / sensor_n_var, 1.0, std::max(1.0, params.max_roughness_inflate));
    out.roughness_inflate = rough_inflate;

    const Eigen::Matrix3d eff_pt_cov = rough_inflate * avg_pt_cov;
    const Eigen::Matrix3d C = U.transpose() * eff_pt_cov * U;
    const double lam[2] = {lambda1, lambda2};
    const double gap[2] = {std::max(1e-5, lambda1 - lambda3), std::max(1e-5, lambda2 - lambda3)};

    Eigen::Matrix3d D = Eigen::Matrix3d::Zero();
    for(int m = 0; m < 2; ++m)
    {
        for(int l = 0; l < 2; ++l)
        {
            const double num = (m == l ? lam[m] * C(2, 2) : 0.0) + lambda3 * C(m, l);
            D(m, l) = inv_n * num / (gap[m] * gap[l]);
        }
    }

    Eigen::Matrix<double, 6, 6> cov_nq = Eigen::Matrix<double, 6, 6>::Zero();
    cov_nq.topLeftCorner<3, 3>() = U * D * U.transpose();
    cov_nq.bottomRightCorner<3, 3>() = inv_n * eff_pt_cov;
    out.cov_nq = 0.5 * (cov_nq + cov_nq.transpose());

    // Exact forward derivatives into gtsam::OrientedPlane3::errorVector tangent coordinates [v_n (2); d (1)]
    gtsam::Matrix23 H_from_pt = gtsam::Matrix23::Zero();
    const gtsam::Unit3 unit_n = gtsam::Unit3::FromPoint3(gtsam::Point3(u3), H_from_pt);
    const gtsam::OrientedPlane3 nominal_p(unit_n, -u3.dot(centroid_lidar));
    gtsam::Matrix33 err_H_meas = gtsam::Matrix33::Identity();
    (void)nominal_p.errorVector(nominal_p, boost::none, err_H_meas);

    // Parameter map of [v_n; d] wrt [dn; dq]:
    // v_n = H_from_pt * dn, dd = -q^T * dn - n^T * dq
    Eigen::Matrix<double, 3, 6> J_plane_nq = Eigen::Matrix<double, 3, 6>::Zero();
    J_plane_nq.block<2, 3>(0, 0) = H_from_pt;
    J_plane_nq.block<1, 3>(2, 0) = -centroid_lidar.transpose();
    J_plane_nq.block<1, 3>(2, 3) = -u3.transpose();
    const Eigen::Matrix<double, 3, 6> P_nq = err_H_meas * J_plane_nq;

    const Eigen::Matrix3d pca_part = P_nq * out.cov_nq * P_nq.transpose();

    // Centroid-pivoted regularization floor in OrientedPlane3::errorVector coordinates:
    // Notice FromPoint3 right-inverse is H_from_pt^T (H_from_pt * H_from_pt^T = I_2 and u3^T H_from_pt^T = 0),
    // so dn = H_from_pt^T dv_n => dd = -q^T H_from_pt^T dv_n + dd_cent.
    const double scale = std::max(1.0, extra_scale);
    const double rough_scale = std::sqrt(rough_inflate);
    const double sn_floor = params.min_normal_sigma_rad * rough_scale * scale;
    const double sd_floor = params.min_dist_sigma_m * rough_scale * scale;

    Eigen::Matrix3d J_piv = Eigen::Matrix3d::Identity();
    J_piv.block<1, 2>(2, 0) = -(H_from_pt * centroid_lidar).transpose();
    const Eigen::Matrix3d P_piv = err_H_meas * J_piv;
    Eigen::Vector3d floor_diag(sn_floor * sn_floor, sn_floor * sn_floor, sd_floor * sd_floor);

    Eigen::Matrix3d sigma_tangent =
        (scale * scale) * pca_part + P_piv * floor_diag.asDiagonal() * P_piv.transpose();

    sigma_tangent = 0.5 * (sigma_tangent + sigma_tangent.transpose());
    out.cov_tangent = sigma_tangent;

    // Map sigma_tangent back to physical [dv_n; dd_cent] via P_piv^{-1} for readable empirical sigmas
    const Eigen::Matrix3d cov_cent = P_piv.inverse() * sigma_tangent * P_piv.inverse().transpose();
    out.empirical_sigma_n_rad = std::sqrt(std::max(0.0, 0.5 * (cov_cent(0, 0) + cov_cent(1, 1))));
    out.empirical_sigma_d_m = std::sqrt(std::max(0.0, cov_cent(2, 2)));
    out.valid = sigma_tangent.allFinite();
    return out;
}

Eigen::Matrix3d scalePlaneTangentCovariance(
    const Eigen::Matrix3d& cov_tangent,
    const Eigen::Vector3d& normal_lidar,
    const Eigen::Vector3d& centroid_lidar,
    const double normal_scale,
    const double dist_scale)
{
    if(!cov_tangent.allFinite() || !normal_lidar.allFinite() ||
       normal_lidar.norm() < 1e-9 || !centroid_lidar.allFinite())
    {
        return cov_tangent;
    }
    const double sn = std::max(1e-3, normal_scale);
    const double sd = std::max(1e-3, dist_scale);
    if(std::abs(sn - 1.0) < 1e-6 && std::abs(sd - 1.0) < 1e-6)
        return cov_tangent;

    const Eigen::Vector3d u3 = normal_lidar.normalized();
    gtsam::Matrix23 H_from_pt = gtsam::Matrix23::Zero();
    const gtsam::Unit3 unit_n = gtsam::Unit3::FromPoint3(gtsam::Point3(u3), H_from_pt);
    const gtsam::OrientedPlane3 nominal_p(unit_n, -u3.dot(centroid_lidar));
    gtsam::Matrix33 err_H_meas = gtsam::Matrix33::Identity();
    (void)nominal_p.errorVector(nominal_p, boost::none, err_H_meas);

    Eigen::Matrix3d J_piv = Eigen::Matrix3d::Identity();
    J_piv.block<1, 2>(2, 0) = -(H_from_pt * centroid_lidar).transpose();
    const Eigen::Matrix3d P_piv = err_H_meas * J_piv;
    const Eigen::Matrix3d D_scale = Eigen::Vector3d(sn, sn, sd).asDiagonal();
    const Eigen::Matrix3d A = P_piv * D_scale * P_piv.inverse();
    Eigen::Matrix3d scaled = A * cov_tangent * A.transpose();
    return 0.5 * (scaled + scaled.transpose());
}

} // namespace pgo
