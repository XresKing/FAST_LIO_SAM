#ifndef FAST_LIO_PLANE_COVARIANCE_HPP
#define FAST_LIO_PLANE_COVARIANCE_HPP

#include <Eigen/Dense>
#include <gtsam/geometry/OrientedPlane3.h>
#include <vector>

namespace pgo
{

struct PlaneCovarianceParams
{
    double sensor_range_sigma_m = 0.02;
    double sensor_bearing_sigma_rad = 0.15 * 3.14159265358979323846 / 180.0;
    double min_normal_sigma_rad = 0.5 * 3.14159265358979323846 / 180.0;
    double min_dist_sigma_m = 0.015;
    double max_roughness_inflate = 25.0;
    double flatness_floor_lambda = 1e-5;
};

struct PlaneCovarianceEstimate
{
    bool valid = false;
    // 3x3 tangent covariance of gtsam::OrientedPlane3(Unit3(n), d) = [v_n (2); d (1)]
    Eigen::Matrix3d cov_tangent = Eigen::Matrix3d::Identity() * 0.01;
    // 6x6 [delta n (3); delta q (3)] covariance in LiDAR frame
    Eigen::Matrix<double, 6, 6> cov_nq = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Vector3d eigenvalues = Eigen::Vector3d::Zero(); // lambda3 <= lambda2 <= lambda1
    double roughness_inflate = 1.0;
    double empirical_sigma_n_rad = 0.0;
    double empirical_sigma_d_m = 0.0;
};

/**
 * @brief Sensor noise covariance Sigma_pt(p) for a single 3D point in LiDAR frame
 *        from radial range sigma_r and transverse bearing sigma_theta * ||p||.
 */
Eigen::Matrix3d computeSensorPointCovariance(
    const Eigen::Vector3d& p_lidar,
    double range_sigma_m = 0.02,
    double bearing_sigma_rad = 0.15 * 3.14159265358979323846 / 180.0);

/**
 * @brief Closed-form 6x6 [n, q] PCA perturbation covariance projected onto
 *        gtsam::OrientedPlane3 tangent space [v_n (2); d (1)] with roughness-adaptive
 *        Empirical Bayes scaling and centroid-pivoted regularization (origin-shift invariant).
 */
PlaneCovarianceEstimate computePlaneTangentCovariance(
    const std::vector<Eigen::Vector3d>& inlier_points_lidar,
    const Eigen::Vector3d& centroid_lidar,
    const Eigen::Vector3d& normal_lidar,
    const Eigen::Matrix3d& scatter_matrix,
    double extra_scale = 1.0,
    const PlaneCovarianceParams& params = PlaneCovarianceParams());

/**
 * @brief Scale normal vs centroid-distance uncertainties independently in OrientedPlane3
 *        errorVector coordinates using centroid-pivoted conjugation P_piv * diag(sn,sn,sd) * P_piv^{-1},
 *        so inflating normal uncertainty does not distort centroid-frame distance precision.
 */
Eigen::Matrix3d scalePlaneTangentCovariance(
    const Eigen::Matrix3d& cov_tangent,
    const Eigen::Vector3d& normal_lidar,
    const Eigen::Vector3d& centroid_lidar,
    double normal_scale,
    double dist_scale = 1.0);

} // namespace pgo

#endif // FAST_LIO_PLANE_COVARIANCE_HPP
