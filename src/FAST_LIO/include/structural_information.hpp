#ifndef FAST_LIO_STRUCTURAL_INFORMATION_HPP
#define FAST_LIO_STRUCTURAL_INFORMATION_HPP

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <gtsam/geometry/OrientedPlane3.h>
#include <gtsam/geometry/Pose3.h>
#include <vector>

#include "pgo_measurements.hpp"

namespace pgo
{

struct ObservabilityReport
{
    int rank = 0;
    int nullspace_dim = 6;
    int pure_trans_nullspace_dim = 3;
    int pure_rot_nullspace_dim = 3;
    double condition_number = std::numeric_limits<double>::infinity();
    // Normalized eigenvalues sorted ascending (units: 1/m^2 under metric diag(L0,L0,L0,1,1,1))
    Eigen::Matrix<double, 6, 1> normalized_eigenvalues = Eigen::Matrix<double, 6, 1>::Zero();
    // Orthonormal eigenvectors (columns) in physical LiDAR right-tangent [omega_L (3); v_L (3)]
    Matrix6 normalized_eigenvectors = Matrix6::Identity();
    // Columns span ker(H_struct) in LiDAR right-tangent [omega_L (3); v_L (3)]
    Eigen::Matrix<double, 6, Eigen::Dynamic> nullspace_basis;
    // Pure translational nullspace vectors in R^3 (v such that n_i^T v = 0)
    Eigen::Matrix<double, 3, Eigen::Dynamic> pure_trans_nullspace;
    // Pure rotational nullspace vectors in R^3 (w such that n_i x w = 0)
    Eigen::Matrix<double, 3, Eigen::Dynamic> pure_rot_nullspace;
};

struct SchurGainResult
{
    bool valid = false;
    double min_delta_s_eigenvalue = 0.0;
    int kernel_dim = 0;
    Eigen::MatrixXd H_xx_0;
    Eigen::MatrixXd delta_S;
    Eigen::MatrixXd S;

    double varianceReductionRatio(const Eigen::VectorXd& u) const;
};

/**
 * @brief Exact inverse of pgo::imuToLidarJacobian(imu_T_lidar):
 *        maps LiDAR right-tangent [omega_L (3); v_L (3)] to IMU-frame [v_I (3); omega_I (3)].
 */
Matrix6 lidarRightToImuJacobian(const Eigen::Isometry3d& imu_T_lidar);

/**
 * @brief Transform a 6x6 symmetric matrix in IMU-frame [v_I, omega_I] ordering into
 *        LiDAR right-tangent [omega_L, v_L] ordering via J_LI^{-T} M_imu J_LI^{-1}.
 */
Matrix6 transformInfoImuToLidarRight(const Matrix6& info_imu, const Eigen::Isometry3d& imu_T_lidar);

/**
 * @brief Proposition 1: assemble local structural Hessian H_struct = sum_i sigma_i^{-2} J_i^T J_i
 *        in LiDAR right-tangent [omega_L (3); v_L (3)], where J_i = [(p_i x n_i)^T, n_i^T].
 */
Matrix6 computePointPlaneStructuralHessian(
    const std::vector<Eigen::Vector3d>& points_lidar,
    const std::vector<Eigen::Vector3d>& normals_lidar,
    const std::vector<double>& sigmas);

/**
 * @brief Assemble 6x6 structural information contributed by an OrientedPlane3 measurement
 *        with tangent-space covariance Sigma_p (3x3) in LiDAR right-tangent [omega_L, v_L].
 */
Matrix6 computePlaneObservationHessian(
    const gtsam::OrientedPlane3& plane_lidar,
    const Eigen::Matrix3d& cov_tangent);

/**
 * @brief Assemble 6x6 structural information contributed by a 4-DoF CylinderSectionFactor
 *        observation at local pose X(curr), exposing its 2-DoF axial nullspace span{[u;0],[0;u]}.
 */
Matrix6 computeCylinderSectionHessian(
    const Eigen::Vector3d& center_perp_lidar,
    const Eigen::Vector3d& axis_lidar,
    double pos_sigma_m,
    double dir_sigma_rad);

/**
 * @brief Assemble 6x6 attitude information H_grav = diag(sigma_g^{-2}(I - g g^T), 0)
 *        for a 2-DoF Unit3 gravity factor in [omega_L, v_L].
 */
Matrix6 computeGravityAttitudeHessian(
    const Eigen::Vector3d& gravity_dir_lidar,
    double sigma_rad);

/**
 * @brief Spectral rank and nullspace analysis of structural Hessian H_struct in [omega_L, v_L].
 */
ObservabilityReport analyzeObservability(
    const Matrix6& H_struct,
    double length_scale_m = 5.0,
    double null_tol = 1e-6);

/**
 * @brief Proposition 1 global nullspace accumulation along a trajectory T_0k = world_T_lidar_k.
 *        Each local Hessian H_k is pulled back to the start frame via Ad_{T_0k^{-1}}:
 *        H_accum += Ad_{T_0k^{-1}}^T H_k Ad_{T_0k^{-1}}.
 */
class TrajectoryObservabilityAccumulator
{
public:
    explicit TrajectoryObservabilityAccumulator(double length_scale_m = 5.0, double null_tol = 1e-6)
        : length_scale_m_(length_scale_m), null_tol_(null_tol)
    {}

    void reset();

    void addStep(const Eigen::Isometry3d& T_0k,
                 const Matrix6& H_struct_local,
                 const Matrix6& H_gravity_local = Matrix6::Zero());

    const Matrix6& accumulatedStructuralHessian() const { return H_struct_accum_; }
    const Matrix6& accumulatedTotalHessian() const { return H_total_accum_; }
    std::size_t stepCount() const { return steps_; }
    double cumulativeBendRad() const { return cumulative_bend_rad_; }

    ObservabilityReport analyzeStructuralOnly() const;
    ObservabilityReport analyzeWithGravity() const;

private:
    double length_scale_m_ = 5.0;
    double null_tol_ = 1e-6;
    std::size_t steps_ = 0;
    bool has_prev_rot_ = false;
    Eigen::Matrix3d prev_R_ = Eigen::Matrix3d::Identity();
    double cumulative_bend_rad_ = 0.0;
    Matrix6 H_struct_accum_ = Matrix6::Zero();
    Matrix6 H_total_accum_ = Matrix6::Zero();
};

/**
 * @brief Proposition 2 Schur complement: S = H_xx^0 + (A - B C^\dagger B^T).
 *        Works for single-pose (6x6) or multi-pose (6K x 6K) systems.
 */
SchurGainResult computeSchurStructuralGain(
    const Eigen::MatrixXd& H_xx_0,
    const Eigen::MatrixXd& A,
    const Eigen::MatrixXd& B,
    const Eigen::MatrixXd& C,
    double pinv_tol = 1e-12);

/**
 * @brief Generalized eigenvalue spectrum mu_k(S_L, B_prior_L) sorted ascending, aligning
 *        frontend IMU-frame [v_I, omega_I] GeometrySnapshot matrices to LiDAR right-tangent [omega_L, v_L].
 */
Eigen::Matrix<double, 6, 1> computeAugmentedStructuralMu(
    const GeometrySnapshot& geometry,
    const Matrix6& delta_S_lidar);

} // namespace pgo

#endif // FAST_LIO_STRUCTURAL_INFORMATION_HPP
