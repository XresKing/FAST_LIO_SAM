#ifndef FAST_LIO_RISK_LIMITED_FUSION_HPP
#define FAST_LIO_RISK_LIMITED_FUSION_HPP

#include <Eigen/Dense>
#include <string>

#include "pgo_measurements.hpp"

namespace pgo
{

/**
 * @brief Configuration for directional MSE risk-limited factor admission and rollback (N17).
 *
 * Theoretical condition (gpt6_1.md §5.3 Design 3):
 * Given linearized measurement z = H x + b + v with prior covariance P^- (SPD),
 * measurement noise covariance R (SPD), and systematic bias ellipsoid
 *   B_set = { b : b^T B^{-1} b <= 1 },  B >= 0,
 * let S = H P^- H^T + R, K = P^- H^T S^{-1}, and Joseph posterior
 *   P^+ = (I - K H) P^- (I - K H)^T + K R K^T.
 * Then the worst-case directional MSE net benefit matrix is
 *   M_MSE = P^- - P^+ - K B K^T   (= K (S - B) K^T).
 * Along any direction u, worst-case MSE strictly decreases iff u^T M_MSE u > 0.
 *
 * Assumptions (explicitly NOT an unconditional zero-regression theorem):
 *   1. Local linearization holds around the current state estimate.
 *   2. Systematic registration / non-planarity bias lies within B_set.
 *   3. Prior-measurement cross-correlation is conservatively absorbed into
 *      co-source inflation on R (and/or B).
 */
struct RiskLimitedConfig
{
    bool enabled = true;

    // Loop systematic bias ellipsoid parameters (unaveraged residual RMS + voxel quantization floor).
    double loop_bias_fit_scale = 0.35;
    double loop_bias_voxel_scale = 0.25;
    double loop_min_worst_eig_margin = 0.0;
    double loop_min_trace_gain = 1e-5;

    // Structural plane systematic bias parameters (curvature / non-planarity floor).
    bool enable_plane_risk_gate = true;
    double plane_bias_rmse_scale = 1.0;
    double plane_bias_normal_floor_deg = 0.35;
    double plane_bias_dist_floor_m = 0.015;
    double plane_min_worst_eig_margin = -1e-6;

    // Post-update iSAM2 loop verification & rollback.
    bool enable_loop_rollback = true;
    double loop_rollback_max_res = 25.0;
    double loop_rollback_max_odom_nis_ratio = 3.0;
};

struct RiskEvaluationResult
{
    bool valid = false;
    bool admitted = false;
    double min_active_mse_margin = 0.0;
    double weak_dir_mse_gain = 0.0;
    double normalized_trace_gain = 0.0;
    double max_bias_penalty = 0.0;
    std::string rejection_reason;
};

/**
 * @brief Build unaveraged systematic registration bias ellipsoid B_loop (6x6, right-local [rad, m]).
 *
 * Unlike random registration noise R_loop (which averages down by 1 / M_patch and is clamped to
 * sigma_max^2), systematic bias does NOT average down with macro-patch count and scales with the
 * un-clamped normalized Hessian conditioning.
 */
Matrix6 buildLoopBiasEllipsoid(const Matrix6& H_gicp,
                               double char_length_m,
                               double fitness_score,
                               double inlier_ratio,
                               double voxel_leaf_m,
                               const RiskLimitedConfig& cfg);

/**
 * @brief Evaluate directional MSE risk-limited admission for a 6-DoF relative loop constraint.
 *
 * Rotation/translation are converted to uniform meter^2 units via D_L = diag(L_c I_3, I_3) before
 * checking the minimum active eigenvalue and normalized trace gain.
 */
RiskEvaluationResult evaluateLoopRiskLimited(const Matrix6& P_prior,
                                             const Matrix6& R_meas,
                                             const Matrix6& B_bias,
                                             double char_length_m,
                                             const Eigen::Matrix<double, 6, 1>* weak_dir,
                                             const RiskLimitedConfig& cfg);

/**
 * @brief Build systematic plane bias ellipsoid B_plane (3x3 tangent [n_1, n_2, d]).
 */
Eigen::Matrix3d buildPlaneBiasEllipsoid(double plane_rmse_m,
                                        double span_m,
                                        bool is_floor,
                                        double floor_scale,
                                        const RiskLimitedConfig& cfg);

/**
 * @brief Evaluate directional MSE risk-limited admission for a 3-DoF plane observation.
 */
RiskEvaluationResult evaluatePlaneRiskLimited(const Matrix6& P_prior_pose,
                                              const Eigen::Matrix<double, 3, 6>& H_pose,
                                              const Eigen::Matrix3d& R_plane,
                                              const Eigen::Matrix3d& B_plane,
                                              double char_length_m,
                                              const RiskLimitedConfig& cfg);

} // namespace pgo

#endif // FAST_LIO_RISK_LIMITED_FUSION_HPP
