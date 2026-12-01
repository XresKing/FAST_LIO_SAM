#ifndef FAST_LIO_DYNAMIC_KEYFRAME_HPP
#define FAST_LIO_DYNAMIC_KEYFRAME_HPP

#include "pgo_measurements.hpp"
#include "subspace_projection.hpp"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdint>

namespace pgo
{

struct DynamicKeyframeConfig
{
    bool enabled = false;
    // Noise-independent geometric displacement; information scores use the Hessian separately.
    double info_distance_thresh = 0.45;
    double reference_point_count = 300.0;
    double max_time_interval = 2.0;
    double min_time_interval = 0.3;
    double max_euclid_distance = 5.0;
    double max_odom_cov_trace = 0.50;
    double high_leverage_aux_info_thresh = 0.15;
    double soft_alpha_trans = 0.02;
    double soft_alpha_rot = 0.02;
    double soft_cut_ratio = 0.1;
    // Keyframe registration scale variance (m^2), e.g. (0.05m)^2 = 0.0025
    double laser_point_cov = 0.001;

    // 2.2 Differential entropy gating thresholds (nats)
    double entropy_low_thresh = 0.15;
    double entropy_high_thresh = 3.50;
    double merge_cooldown_sec = 0.50;

    // 2.3 Degeneracy gradient anchor thresholds
    double lambda_degen_thresh = 0.02;
    double lambda_degen_thresh_trans = 0.0; // >0 uses decoupled trans/rot normalization
    double lambda_degen_thresh_rot = 0.0;
    double grad_enter_thresh = 0.15; // Triggers when d(lambda_min)/dt <= -grad_enter_thresh
    double grad_exit_thresh = 0.15;  // Triggers when d(lambda_min)/dt >= +grad_exit_thresh
    double anchor_cooldown_sec = 0.25;

    // 2.4 Point-density normalization & mu-driven regime gating
    bool normalize_by_effective_points = false;
    bool use_mu_regime = false;
    double mu_degen_thresh = 0.30;
    double mu_grad_enter_thresh = 1.0;
    double mu_grad_exit_thresh = 1.0;
};

struct SafeImuBiasSnapshot
{
    bool valid = false;
    double stamp = 0.0;
    std::uint64_t frame_id = 0;
    Eigen::Vector3d bg = Eigen::Vector3d::Zero();
    Eigen::Vector3d ba = Eigen::Vector3d::Zero();
};

enum class KeyframeAction
{
    Skip,
    MergeToLatest,      // Delta H < theta_low: merge cloud into latest keyframe, no new node
    InsertNormal,       // Normal keyframe node + BetweenFactor
    InsertHighLeverage, // Delta H > theta_high: node + multi-frame skip-edge registration
    InsertEntryAnchor,  // Pre-degeneracy anchor + freeze safe bias
    InsertExitAnchor    // Post-degeneracy recovery anchor + multi-frame registration
};

struct DynamicKeyframeDecision
{
    KeyframeAction action = KeyframeAction::Skip;
    double info_distance = 0.0;
    double delta_entropy = 0.0;
    double lambda_min = 0.0;
    double lambda_min_rate = 0.0;
    bool high_leverage_links = false;
};

// Inverse of imuToLidarJacobian: maps right-local LiDAR Pose3 tangent [omega_L, v_L]
// to IMU local perturbation [dp_I, dtheta_I].
Matrix6 lidarToImuJacobian(const Eigen::Isometry3d& imu_T_lidar);

// SE(3) logarithmic map returning right-local tangent [omega, v] matching GTSAM Pose3::Logmap.
Eigen::Matrix<double, 6, 1> se3Log(const Eigen::Isometry3d& relative_pose);

// SE(3) Adjoint matrix in [rotation, translation] order matching GTSAM Pose3::AdjointMap.
Matrix6 se3Adjoint(const Eigen::Isometry3d& pose);

// Compute soft-projected effective Hessian in LiDAR right-local tangent [omega_L, v_L].
// Normalized by reference_point_count so units are m^2 per unit tangent squared.
Matrix6 computeEffectiveLidarMetric(const GeometrySnapshot& geometry,
                                    const DynamicKeyframeConfig& config);

// Compute Matrix Determinant Lemma differential entropy reduction:
// 0.5 * ln det(I + Omega_new^{1/2} * Sigma_pred * Omega_new^{1/2}).
double computeDifferentialEntropyGain(const Matrix6& omega_new_lidar,
                                      const Matrix6& sigma_local_lidar,
                                      const Eigen::Isometry3d& delta_lidar,
                                      const Matrix6& step_odom_cov);

class DynamicKeyframeGate
{
public:
    DynamicKeyframeConfig config;

    void reset();

    // Update per-scan degeneracy gradient state and snapshot safe IMU biases when healthy.
    void updateScanMetrics(const GeometrySnapshot& geometry,
                           const Eigen::Vector3d& bg,
                           const Eigen::Vector3d& ba,
                           double& out_lambda_min,
                           double& out_lambda_rate);

    DynamicKeyframeDecision evaluate(bool has_last_keyframe,
                                     const Eigen::Isometry3d& last_pose_lidar,
                                     double last_stamp,
                                     const Eigen::Isometry3d& current_pose_lidar,
                                     double current_stamp,
                                     const GeometrySnapshot& geometry,
                                     const Matrix6& sigma_graph_latest,
                                     bool has_sigma_graph,
                                     const Matrix6& step_odom_cov,
                                     const Eigen::Vector3d& current_bg,
                                     const Eigen::Vector3d& current_ba);

    void notifyAcceptedNode(double stamp, KeyframeAction action);

    const SafeImuBiasSnapshot& safeBias() const { return safe_bias_; }
    bool inDegenerateRegime() const { return in_degenerate_regime_; }

private:
    bool has_prev_scan_ = false;
    double prev_scan_stamp_ = 0.0;
    double prev_lambda_min_ = 1.0;
    double latest_lambda_min_ = 1.0;
    double latest_lambda_rate_ = 0.0;
    bool in_degenerate_regime_ = false;
    double last_anchor_stamp_ = -1e9;
    double last_merge_stamp_ = -1e9;
    bool pending_aux_density_ = false;
    SafeImuBiasSnapshot safe_bias_;
};

} // namespace pgo

#endif // FAST_LIO_DYNAMIC_KEYFRAME_HPP
