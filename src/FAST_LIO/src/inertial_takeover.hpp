#ifndef FAST_LIO_INERTIAL_TAKEOVER_HPP
#define FAST_LIO_INERTIAL_TAKEOVER_HPP

#include "dynamic_keyframe.hpp"
#include "pgo_measurements.hpp"
#include <common_lib.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/navigation/NavState.h>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

namespace pgo
{

struct RawImuSample
{
    double stamp = 0.0;
    // Scaled to m/s^2 in IMU sensor frame, BEFORE bias subtraction
    Eigen::Vector3d acc = Eigen::Vector3d::Zero();
    // Angular velocity in rad/s in IMU sensor frame, BEFORE bias subtraction
    Eigen::Vector3d gyr = Eigen::Vector3d::Zero();
};

struct RawScanEntry
{
    double beg_stamp = 0.0;
    double end_stamp = 0.0;
    std::uint64_t frame_id = 0;
    pcl::PointCloud<PointType>::Ptr raw_cloud;
};

class RawSensorWindow
{
public:
    explicit RawSensorWindow(double max_imu_window_sec = 60.0,
                             double max_scan_window_sec = 2.5)
        : max_imu_window_sec_(max_imu_window_sec),
          max_scan_window_sec_(max_scan_window_sec) {}

    void clear();
    void pushImu(const RawImuSample& sample);
    void pushScan(const RawScanEntry& scan);

    std::vector<RawImuSample> extractImu(double t_start, double t_end) const;
    bool findScan(std::uint64_t frame_id, RawScanEntry& out) const;
    std::size_t imuSize() const;
    std::size_t scanSize() const;

private:
    double max_imu_window_sec_ = 60.0;
    double max_scan_window_sec_ = 2.5;
    mutable std::mutex mutex_;
    std::deque<RawImuSample> imu_buf_;
    std::deque<RawScanEntry> scan_buf_;
};

struct TakeoverConfig
{
    bool enabled = false;
    int min_healthy_matches = 15;
    double lambda_thresh_trans = 0.02;
    double lambda_thresh_rot = 0.02;
    double vel_prior_sigma = 0.10;  // m/s
    double acc_cov = 0.1;
    double gyr_cov = 0.1;
    double b_acc_cov = 0.0001;
    double b_gyr_cov = 0.0001;
    double integration_cov = 1e-4;
    double pose_nis_floor_rot = 2.5e-5;
    double pose_nis_floor_trans = 1e-3;
    int recovery_healthy_streak = 3;
    // M4 & M5 recovery parameters
    double convergence_radius_m = 2.5; // R_conv for 3*sigma_d < R_conv
    double exit_lambda_thresh = 0.03;  // Normal-matrix min eigenvalue for clean exit scan
    double cauchy_kernel_c = 0.5;      // Cauchy robust kernel width for Branch A
    int recovery_submap_keyframes = 12;
    // M3/M4 mu-driven subspace & starvation early warning
    bool use_mu_subspace = false;
    double mu_thresh = 0.30;
    bool enable_mu_starvation_guard = false;
    double mu_starvation_thresh = 0.25;
    int mu_starvation_max_matches = 60;
    int exit_min_points = 30;
    double max_reset_defer_sec = 0.5;
    int post_reset_warmup_scans = 0;
};

enum class RecoveryBranch
{
    None,
    BranchAHotReset,
    BranchBNewSession
};

struct FrontendResetCommand
{
    RecoveryBranch branch = RecoveryBranch::None;
    std::size_t session_id = 0;
    double stamp = 0.0;
    Eigen::Isometry3d map_T_lidar = Eigen::Isometry3d::Identity();
    Eigen::Vector3d vel_map = Eigen::Vector3d::Zero();
    Eigen::Vector3d safe_bg = Eigen::Vector3d::Zero();
    Eigen::Vector3d safe_ba = Eigen::Vector3d::Zero();
    Eigen::Vector3d gravity_map = Eigen::Vector3d(0.0, 0.0, -9.81);
    pcl::PointCloud<PointType>::Ptr clean_map_points;
};

struct SubspaceNisResult
{
    bool triggered = false;
    int dof = 0;
    double gamma_subspace = 0.0;
    double chi2_threshold = 0.0;
    double gamma_full6 = 0.0;
    bool match_collapsed = false;
    bool mu_starved = false;
    double mu_min = 1.0;
};

// Debounce statistical alarms; actual loss of matches remains immediate.
class QuarantineEvidence
{
public:
    bool observe(bool anomaly, bool match_collapsed)
    {
        consecutive_ = anomaly ? consecutive_ + 1 : 0;
        return match_collapsed || consecutive_ >= 3;
    }
    void reset()
    {
        consecutive_ = 0;
    }
    static bool anchorExpired(double stamp, double anchor_stamp)
    {
        return stamp < anchor_stamp || stamp - anchor_stamp > 1.0;
    }
private:
    int consecutive_ = 0;
};

// 99% chi-square critical values for dof m = 1..6.
double chiSquare99Threshold(int dof);

// Build GTSAM PreintegrationCombinedParams with body = LiDAR and sensor = IMU.
boost::shared_ptr<gtsam::PreintegrationCombinedParams> makeLidarPreintegrationParams(
    const Eigen::Vector3d& gravity_world,
    const Eigen::Isometry3d& imu_T_lidar,
    const TakeoverConfig& config);

// Integrate raw IMU samples over [t0, t1] into a GTSAM PreintegratedCombinedMeasurements.
gtsam::PreintegratedCombinedMeasurements integrateImuInterval(
    const std::vector<RawImuSample>& samples,
    double t0,
    double t1,
    const boost::shared_ptr<gtsam::PreintegrationCombinedParams>& params,
    const gtsam::imuBias::ConstantBias& safe_bias);

bool hasCompleteImuInterval(const std::vector<RawImuSample>& samples,
                            double t0,
                            double t1);

// Exact m-DOF Subspace NIS chi-square test (+ full-6D & match-collapse guard).
SubspaceNisResult evaluateSubspaceNis(
    const Eigen::Isometry3d& delta_imu_lidar,
    const Matrix6& sigma_imu_lidar,
    const Eigen::Isometry3d& delta_frontend_lidar,
    const GeometrySnapshot& geometry,
    int effective_matches,
    const TakeoverConfig& config);

// Clean intra-scan re-undistortion (slam.md Section 7.2 Eq. 292) using backend blind-flight
// end state (world_T_lidar_end, vel_world_end) and frozen safe IMU biases.
pcl::PointCloud<PointType>::Ptr deskewScanWithSafeBias(
    const RawScanEntry& raw_scan,
    const std::vector<RawImuSample>& imu_samples,
    const Eigen::Isometry3d& world_T_lidar_end,
    const Eigen::Vector3d& vel_world_end,
    const Eigen::Vector3d& gravity_world,
    const Eigen::Isometry3d& imu_T_lidar,
    const Eigen::Vector3d& safe_bg,
    const Eigen::Vector3d& safe_ba);

// Check whether a clean re-deskewed scan has non-degenerate 3D structure (lambda_min >= thresh).
bool checkCleanCloudGeometryHealthy(const pcl::PointCloud<PointType>& cloud,
                                    double lambda_thresh,
                                    int min_points,
                                    double& out_lambda_min);

// Compute 1-sigma position std along weak axis (or worst-case max axis if unaligned).
double computeWeakAxisSigma(const Eigen::Matrix3d& pos_cov_map,
                            const Eigen::Vector3d& weak_axis_map,
                            bool has_weak_axis);

} // namespace pgo

#endif // FAST_LIO_INERTIAL_TAKEOVER_HPP
