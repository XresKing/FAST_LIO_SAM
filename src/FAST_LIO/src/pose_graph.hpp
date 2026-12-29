#ifndef POSE_GRAPH_H_
#define POSE_GRAPH_H_

/***
 * This file is an extension of FAST-LIO2.
 * Developer: XresKing Howard <XresKing1109935337@outlook.com>
 * This file implements loop detection and pose graph optimization.
 */

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <gtsam/linear/NoiseModel.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

#include <common_lib.h>
#include "inertial_takeover.hpp"
#include "pgo_measurements.hpp"
#include "risk_limited_fusion.hpp"
#include "scan_context.hpp"
#include "spatial_corr_info.hpp"
#include "structural_priors.hpp"

#include <condition_variable>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <mutex>
#include <queue>
#include <set>
#include <thread>
#include <vector>
#include <fstream>

#include <gtsam/inference/Symbol.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/slam/PriorFactor.h>
#include <gtsam/navigation/AttitudeFactor.h>

struct KeyFrameData {
    std::size_t id = 0;
    std::size_t session_id = 0;
    std::size_t export_id = 0;
    std::size_t session_generation = 0;
    double stamp = 0.0;
    double cumulative_arc_len_m = 0.0;

    Eigen::Isometry3d odom_pose_lidar = Eigen::Isometry3d::Identity();
    pcl::PointCloud<pcl::PointXYZINormal>::Ptr cloud_lidar;

    bool degen_valid = false;
    std::uint64_t frontend_frame_id = 0;
    pgo::GeometrySnapshot geometry;
    pgo::IntervalCovariance interval;
    pgo::GravityObservation gravity;
    Eigen::Isometry3d imu_T_lidar = Eigen::Isometry3d::Identity();

    Eigen::Vector3d lambda_t = Eigen::Vector3d::Ones();
    Eigen::Vector3d lambda_r = Eigen::Vector3d::Ones();

    Eigen::Matrix3d V_t_lidar = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d V_r_lidar = Eigen::Matrix3d::Identity();
    Eigen::Vector3d e_z_lidar = Eigen::Vector3d::UnitZ();

    Eigen::Vector3d acc_filtered_lidar = Eigen::Vector3d(0.0, 0.0, 9.81);
    bool acc_steady = false;
    bool merge_into_latest = false;
    bool request_multi_frame_links = false;
    bool starvation_imu_fallback = false;
    pgo::KeyframeAction action = pgo::KeyframeAction::InsertNormal;
    bool in_degenerate_regime = false;
    bool quarantined = false;
    Eigen::Vector3d vel_odom = Eigen::Vector3d::Zero();
    Eigen::Vector3d safe_bg = Eigen::Vector3d::Zero();
    Eigen::Vector3d safe_ba = Eigen::Vector3d::Zero();
    Eigen::Vector3d gravity_odom = Eigen::Vector3d(0.0, 0.0, -9.81);
    std::vector<pgo::RawImuSample> raw_imu_interval;
    pgo::RawScanEntry raw_scan;
    pgo::ScanContextDescriptor scan_context;

    void reset(void)
    {
        id = 0;
        session_id = 0;
        export_id = 0;
        session_generation = 0;
        stamp = 0.0;
        cumulative_arc_len_m = 0.0;
        odom_pose_lidar = Eigen::Isometry3d::Identity();
        cloud_lidar.reset();

        degen_valid = false;
        frontend_frame_id = 0;
        geometry = pgo::GeometrySnapshot();
        interval = pgo::IntervalCovariance();
        gravity = pgo::GravityObservation();
        imu_T_lidar.setIdentity();
        lambda_t.setOnes();
        lambda_r.setOnes();
        V_t_lidar.setIdentity();
        V_r_lidar.setIdentity();
        e_z_lidar = Eigen::Vector3d::UnitZ();
        acc_filtered_lidar = Eigen::Vector3d(0.0, 0.0, 9.81);
        acc_steady = false;
        merge_into_latest = false;
        request_multi_frame_links = false;
        starvation_imu_fallback = false;
        action = pgo::KeyframeAction::InsertNormal;
        in_degenerate_regime = false;
        quarantined = false;
        vel_odom.setZero();
        safe_bg.setZero();
        safe_ba.setZero();
        gravity_odom = Eigen::Vector3d(0.0, 0.0, -9.81);
        raw_imu_interval.clear();
        raw_scan = pgo::RawScanEntry();
        scan_context = pgo::ScanContextDescriptor();
    }
};

struct PgoConfig {
    bool enabled                 = false;
    // Empty disables diagnostics. Mapper supplies a unique run directory.
    std::string diagnostics_directory;

    double keyframe_distance     = 1.0;
    double keyframe_angle_deg    = 10.0;
    double keyframe_max_interval = 2.0;
    double keyframe_voxel_leaf   = 0.4;
    
    bool enable_loop_factors     = false;
    int loop_min_index_gap       = 50;
    int loop_candidate_num       = 5;
    int loop_nms_index_gap       = 5;
    int loop_submap_half_width   = 10;
    double loop_min_time_gap     = 30.0;
    double loop_search_radius    = 15.0;
    double loop_min_travel_m     = 0.0;
    double loop_min_detour_ratio = 0.0;

    int icp_max_iterations       = 50;
    int icp_min_inliers          = 150;
    double icp_min_inlier_ratio  = 0.2;
    double icp_max_correspondence= 1.5;
    double icp_fitness_threshold = 0.25;
    double icp_fitness_voxel_ratio = 0.0;
    double gicp_voxel_leaf       = 0.3;

    double effectiveIcpFitnessThreshold() const
    {
        if(icp_fitness_voxel_ratio > 0.0)
        {
            const double leaf = std::max(0.05, gicp_voxel_leaf);
            const double r = icp_fitness_voxel_ratio * leaf;
            return r * r;
        }
        return icp_fitness_threshold;
    }
    bool enable_covisibility_factors = false;
    double covisibility_min_interval = 2.0;
    int covisibility_max_registrations = 1;
    int diagnostic_full_graph_interval = 50;
    int final_cov_export_stride = 1;

    bool publish_global_map      = true;
    double global_map_voxel_leaf = 0.1;
    bool enable_gravity_factors = false;
    bool enable_robust_odom = false;
    double gravity_factor_sigma_deg = 3.0;
    pgo::CovarianceConfig odom_covariance;
    double gravity_max_imu_age = 0.05;
    double gravity_max_acc_norm_error = 0.35;
    double gravity_max_acc_std = 0.25;
    double gravity_max_gyr_norm = 0.15;
    std::string gravity_model_mode = "legacy"; // "off" | "static" | "dynamic" | "legacy"
    double gravity_static_max_acc_err = 0.25;
    double gravity_static_max_acc_std = 0.15;
    double gravity_static_max_gyr_norm = 0.08;
    double gravity_static_max_speed_mps = 0.15;
    double gravity_static_max_lin_acc_mps2 = 0.30;
    double gravity_dynamic_max_comp_norm_err = 0.35;
    double gravity_dynamic_max_acc_std = 0.60;
    double gravity_dynamic_max_gyr_norm = 0.35;
    double gravity_dynamic_max_lin_acc_mps2 = 1.50;
    double gravity_dynamic_cosource_scale = 2.0;
    double gravity_dynamic_min_sigma_deg = 4.5;
    bool enable_mu_gravity_gating = false;
    double gravity_mu_thresh = 1.0;
    double gravity_mu_hard_cutoff = 0.0;
    double gravity_att_deadzone_deg = 1.8;
    int gravity_drift_confirm_frames = 3;
    bool enable_prior_arbitration = false;
    double gravity_arbitration_struct_sigma_scale = 2.0;
    int gravity_arbitration_min_plane_tracks = 2;
    double gravity_arbitration_strong_drift_ratio = 2.0;
    double gravity_arb_max_struct_norm_res = 0.8;
    double gravity_arb_deadzone_lo_deg = 1.2;
    double gravity_arb_deadzone_hi_deg = 3.0;
    double gravity_arb_ema_alpha = 0.5;
    double gravity_arb_min_chain_span_m = 4.0;
    int gravity_arb_min_consistent_frames = 3;
    double gravity_arb_max_bridge_norm_res = 1.0;
    int gravity_arb_loop_window_kfs = 20;
    int gravity_arb_max_latch_kfs = 50;
    double gravity_huber_k_base = 1.345;
    double gravity_huber_k_drift = 1.345;
    bool enable_bidirectional_plane_downweight = false;
    bool enable_legacy_u_struct_cap = false;
    double plane_arb_gain = 1.0;
    double plane_arb_max_sigma_scale = 3.0;
    double plane_gravity_max_acc_err = 0.8;
    double plane_gravity_max_acc_std = 0.8;
    double plane_gravity_max_gyr_norm = 0.5;
    int gravity_consensus_frames = 1;
    double gravity_consensus_max_spread_deg = 1.5;
    double gravity_max_att_res_deg = 0.0;
    double gravity_arb_max_gap_sec = 3.0;
    double gravity_arb_ema_tau_sec = 2.0;
    double gravity_arb_max_latch_sec = 15.0;
    int gravity_min_keyframe_gap = 0;
    double gravity_min_arc_gap_m = 0.0;
    // M2: S^2 tangent-space body-tilt + world-reference bias-decoupled gravity factor
    bool gravity_bias_decouple_en = false;
    double gravity_bias_prior_sigma_deg = 2.0;
    double gravity_decoupled_min_sigma_deg = 0.5;
    double gravity_decoupled_chi2_gate = 25.0;
    bool enable_entry_exit_bridge = false;
    bool log_loop_candidates_when_disabled = false;
    bool deterministic_loop_mode = false;
    bool ikdtree_sync_rebuild_en = false;
    bool native_fidelity_bypass_en = true;
    // v0.7.3 (N14): true stateful fidelity bypass enter/exit controls.
    int bypass_exit_window_kfs = 10;
    double bypass_exit_trans_tol_m = 0.005;
    double bypass_exit_rot_tol_deg = 0.15;
    double bypass_identity_snap_trans_m = 0.002;
    double bypass_identity_snap_rot_deg = 0.05;
    // v0.7.3 (N17): directional MSE risk-limited fusion & loop rollback.
    pgo::RiskLimitedConfig risk_limited;

    bool enable_mu_loop_covariance = false;
    double loop_mu_min_thresh = 0.02;
    double loop_cauchy_kernel_c = 0.5;
    double loop_sigma_min = 0.05;
    double loop_sigma_max = 1.0;
    double loop_rot_sigma_max = 0.20;
    bool enable_adjoint_loop_covariance = true;
    bool use_correlated_chain_cov = true;
    double loop_cosource_sigma_scale = 1.0;
    double loop_fitness_var_divisor = 1.0;
    bool loop_use_macro_patch_divisor = false;
    bool loop_use_equal_solid_angle_patch = true;
    pgo::SpatialCorrInfoConfig spatial_info;
    bool loop_enable_consistency_gate = false;
    double loop_max_chi2 = 25.0;
    double loop_min_norm_eig_ratio = 0.0;
    double loop_min_info_gain = 0.0;
    int loop_cooldown_kfs = 0;
    bool enable_scan_context_loop = false;
    double scan_context_dist_thresh = 0.35;

    double cross_session_stitch_cooldown_sec = 0.0;
    int cross_session_max_attempts = 0;
    pgo::TakeoverConfig takeover;
    pgo::StructuralPriorConfig structural;
};

struct LoopConstraint {
    std::size_t source_id = 0;
    std::size_t target_id = 0;
    Eigen::Isometry3d relative_pose = Eigen::Isometry3d::Identity();
    double fitness_score = std::numeric_limits<double>::infinity();
    int inlier_count = 0;
    int macro_patch_count = 0;
    double macro_patch_divisor_used = 1.0;
    double inlier_ratio = 0.0;
    bool converged = false;
    bool verified = false;
    std::string rejection_reason = "not_attempted";
    Eigen::Isometry3d initial_relative_pose = Eigen::Isometry3d::Identity();
    std::size_t source_points = 0;
    std::size_t target_points = 0;
    double registration_ms = 0.0;
    pgo::Matrix6 hessian = pgo::Matrix6::Zero();
    bool hessian_valid = false;
    double mu_loop_min = 0.0;
    double char_length_m = 10.0;
    double norm_eig_ratio = 0.0;
    double loop_nis = 0.0;
    double loop_info_gain = 0.0;
};

struct FrozenSession
{
    std::size_t session_id = 0;
    Eigen::Isometry3d world_from_session = Eigen::Isometry3d::Identity();
    bool gravity_reference_initialized = false;
    gtsam::Unit3 gravity_reference_map = gtsam::Unit3(0.0, 0.0, -1.0);
    std::vector<KeyFrameData> keyframes;
    gtsam::NonlinearFactorGraph graph;
    gtsam::Values estimates;
};

struct ArchivedSessionSnapshot {
    Eigen::Isometry3d world_from_session = Eigen::Isometry3d::Identity();
    std::vector<pcl::PointCloud<PointType>::ConstPtr> clouds;
    std::vector<Eigen::Isometry3d> poses;
};

struct PgoSnapshot {
    std::size_t version = 0;
    double latest_kf_stamp = 0.0;
    Eigen::Isometry3d map_to_odom = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d world_from_session = Eigen::Isometry3d::Identity();
    std::vector<KeyFrameData> keyframes;
    std::vector<Eigen::Isometry3d> optimized_poses;
    std::vector<LoopConstraint> loop_constraints;
    std::vector<ArchivedSessionSnapshot> archived_sessions;
};

class PgoBackend 
{
public:
    explicit PgoBackend(const PgoConfig& config);
    ~PgoBackend();

    void start();
    void stop();
    bool enqueueKeyframe(KeyFrameData keyframe);
    bool getFrameResult(std::uint64_t frame_id, bool& accepted) const;

    bool getMapToOdom(Eigen::Isometry3d& map_to_odom) const;
    bool getMapToOdomMeta(Eigen::Isometry3d& map_to_odom,
                          std::size_t& version_out,
                          double& latest_kf_stamp_out) const;
    bool getSnapShot(PgoSnapshot& snapshot) const;
    std::vector<Eigen::Isometry3d> getOptimizedPoses() const;
    std::vector<KeyFrameData> getKeyframesSnapshot() const;
    std::vector<LoopConstraint> getLoopConstraints() const;
    std::size_t getGraphVersion() const {return graph_version_.load(std::memory_order_acquire);};
    struct OdomNisSummary
    {
        std::size_t count = 0;
        double mean = 0.0;
        double p90 = 0.0;
        double in99_ratio = 0.0;
    };

    OdomNisSummary computeOdomNisSummary(std::size_t window_size = 0) const;
    bool getLatestMarginalCovariance(pgo::Matrix6& covariance_out) const;
    bool getBlindFlightState(Eigen::Isometry3d& map_T_lidar_out,
                             Eigen::Vector3d& vel_map_out,
                             Eigen::Matrix3d& pos_cov_map_out) const;
    bool popPendingReset(pgo::FrontendResetCommand& command_out);
    void acknowledgeFrontendReset(std::size_t session_id);
    std::size_t currentSessionId() const;
    std::size_t archivedSessionCount() const;
    std::uint64_t gicpCallCount() const { return gicp_call_count_.load(std::memory_order_relaxed); }
    std::uint64_t droppedLoopJobs() const { return dropped_loop_jobs_.load(std::memory_order_relaxed); }
    std::size_t nonOdomInterventions() const { std::lock_guard<std::mutex> lock(graph_mutex_); return non_odom_interventions_; }
    enum class FidelityBypassMode : int
    {
        NativeBypass = 0,
        Enhanced = 1,
        RigidFrozenBypass = 2
    };
    FidelityBypassMode fidelityBypassMode() const { std::lock_guard<std::mutex> lock(graph_mutex_); return fidelity_mode_; }
    std::size_t fidelityEnterCount() const { std::lock_guard<std::mutex> lock(graph_mutex_); return fidelity_enter_count_; }
    std::size_t fidelityExitCount() const { std::lock_guard<std::mutex> lock(graph_mutex_); return fidelity_exit_count_; }
    std::size_t loopRejectedRiskCount() const { std::lock_guard<std::mutex> lock(graph_mutex_); return loop_rejected_risk_; }
    std::size_t loopRolledBackCount() const { std::lock_guard<std::mutex> lock(graph_mutex_); return loop_rolled_back_count_; }
    // Test/diagnostic hook: inject a verified loop constraint directly into the pending graph batch.
    void applyLoopConstraintForTest(const KeyFrameData& current_kf, const LoopConstraint& loop_constraint);
    bool tryCrossSessionStitch(std::size_t archived_idx,
                               std::size_t kf_a_idx,
                               std::size_t kf_b_idx,
                               const Eigen::Isometry3d& initial_a_from_b,
                               std::vector<Eigen::Isometry3d>* stitched_session_b_poses = nullptr,
                               bool merge_into_active_session = false);

private:
    struct SourceRegCache;
    struct TargetSubmapCache;
    struct LoopFrameSnapshot
    {
        std::size_t id = 0;
        double stamp = 0.0;
        double cumulative_arc_len_m = 0.0;
        Eigen::Isometry3d odom_pose_lidar = Eigen::Isometry3d::Identity();
        Eigen::Isometry3d map_pose_lidar = Eigen::Isometry3d::Identity();
        pcl::PointCloud<PointType>::Ptr cloud_lidar;
        pgo::ScanContextDescriptor scan_context;
    };
    struct SparseCandidateWindow
    {
        std::size_t target_local_idx = 0;
        std::size_t begin_local = 0;
        std::size_t end_local = 0;
    };
    struct LoopSearchJob
    {
        std::size_t session_generation = 0;
        KeyFrameData current;
        std::vector<LoopFrameSnapshot> frames;
        std::vector<std::size_t> candidate_indices;
        std::vector<SparseCandidateWindow> candidate_windows;
        Eigen::Isometry3d map_to_odom = Eigen::Isometry3d::Identity();
    };
    struct CompletedLoopBatch
    {
        std::size_t session_generation = 0;
        KeyFrameData current;
        std::vector<LoopConstraint> attempted_loops;
        bool has_verified_loop = false;
        LoopConstraint best_constraint;
    };

    void workerLoop();
    void loopWorkerLoop();
    void executeLoopSearchJob(LoopSearchJob job, TargetSubmapCache* target_cache = nullptr);
    void enqueueLoopSearchJob(const KeyFrameData& current_kf, std::vector<std::size_t> candidate_indices);
    bool drainCompletedLoopBatches(std::size_t* candidate_attempts_out = nullptr);
    void applyVerifiedLoopConstraint(const KeyFrameData& current_kf, const LoopConstraint& verified_loop);
    bool processKeyframe(KeyFrameData keyframe);
    void addOdomFactor(const KeyFrameData& previous, const KeyFrameData& current);
    std::vector<std::size_t> detectLoopCandidates(const KeyFrameData& current) const;
    std::vector<std::size_t> detectLoopCandidatesInFrames(
        const KeyFrameData& current,
        const std::vector<LoopFrameSnapshot>& frames,
        const Eigen::Isometry3d& map_to_odom) const;
    pcl::PointCloud<pcl::PointXYZINormal>::Ptr buildCandidatesSubmapInFrames(
        const std::vector<LoopFrameSnapshot>& frames,
        std::size_t candidate_index,
        std::size_t window_begin = 0,
        std::size_t window_end = 0,
        double voxel_leaf_override = -1.0) const;
    bool verifyLoopByRegistration(const KeyFrameData& current, std::size_t candidate_index, LoopConstraint& constraint, bool frontend_seed = false) const;
    bool verifyLoopInFrames(
        const KeyFrameData& current,
        const std::vector<LoopFrameSnapshot>& frames,
        const Eigen::Isometry3d& map_to_odom,
        std::size_t candidate_index,
        LoopConstraint& constraint,
        const SourceRegCache* source_cache = nullptr,
        std::size_t window_begin = 0,
        std::size_t window_end = 0,
        TargetSubmapCache* target_cache = nullptr) const;
    // gtsam::noiseModel::Diagonal::shared_ptr calculateDynamicNoiseModel(const LoopConstraint& constraint) const;
    void updateIsam();
    void updateFidelityBypassState(bool step_added_non_odom);
    void updateMapToOdomCorrection();
    void publishReadState();
    void attemptQuarantineExitRecovery(KeyFrameData& exit_kf, const gtsam::Symbol& exit_symbol);
    bool tryCrossSessionStitchLocked(std::size_t archived_idx,
                                     std::size_t kf_a_idx,
                                     std::size_t kf_b_idx,
                                     const Eigen::Isometry3d& initial_a_from_b,
                                     std::vector<Eigen::Isometry3d>* stitched_session_b_poses,
                                     bool merge_into_active_session);
    bool tryAutoCrossSessionLoop(std::size_t current_kf_idx);
    bool verifyRobustSubmapRegistration(const pcl::PointCloud<PointType>::ConstPtr& source_cloud,
                                        const pcl::PointCloud<PointType>::ConstPtr& target_submap,
                                        const Eigen::Isometry3d& initial_target_from_source,
                                        Eigen::Isometry3d& out_target_from_source,
                                        double& out_fitness) const;
    pcl::PointCloud<PointType>::Ptr buildCleanRecoverySubmap(std::size_t max_frames,
                                                             Eigen::Isometry3d* out_anchor_pose = nullptr,
                                                             std::size_t* out_anchor_id = nullptr) const;
    void initializeDiagnostics();
    void writeOptimizationDiagnostics(std::size_t candidate_count);
    void writePoseHistory();
    void writeLoopDiagnostic(const KeyFrameData& current, const LoopConstraint& loop,
                             bool selected);
    void writeFactorDiagnostic(const char* type, std::size_t from, std::size_t to,
                               const Eigen::Isometry3d& measurement,
                               const pgo::Matrix6& covariance, const char* noise_status = "configured");
    void writeResidualDiagnostics(const gtsam::NonlinearFactorGraph& factors,
                                  const gtsam::Values& values, const char* phase,
                                  std::size_t offset = 0);
    OdomNisSummary computeOdomNisSummaryLocked(std::size_t window_size = 0) const;

private:
    PgoConfig config_;
    std::thread worker_thread_;
    std::atomic<bool> running_{false};
    bool finalized_ = false;
    std::thread loop_worker_thread_;
    std::atomic<bool> loop_running_{false};
    mutable std::mutex loop_mutex_;
    std::condition_variable loop_cv_;
    std::deque<LoopSearchJob> pending_loop_jobs_;
    std::vector<CompletedLoopBatch> completed_loop_batches_;
    mutable std::atomic<std::uint64_t> gicp_call_count_{0};
    std::atomic<std::uint64_t> dropped_loop_jobs_{0};
    std::atomic<std::size_t> next_keyframe_id_{0};
    std::atomic<std::size_t> next_export_id_{0};
    std::atomic<std::size_t> session_generation_{0};
    std::atomic<bool> frontend_reset_pending_{false};

    std::queue<KeyFrameData> keyframe_queue_;
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    mutable std::mutex result_mutex_;
    std::uint64_t completed_frame_id_ = 0;
    bool completed_frame_accepted_ = false;
    bool has_frame_result_ = false;
    std::shared_ptr<const PgoSnapshot> published_snapshot_;
    bool published_has_covariance_ = false;
    pgo::Matrix6 published_covariance_ = pgo::Matrix6::Zero();
    bool published_blind_ = false;
    Eigen::Isometry3d published_blind_pose_ = Eigen::Isometry3d::Identity();
    Eigen::Vector3d published_blind_velocity_ = Eigen::Vector3d::Zero();
    Eigen::Matrix3d published_blind_covariance_ = Eigen::Matrix3d::Zero();
    double last_covisibility_stamp_ = -1e9;

    mutable std::mutex graph_mutex_;
    struct OdomEdgeRecord
    {
        std::size_t prev_id = 0;
        std::size_t curr_id = 0;
        gtsam::Pose3 meas_rel = gtsam::Pose3::identity();
        pgo::Matrix6 cov = pgo::Matrix6::Identity();
    };

    std::vector<OdomEdgeRecord> odom_edges_;
    std::vector<KeyFrameData> keyframes_;
    std::vector<LoopConstraint> loop_constraints_;
    Eigen::Isometry3d map_to_odom_ = Eigen::Isometry3d::Identity();
    
    std::atomic<std::size_t> graph_version_{0};

    gtsam::ISAM2 isam_;
    gtsam::NonlinearFactorGraph graph_;
    gtsam::Values initial_estimates_;
    gtsam::Values optimized_estimates_;
    bool gravity_reference_initialized_ = false;
    gtsam::Unit3 gravity_reference_map_ = gtsam::Unit3(0.0, 0.0, 1.0);
    std::vector<Eigen::Vector3d> gravity_consensus_buffer_;
    // M2 bias-decoupled gravity calibration state (key: Symbol('g', current_session_id_))
    bool gravity_bias_node_inserted_ = false;
    Eigen::Vector3d gravity_nominal_down_lidar_ = Eigen::Vector3d(0.0, 0.0, -1.0);
    Eigen::Matrix<double, 3, 2> gravity_body_basis_ = Eigen::Matrix<double, 3, 2>::Zero();
    Eigen::Matrix<double, 3, 2> gravity_world_basis_ = Eigen::Matrix<double, 3, 2>::Zero();
    Eigen::Matrix3d gravity_init_R_wl_ = Eigen::Matrix3d::Identity();
    double gravity_init_arc_len_m_ = 0.0;
    std::vector<Eigen::Vector3d> gravity_body_consensus_buffer_;
    int gravity_drift_streak_ = 0;
    bool gravity_drift_active_ = false;
    int gravity_drift_latch_kfs_ = 0;
    double last_valid_gravity_stamp_ = -1.0;
    double gravity_drift_latch_start_stamp_ = -1.0;
    std::size_t non_odom_interventions_ = 0;
    std::size_t loop_rejected_low_mu_ = 0;
    std::size_t loop_rejected_consistency_ = 0;
    std::size_t loop_rejected_degenerate_ = 0;
    std::size_t loop_rejected_risk_ = 0;
    std::size_t loop_rolled_back_count_ = 0;
    std::size_t active_gravity_count_ = 0;
    FidelityBypassMode fidelity_mode_ = FidelityBypassMode::NativeBypass;
    Eigen::Isometry3d frozen_map_to_odom_ = Eigen::Isometry3d::Identity();
    int nominal_idle_streak_kfs_ = 0;
    std::size_t fidelity_enter_count_ = 0;
    std::size_t fidelity_exit_count_ = 0;
    struct PendingLoopFactorSlot
    {
        std::size_t loop_constraint_idx = 0;
        std::size_t graph_index = 0;
        std::size_t source_id = 0;
        std::size_t target_id = 0;
    };
    struct ActiveLoopRecord
    {
        gtsam::FactorIndex isam_factor_idx = 0;
        std::size_t source_id = 0;
        std::size_t target_id = 0;
    };
    std::vector<PendingLoopFactorSlot> pending_loop_factor_slots_;
    std::vector<ActiveLoopRecord> active_loop_factors_;
    struct PreUpdateNisSample { double nis = 0.0; int dof = 0; };
    std::vector<PreUpdateNisSample> pre_nis_loop_;
    std::vector<PreUpdateNisSample> pre_nis_loop_all_;
    std::vector<PreUpdateNisSample> pre_nis_loop_rejected_;
    std::vector<PreUpdateNisSample> pre_nis_grav_;
    int struct_consistent_streak_ = 0;
    bool has_last_loop_kf_ = false;
    std::size_t last_loop_kf_id_ = 0;
    bool has_last_gravity_kf_ = false;
    std::size_t last_gravity_kf_id_ = 0;
    double last_gravity_arc_len_m_ = 0.0;
    double gravity_att_res_ema_deg_ = 0.0;
    double gravity_drift_score_ = 0.0;
    bool has_latest_marginal_cov_ = false;
    pgo::Matrix6 latest_marginal_cov_ = pgo::Matrix6::Zero();
    bool has_active_entry_anchor_ = false;
    std::size_t active_entry_anchor_id_ = 0;
    bool in_blind_flight_ = false;
    std::set<std::size_t> nav_augmented_ids_;
    Eigen::Isometry3d latest_blind_pose_map_ = Eigen::Isometry3d::Identity();
    Eigen::Vector3d latest_blind_vel_map_ = Eigen::Vector3d::Zero();
    Eigen::Matrix3d blind_pos_cov_map_ = Eigen::Matrix3d::Zero();
    std::size_t current_session_id_ = 0;
    std::size_t next_session_id_ = 1;
    Eigen::Isometry3d current_world_from_session_ = Eigen::Isometry3d::Identity();
    double last_cross_stitch_attempt_stamp_ = -1e9;
    int cross_stitch_attempts_ = 0;
    std::vector<FrozenSession> archived_sessions_;
    bool has_pending_reset_ = false;
    pgo::FrontendResetCommand pending_reset_;
    int recovery_healthy_count_ = 0;
    std::ofstream keyframe_log_, pose_history_log_, batch_log_, factor_log_;
    std::ofstream loop_log_, gravity_log_, residual_log_;
    std::atomic<bool> loop_log_enabled_{false};
    std::size_t last_pose_history_batch_ = 0;
    pgo::StructuralPriorManager structural_priors_;
    gtsam::FactorIndices pending_remove_factor_indices_;
    std::vector<pgo::StructuralStepReport::PendingSmartFactorSlot> pending_smart_factor_slots_;
    double arc_len_m_ = 0.0;
    std::vector<double> pgo_kf_total_ms_;
    std::vector<double> pgo_structural_ms_;
    std::vector<double> pgo_isam_ms_;
    std::vector<double> loop_job_ms_;
    double stop_cov_export_ms_ = 0.0;
    double stop_total_ms_ = 0.0;
};


#endif // POSE_GRAPH_H_
