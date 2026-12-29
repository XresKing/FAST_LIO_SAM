#ifndef FAST_LIO_STRUCTURAL_PRIORS_HPP
#define FAST_LIO_STRUCTURAL_PRIORS_HPP

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <gtsam/base/Matrix.h>
#include <gtsam/base/Vector.h>
#include <gtsam/geometry/OrientedPlane3.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Key.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/OrientedPlane3Factor.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "pgo_measurements.hpp"
#include "plane_covariance.hpp"
#include "plane_registration.hpp"
#include "relative_plane_factor.hpp"
#include "risk_limited_fusion.hpp"

namespace pgo
{

enum class PlaneThinningPolicy
{
    RecentOnly_A,
    UniformTime_B,
    ArcLength_C,
    FullInfoGain_D,
    WeakSubspaceInfo_E
};

PlaneThinningPolicy parsePlaneThinningPolicy(const std::string& name);
const char* planeThinningPolicyName(PlaneThinningPolicy policy) noexcept;

struct StructuralPriorConfig
{
    std::string structural_backend_mode = "gauge_free"; // "gauge_free" | "legacy_anchored"
    int max_active_plane_tracks = 16;
    int max_obs_per_track = 10;
    int max_sealed_track_poses = 8;
    double plane_cov_range_sigma_m = 0.02;
    double plane_cov_bearing_sigma_deg = 0.15;
    double reg_length_scale_m = 5.0;
    double reg_min_norm_eigenvalue = 0.5;
    double reg_max_match_angle_deg = 18.0;
    double reg_max_match_dist_m = 0.55;
    int reg_min_rank = 5;
    double reg_min_structural_gain = 0.0;
    int reg_gain_window_pad_kfs = 8;
    bool reg_prune_redundant_modes = false;
    SupervisionConfig supervision;
    double plane_cosource_sigma_scale = 1.0;
    double bridge_cosource_sigma_scale = 1.0;
    bool reg_enable_consistency_gate = false;
    double reg_consistency_chi2_scale = 1.0;
    double reg_max_prior_rot_diff_deg = 3.0;
    double reg_max_prior_trans_diff_m = 0.20;

    bool enable_plane_priors = false;
    int max_planes_per_frame = 4;
    double plane_voxel_leaf_m = 0.6;
    double plane_planarity_max = 0.04;
    int plane_min_voxels = 6;
    int plane_min_points = 60;
    double plane_min_span_m = 0.8;
    double plane_max_rmse_m = 0.045;
    double plane_max_angle_deg = 6.0;
    double plane_max_dist_m = 0.15;
    double plane_max_segment_arc_m = 8.0;
    bool plane_long_horizon_striding_en = false;
    double plane_long_horizon_max_arc_m = 50.0;
    int plane_strided_tail_size = 4;
    PlaneThinningPolicy plane_thinning_policy = PlaneThinningPolicy::WeakSubspaceInfo_E;
    int plane_max_gap_keyframes = 6;
    int plane_min_track_obs = 3;
    double plane_normal_sigma_deg = 2.0;
    double plane_dist_sigma_m = 0.04;
    double plane_mu_thresh = 1.0;
    double plane_mu_hard_cutoff = 1.5;
    double plane_max_obs_norm_res = 0.0;
    bool enable_plane_subspace_mu_gate = false;
    double plane_floor_sigma_scale = 2.5;
    double plane_dcs_c = 0.0;
    bool enable_plane_gravity_invariance = false;
    double plane_gravity_base_sigma_deg = 1.5;
    double plane_gravity_scale_deg = 2.0;
    double plane_gravity_max_inflate = 4.0;
    bool enable_inter_segment_plane_bridge = false;
    double plane_bridge_max_angle_deg = 2.0;
    double plane_bridge_max_dist_m = 0.08;
    double plane_bridge_normal_sigma_deg = 1.5;
    double plane_bridge_dist_sigma_m = 0.05;
    double plane_bridge_dcs_c = 1.5;
    double plane_bridge_max_chain_angle_deg = 3.5;
    double plane_bridge_max_parent_norm_res = 0.45;
    bool plane_use_centroid_dist_matching = true;
    bool plane_bridge_use_uncertainty_scale = true;
    bool plane_bridge_require_multi_obs = true;
    int plane_residual_window_frames = 5;

    bool enable_cylinder_priors = false;
    double cylinder_slice_half_width_m = 0.8;
    int cylinder_min_points = 40;
    double cylinder_min_radius_m = 0.35;
    double cylinder_max_radius_m = 3.6;
    double cylinder_max_rmse_m = 0.045;
    double cylinder_min_inlier_ratio = 0.55;
    int cylinder_min_sectors = 7;
    double cylinder_radius_tol_m = 0.12;
    double cylinder_max_bend_deg = 5.0;
    double cylinder_max_segment_arc_m = 12.0;
    int cylinder_max_gap_keyframes = 6;
    double cylinder_pos_sigma_m = 0.05;
    double cylinder_dir_sigma_deg = 2.0;
    double cylinder_mu_thresh = 0.8;
    double cylinder_mu_hard_cutoff = 1.5;

    // v0.7.3 (N17): directional MSE risk-limited admission for structural plane observations.
    RiskLimitedConfig risk_limited;
};

struct LocalPlaneObservation
{
    Eigen::Vector3d normal_lidar = Eigen::Vector3d::UnitZ();
    double d_lidar = 0.0; // gtsam::OrientedPlane3 convention: n^T * p + d = 0
    Eigen::Vector3d centroid_lidar = Eigen::Vector3d::Zero();
    double rmse_m = 0.0;
    double span_m = 0.0;
    double mean_intensity = 0.0;
    int inlier_points = 0;
    bool is_floor_candidate = false;
    Eigen::Vector3d pca_eigenvalues = Eigen::Vector3d::Zero();
    Eigen::Matrix3d cov_tangent_lidar = Eigen::Matrix3d::Identity() * 0.01;
    double roughness_inflate = 1.0;

    gtsam::Vector4 abcd() const
    {
        return gtsam::Vector4(normal_lidar.x(), normal_lidar.y(), normal_lidar.z(), d_lidar);
    }
};

struct CylinderSectionObservation
{
    bool valid = false;
    Eigen::Vector3d axis_lidar = Eigen::Vector3d::UnitX();
    Eigen::Vector3d center_perp_lidar = Eigen::Vector3d::Zero(); // orthogonal to axis_lidar
    double radius_m = 0.0;
    double radial_rmse_m = 0.0;
    double inlier_ratio = 0.0;
    int occupied_sectors = 0;
    int slice_points = 0;
};

/**
 * @brief Build an orthonormal 3x2 basis B_perp whose columns are orthogonal to unit vector u.
 */
Eigen::Matrix<double, 3, 2> buildPerpBasis(const Eigen::Vector3d& u);

/**
 * @brief Convert local plane observation (n_L, d_L) with n_L^T p_L + d_L = 0
 *        into world/map frame OrientedPlane3 given pose T_WL = world_T_lidar.
 */
gtsam::OrientedPlane3 localPlaneToWorld(const Eigen::Isometry3d& world_T_lidar,
                                        const Eigen::Vector3d& normal_lidar,
                                        double d_lidar);

/**
 * @brief Extract up to K=max_planes_per_frame crisp local planes using voxel PCA planarity
 *        gating (< 0.04) and RANSAC/PCA refinement.
 */
std::vector<LocalPlaneObservation> extractLocalPlanes(
    const pcl::PointCloud<pcl::PointXYZINormal>& cloud_lidar,
    const StructuralPriorConfig& config,
    const Eigen::Vector3d* gravity_down_lidar = nullptr);

/**
 * @brief Detect a circular cross-section normal to axis_hint_lidar using Kasa + nonlinear
 *        circle refinement + 12-sector (210 deg) coverage and RMSE gating.
 */
bool detectCylinderSection(
    const pcl::PointCloud<pcl::PointXYZINormal>& cloud_lidar,
    const Eigen::Vector3d& axis_hint_lidar,
    const StructuralPriorConfig& config,
    CylinderSectionObservation& out);

/**
 * @brief Anchor-frame prior factor on a local-frame OrientedPlane3 landmark at its anchor pose.
 */
class LocalPlaneAnchorFactor : public gtsam::NoiseModelFactor1<gtsam::OrientedPlane3>
{
public:
    using Base = gtsam::NoiseModelFactor1<gtsam::OrientedPlane3>;

    LocalPlaneAnchorFactor() = default;

    LocalPlaneAnchorFactor(const gtsam::Vector4& measured_abcd,
                           const gtsam::SharedNoiseModel& noise_model,
                           gtsam::Key plane_key);

    ~LocalPlaneAnchorFactor() override = default;

    gtsam::Vector evaluateError(
        const gtsam::OrientedPlane3& a_plane,
        boost::optional<gtsam::Matrix&> H = boost::none) const override;

    gtsam::NonlinearFactor::shared_ptr clone() const override;

    bool equals(const gtsam::NonlinearFactor& other, double tol = 1e-9) const override;

private:
    gtsam::OrientedPlane3 measured_p_;
};

/**
 * @brief Anchor-parameterized relative OrientedPlane3 factor (Kaess ICRA 2015 Eq. 25).
 *        The plane landmark P is expressed in anchorPoseKey's local LiDAR frame so Jacobians
 *        scale with the local segment baseline (<= ~8 m) rather than global origin distance.
 */
class LocalPlane3Factor
    : public gtsam::NoiseModelFactor3<gtsam::Pose3, gtsam::Pose3, gtsam::OrientedPlane3>
{
public:
    using Base = gtsam::NoiseModelFactor3<gtsam::Pose3, gtsam::Pose3, gtsam::OrientedPlane3>;

    LocalPlane3Factor() = default;

    LocalPlane3Factor(const gtsam::Vector4& measured_abcd,
                      const gtsam::SharedNoiseModel& noise_model,
                      gtsam::Key pose_key,
                      gtsam::Key anchor_pose_key,
                      gtsam::Key plane_key);

    ~LocalPlane3Factor() override = default;

    gtsam::Vector evaluateError(
        const gtsam::Pose3& w_T_i,
        const gtsam::Pose3& w_T_a,
        const gtsam::OrientedPlane3& a_plane,
        boost::optional<gtsam::Matrix&> H1 = boost::none,
        boost::optional<gtsam::Matrix&> H2 = boost::none,
        boost::optional<gtsam::Matrix&> H3 = boost::none) const override;

    gtsam::NonlinearFactor::shared_ptr clone() const override;

    bool equals(const gtsam::NonlinearFactor& other, double tol = 1e-9) const override;

private:
    gtsam::OrientedPlane3 measured_p_;
};

/**
 * @brief Coplanarity bridge factor between two consecutive anchored plane segments P1(a1) and P2(a2).
 *        Transforms P1 from anchor a1 to anchor a2 using only the local relative baseline a1_T_a2,
 *        propagating global roll/pitch/offset gauge across segments without far-origin conditioning loss.
 */
class InterSegmentPlaneFactor
    : public gtsam::NoiseModelFactor4<gtsam::Pose3, gtsam::OrientedPlane3, gtsam::Pose3, gtsam::OrientedPlane3>
{
public:
    using Base = gtsam::NoiseModelFactor4<gtsam::Pose3, gtsam::OrientedPlane3, gtsam::Pose3, gtsam::OrientedPlane3>;

    InterSegmentPlaneFactor() = default;

    InterSegmentPlaneFactor(gtsam::Key anchor1_pose_key,
                            gtsam::Key plane1_key,
                            gtsam::Key anchor2_pose_key,
                            gtsam::Key plane2_key,
                            const gtsam::SharedNoiseModel& noise_model);

    ~InterSegmentPlaneFactor() override = default;

    gtsam::Vector evaluateError(
        const gtsam::Pose3& w_T_a1,
        const gtsam::OrientedPlane3& a1_plane,
        const gtsam::Pose3& w_T_a2,
        const gtsam::OrientedPlane3& a2_plane,
        boost::optional<gtsam::Matrix&> H1 = boost::none,
        boost::optional<gtsam::Matrix&> H2 = boost::none,
        boost::optional<gtsam::Matrix&> H3 = boost::none,
        boost::optional<gtsam::Matrix&> H4 = boost::none) const override;

    gtsam::NonlinearFactor::shared_ptr clone() const override;

    bool equals(const gtsam::NonlinearFactor& other, double tol = 1e-9) const override;
};

/**
 * @brief 4-DoF CylinderSectionFactor constraining lateral/vertical axis offset (2D) and
 *        axis pitch/yaw alignment (2D) between a segment root pose X(root) and current pose X(curr),
 *        leaving axial translation and axial roll unconstrained (SE(2) x R invariant).
 */
class CylinderSectionFactor : public gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Pose3>
{
public:
    using Base = gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Pose3>;

    CylinderSectionFactor() = default;

    CylinderSectionFactor(gtsam::Key root_pose_key,
                          gtsam::Key curr_pose_key,
                          const Eigen::Vector3d& c_root_lidar,
                          const Eigen::Vector3d& c_curr_lidar,
                          const Eigen::Vector3d& u_curr_lidar,
                          const Eigen::Matrix<double, 3, 2>& B_perp_root,
                          const gtsam::SharedNoiseModel& noise_model);

    ~CylinderSectionFactor() override = default;

    gtsam::Vector evaluateError(
        const gtsam::Pose3& root_pose,
        const gtsam::Pose3& curr_pose,
        boost::optional<gtsam::Matrix&> H1 = boost::none,
        boost::optional<gtsam::Matrix&> H2 = boost::none) const override;

    gtsam::NonlinearFactor::shared_ptr clone() const override;

    bool equals(const gtsam::NonlinearFactor& other, double tol = 1e-9) const override;

    const Eigen::Vector3d& rootCenter() const { return c_root_; }
    const Eigen::Vector3d& currCenter() const { return c_curr_; }
    const Eigen::Vector3d& currAxis() const { return u_curr_; }
    const Eigen::Matrix<double, 3, 2>& basisPerp() const { return B_perp_; }

private:
    Eigen::Vector3d c_root_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d c_curr_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d u_curr_ = Eigen::Vector3d::UnitX();
    Eigen::Matrix<double, 3, 2> B_perp_ = Eigen::Matrix<double, 3, 2>::Zero();
};

/**
 * @brief M2: Coupled 2-DoF S^2 tangent-space bias-decoupled gravity factor.
 *        Initial world gravity reference is coupled to the constant body/extrinsic tilt bias b_tilt:
 *          b_tilt in R^2  (key Symbol('g', session_id)).
 *          g_W(b_tilt) = (g_ref_world - M_world * b_tilt).normalized(),  M_world = R_0 * B_body.
 *          e(T_WL, b_tilt) = B_body^T (R_WL^T g_W(b_tilt) - meas_down_lidar) + b_tilt in R^2.
 */
class BiasDecoupledGravityFactor
    : public gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Vector2>
{
public:
    using Base = gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Vector2>;

    BiasDecoupledGravityFactor() = default;

    BiasDecoupledGravityFactor(gtsam::Key pose_key,
                               gtsam::Key calib_key,
                               const Eigen::Vector3d& g_ref_world,
                               const Eigen::Matrix<double, 3, 2>& M_world,
                               const Eigen::Vector3d& meas_down_lidar,
                               const Eigen::Matrix<double, 3, 2>& B_body,
                               const gtsam::SharedNoiseModel& noise_model);

    ~BiasDecoupledGravityFactor() override = default;

    gtsam::Vector evaluateError(
        const gtsam::Pose3& w_T_l,
        const gtsam::Vector2& b_tilt,
        boost::optional<gtsam::Matrix&> H1 = boost::none,
        boost::optional<gtsam::Matrix&> H2 = boost::none) const override;

    gtsam::NonlinearFactor::shared_ptr clone() const override;

    bool equals(const gtsam::NonlinearFactor& other, double tol = 1e-9) const override;

    const Eigen::Vector3d& refWorldDown() const { return g_ref_world_; }
    const Eigen::Matrix<double, 3, 2>& worldCoupling() const { return M_world_; }
    const Eigen::Vector3d& measDownLidar() const { return meas_down_lidar_; }
    const Eigen::Matrix<double, 3, 2>& bodyBasis() const { return B_body_; }

private:
    Eigen::Vector3d g_ref_world_ = Eigen::Vector3d(0.0, 0.0, -1.0);
    Eigen::Matrix<double, 3, 2> M_world_ = Eigen::Matrix<double, 3, 2>::Zero();
    Eigen::Vector3d meas_down_lidar_ = Eigen::Vector3d(0.0, 0.0, -1.0);
    Eigen::Matrix<double, 3, 2> B_body_ = Eigen::Matrix<double, 3, 2>::Zero();
};

struct MeasuredGravityHint
{
    bool valid = false;
    Eigen::Vector3d down_lidar = Eigen::Vector3d::UnitZ();
    double sigma_rad = 0.0;
};

struct RollPitchSupportSummary
{
    int active_tracks = 0;
    int initialized_tracks = 0;
    int bridged_tracks = 0;
    double mean_track_span_m = 0.0;
    double mean_chain_span_m = 0.0;
    double median_plane_norm_res = 0.0;
    double median_bridge_norm_res = 0.0;
    double combined_struct_norm_res = 0.0;
    double grav_inconsistent_ratio = 0.0;
    bool has_residual_stats = false;
    bool has_bridge_stats = false;
};

struct StructuralStepReport
{
    struct PendingSmartFactorSlot
    {
        std::size_t plane_id = 0;
        std::size_t graph_index = 0;
    };

    int planes_extracted = 0;
    int plane_factors_added = 0;
    int plane_landmarks_created = 0;
    int plane_tracks_sealed = 0;
    int plane_bridges_added = 0;
    int plane_bridges_rejected_multi_obs = 0;
    int reg_attempted = 0;
    int reg_accepted = 0;
    int reg_rejected_chi2 = 0;
    int reg_rejected_low_rank = 0;
    int reg_rejected_low_gain = 0;
    int reg_rejected_consistency = 0;
    int last_reg_rank = 0;
    double last_reg_gain_min = 0.0;
    double last_reg_gain_weak = 0.0;
    double last_reg_gain_max = 0.0;
    double last_marg_info_loss = 0.0;
    int plane_grav_inv_checks = 0;
    int plane_grav_inv_inflated = 0;
    double plane_max_delta_theta_g_deg = 0.0;
    double median_plane_norm_res = 0.0;
    double median_bridge_norm_res = 0.0;
    bool cylinder_detected = false;
    int cylinder_factors_added = 0;
    int cylinder_segments_created = 0;
    std::vector<gtsam::FactorIndex> remove_factor_indices;
    std::vector<PendingSmartFactorSlot> pending_smart_factor_slots;
};

/**
 * @brief Stateful piecewise structural landmark manager for PgoBackend::processKeyframe().
 */
class StructuralPriorManager
{
public:
    explicit StructuralPriorManager(const StructuralPriorConfig& config = StructuralPriorConfig())
        : config_(config) {}

    void setConfig(const StructuralPriorConfig& config) { config_ = config; }
    const StructuralPriorConfig& config() const { return config_; }

    /// Clear active tracks on session reset while preserving monotonic plane landmark IDs.
    void resetSession();

    RollPitchSupportSummary currentRollPitchSupport(std::size_t kf_id) const;

    StructuralStepReport processKeyframe(
        std::size_t kf_id,
        double arc_len_m,
        const Eigen::Isometry3d& world_T_lidar,
        const pcl::PointCloud<pcl::PointXYZINormal>::ConstPtr& cloud_lidar,
        const GeometrySnapshot& geometry,
        const Eigen::Vector3d* gravity_down_lidar,
        bool quarantined,
        const gtsam::ISAM2& isam,
        gtsam::NonlinearFactorGraph& graph,
        gtsam::Values& initial_estimates,
        const gtsam::Values& optimized_estimates,
        const MeasuredGravityHint* measured_gravity = nullptr,
        double plane_arb_sigma_scale = 1.0,
        const Eigen::Isometry3d* odom_pose_lidar = nullptr,
        const Matrix6* prior_pose_cov_lidar = nullptr);

    void bindNewIsamFactorIndices(
        const gtsam::FactorIndices& new_indices,
        const std::vector<StructuralStepReport::PendingSmartFactorSlot>& slots);

    std::size_t totalPlaneLandmarksCreated() const { return next_plane_id_; }
    std::size_t totalPlaneFactorsAdded() const { return total_plane_factors_; }
    std::size_t totalPlaneBridgesAdded() const { return total_plane_bridges_; }
    std::size_t totalPlaneBridgesEvaluated() const { return total_plane_bridges_evaluated_; }
    std::size_t totalPlaneBridgesDcsDownweighted() const { return total_plane_bridges_dcs_downweighted_; }
    double bridgeDcsDownweightedRatio() const
    {
        return (total_plane_bridges_evaluated_ > 0)
            ? (static_cast<double>(total_plane_bridges_dcs_downweighted_) /
               static_cast<double>(total_plane_bridges_evaluated_))
            : 0.0;
    }
    double lastPlaneMedianNormRes() const { return last_median_plane_norm_res_; }
    double lastBridgeMedianNormRes() const { return last_median_bridge_norm_res_; }
    std::size_t totalPlaneGravInvChecks() const { return total_plane_grav_inv_checks_; }
    std::size_t totalPlaneGravInvInflated() const { return total_plane_grav_inv_inflated_; }
    std::size_t totalCylinderFactorsAdded() const { return total_cylinder_factors_; }
    std::size_t totalRegAttempted() const { return total_reg_attempted_; }
    std::size_t totalRegAccepted() const { return total_reg_accepted_; }
    std::size_t totalRegRejectedChi2() const { return total_reg_rejected_chi2_; }
    std::size_t totalRegRejectedLowRank() const { return total_reg_rejected_low_rank_; }
    std::size_t totalRegRejectedLowGain() const { return total_reg_rejected_low_gain_; }
    std::size_t totalRegRejectedConsistency() const { return total_reg_rejected_consistency_; }
    double meanRegGainMin() const
    {
        return reg_gain_eval_cnt_ > 0
            ? (reg_gain_min_sum_ / static_cast<double>(reg_gain_eval_cnt_))
            : 0.0;
    }
    double meanRegGainWeak() const
    {
        return reg_gain_eval_cnt_ > 0
            ? (reg_gain_weak_sum_ / static_cast<double>(reg_gain_eval_cnt_))
            : 0.0;
    }
    double meanRegRank() const
    {
        std::size_t cnt = 0;
        double sum = 0.0;
        for(std::size_t r = 1; r <= 6; ++r)
        {
            cnt += reg_rank_hist_[r];
            sum += static_cast<double>(r * reg_rank_hist_[r]);
        }
        return cnt > 0 ? sum / static_cast<double>(cnt) : 0.0;
    }
    const std::array<std::size_t, 7>& regRankHist() const { return reg_rank_hist_; }
    double meanMargInfoLossRatio() const
    {
        return marg_info_loss_cnt_ > 0
            ? (marg_info_loss_sum_ / static_cast<double>(marg_info_loss_cnt_))
            : 0.0;
    }
    std::size_t maxActiveTracksObserved() const { return max_active_tracks_observed_; }
    std::size_t activeTracksCount() const { return active_planes_.size(); }
    std::size_t activeInIsamTrackCount() const
    {
        std::size_t cnt = 0;
        for(const auto& tr : active_planes_)
        {
            if(tr.in_isam)
                ++cnt;
        }
        return cnt;
    }
    std::size_t totalPlaneRejectedRisk() const { return total_plane_rejected_risk_; }

private:
    struct BufferedPlaneObs
    {
        std::size_t kf_id = 0;
        gtsam::Vector4 local_abcd = gtsam::Vector4::Zero();
        Eigen::Vector3d centroid_lidar = Eigen::Vector3d::Zero();
        double sigma_n_rad = 0.035;
        double sigma_d_m = 0.04;
    };

    struct PlaneLandmarkTrack
    {
        // Common track identity & kinematics
        std::size_t plane_id = 0;
        std::size_t anchor_kf_id = 0;
        bool initialized_in_graph = false;
        Eigen::Vector3d init_normal_map = Eigen::Vector3d::UnitZ();
        Eigen::Vector3d normal_map = Eigen::Vector3d::UnitZ();
        double d_map = 0.0;
        double start_arc_len_m = 0.0;
        double last_arc_len_m = 0.0;
        std::size_t last_kf_id = 0;
        bool is_floor_candidate = false;
        Eigen::Vector3d anchor_centroid_lidar = Eigen::Vector3d::Zero();
        double norm_res_sum = 0.0;
        int norm_res_count = 0;

        // Gravity-invariance arbitration
        bool has_anchor_grav_angle = false;
        double anchor_grav_angle_rad = 0.0;
        double anchor_grav_sigma_rad = 0.0;

        // Legacy anchored backend state
        double inherited_chain_span_m = 0.0;
        double parent_start_arc_len_m = 0.0;
        bool has_bridged_successor = false;
        bool has_parent_bridge = false;
        std::size_t parent_plane_id = 0;
        std::size_t parent_anchor_kf_id = 0;
        bool has_chain_root = false;
        std::size_t chain_root_plane_id = 0;
        std::size_t chain_root_anchor_kf_id = 0;
        double parent_mean_norm_res = 0.0;
        int parent_norm_res_count = 0;
        bool parent_has_grav_angle = false;
        double parent_grav_angle_rad = 0.0;
        double parent_grav_sigma_rad = 0.0;
        double bridge_mu_scale = 1.0;
        std::vector<BufferedPlaneObs> buffered_obs;

        // Gauge-free SmartPlaneTrackFactor state
        std::vector<SmartPlaneObs> smart_obs;
        std::vector<std::size_t> pose_kf_ids;
        std::vector<double> pose_arc_lens_m;
        bool in_isam = false;
        gtsam::FactorIndex isam_factor_idx = 0;
    };

    struct SegmentFrameObs
    {
        std::size_t kf_id = 0;
        double arc_len_m = 0.0;
        Eigen::Isometry3d odom_pose = Eigen::Isometry3d::Identity();
        std::vector<LocalPlaneObservation> planes;
        double mu_scale = 1.0;
    };

    struct ActiveSegmentBuffer
    {
        bool active = false;
        double start_arc_len_m = 0.0;
        double end_arc_len_m = 0.0;
        std::size_t last_kf_id = 0;
        std::vector<SegmentFrameObs> frames;
    };

    struct FrameResidualEntry
    {
        std::size_t kf_id = 0;
        double median_norm_res = 0.0;
        double grav_inconsistent_ratio = 0.0;
    };

    struct BridgeResidualEntry
    {
        std::size_t kf_id = 0;
        double norm_res = 0.0;
    };

    struct BridgeRecord
    {
        std::size_t kf_id_added = 0;
        gtsam::Symbol a1_sym{'x', 0};
        gtsam::Symbol p1_sym{'p', 0};
        gtsam::Symbol a2_sym{'x', 0};
        gtsam::Symbol p2_sym{'p', 0};
        double base_sn_rad = 0.026;
        double base_sd_m = 0.05;
        double dcs_c = 1.5;
        bool post_opt_counted = false;
    };

    bool tryAddInterSegmentBridge(
        std::size_t kf_id,
        const PlaneLandmarkTrack& child,
        const gtsam::OrientedPlane3& child_init_plane,
        double plane_arb_sigma_scale,
        const gtsam::ISAM2& isam,
        gtsam::NonlinearFactorGraph& graph,
        const gtsam::Values& initial_estimates,
        const gtsam::Values& optimized_estimates,
        StructuralStepReport& report);

    StructuralStepReport processKeyframeGaugeFree(
        std::size_t kf_id,
        double arc_len_m,
        const Eigen::Isometry3d& world_T_lidar,
        const Eigen::Isometry3d& odom_T_lidar,
        const pcl::PointCloud<pcl::PointXYZINormal>::ConstPtr& cloud_lidar,
        const GeometrySnapshot& geometry,
        const Eigen::Vector3d* gravity_down_lidar,
        const gtsam::ISAM2& isam,
        gtsam::NonlinearFactorGraph& graph,
        gtsam::Values& initial_estimates,
        const gtsam::Values& optimized_estimates,
        const MeasuredGravityHint* measured_gravity,
        double plane_arb_sigma_scale = 1.0,
        const Matrix6* prior_pose_cov_lidar = nullptr);

    void sealOrTrimTrack(
        PlaneLandmarkTrack& tr,
        gtsam::NonlinearFactorGraph& graph,
        const gtsam::Values& initial_estimates,
        const gtsam::Values& optimized_estimates,
        StructuralStepReport& report);

    SegmentConstellation finalizeSegmentConstellation(const ActiveSegmentBuffer& buf);

    struct CylinderSegmentTrack
    {
        bool active = false;
        std::size_t segment_id = 0;
        std::size_t root_kf_id = 0;
        std::size_t last_kf_id = 0;
        double start_arc_len_m = 0.0;
        double radius_m = 0.0;
        Eigen::Vector3d root_c_lidar = Eigen::Vector3d::Zero();
        Eigen::Vector3d root_axis_lidar = Eigen::Vector3d::UnitX();
        Eigen::Vector3d root_axis_map = Eigen::Vector3d::UnitX();
        Eigen::Matrix<double, 3, 2> B_perp_root = Eigen::Matrix<double, 3, 2>::Zero();
    };

    StructuralPriorConfig config_;
    std::vector<PlaneLandmarkTrack> active_planes_;
    CylinderSegmentTrack cylinder_track_;
    ActiveSegmentBuffer active_seg_;
    std::vector<SegmentConstellation> matured_segments_;
    std::size_t next_segment_id_ = 0;
    std::size_t next_plane_id_ = 0;
    std::size_t next_cylinder_seg_id_ = 0;
    std::size_t total_plane_factors_ = 0;
    std::size_t total_plane_bridges_ = 0;
    std::size_t total_plane_bridges_evaluated_ = 0;
    std::size_t total_plane_bridges_dcs_downweighted_ = 0;
    std::size_t total_plane_grav_inv_checks_ = 0;
    std::size_t total_plane_grav_inv_inflated_ = 0;
    std::size_t total_cylinder_factors_ = 0;
    std::size_t total_reg_attempted_ = 0;
    std::size_t total_reg_accepted_ = 0;
    std::size_t total_reg_rejected_chi2_ = 0;
    std::size_t total_reg_rejected_low_rank_ = 0;
    std::size_t total_reg_rejected_low_gain_ = 0;
    std::size_t total_reg_rejected_consistency_ = 0;
    std::size_t total_plane_rejected_risk_ = 0;
    double reg_gain_min_sum_ = 0.0;
    double reg_gain_weak_sum_ = 0.0;
    std::size_t reg_gain_eval_cnt_ = 0;
    std::array<std::size_t, 7> reg_rank_hist_{{0, 0, 0, 0, 0, 0, 0}};
    double marg_info_loss_sum_ = 0.0;
    std::size_t marg_info_loss_cnt_ = 0;
    std::size_t max_active_tracks_observed_ = 0;
    double last_median_plane_norm_res_ = 0.0;
    double last_median_bridge_norm_res_ = 0.0;
    std::deque<FrameResidualEntry> plane_res_window_;
    std::deque<BridgeResidualEntry> bridge_res_window_;
    std::vector<BridgeRecord> recent_bridges_;
};

/**
 * @brief Estimate 6x6 joint-marginal-propagated prior covariance of relative pose A_T_B = x_A^{-1} x_B
 *        over a local connected factor-graph window [min(kf_A,kf_B)-pad, max(kf_A,kf_B)+pad], preserving
 *        cross-covariance Sigma_AB while bounding Marginals solve to O(W). Falls back to fallback_cov on failure.
 */
Matrix6 estimateLocalRelativePosePriorCov(
    const gtsam::ISAM2& isam,
    const gtsam::NonlinearFactorGraph& pending_graph,
    const std::vector<gtsam::FactorIndex>& remove_factor_indices,
    const gtsam::Values& initial_estimates,
    const gtsam::Values& optimized_estimates,
    std::size_t kf_a,
    std::size_t kf_b,
    const Matrix6& fallback_cov,
    int window_pad_kfs = 8);

void stridePlaneTrackObservations(
    std::vector<std::size_t>& pose_kf_ids,
    std::vector<SmartPlaneObs>& smart_obs,
    std::vector<double>& pose_arc_lens_m,
    std::size_t max_keep,
    std::size_t tail_keep);

void thinPlaneTrackObservations(
    std::vector<std::size_t>& pose_kf_ids,
    std::vector<SmartPlaneObs>& smart_obs,
    std::vector<double>& pose_arc_lens_m,
    std::size_t max_keep,
    std::size_t tail_keep,
    PlaneThinningPolicy policy,
    const gtsam::Values* values = nullptr,
    const Eigen::Vector3d* weak_dir_world = nullptr,
    double* retained_weak_ratio_out = nullptr);

} // namespace pgo

#endif // FAST_LIO_STRUCTURAL_PRIORS_HPP
