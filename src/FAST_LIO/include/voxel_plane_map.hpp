#ifndef VOXEL_PLANE_MAP_HPP_
#define VOXEL_PLANE_MAP_HPP_

#include <Eigen/Dense>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include "frontend_map_backend.hpp"

namespace fast_lio {

struct VoxelMapConfig {
    // 1. Octree geometry and subdivision
    double voxel_size = 0.8;
    int max_layer = 2;
    std::vector<int> min_points_for_plane{6, 5, 5};
    int max_points_size = 50;
    int refit_stride = 8;
    bool use_dense_insert = true;
    size_t max_insert_points = 4000;

    // 2. Triple planarity thresholds
    std::vector<double> plane_eval_thresh{0.01, 0.008, 0.005};
    std::vector<double> plane_min_lambda2{0.003, 0.0015, 0.0005};
    double plane_flatness_ratio = 0.08;

    // 3. Coplanar root merging (VoxelMap++)
    bool enable_plane_merging = true;
    double merge_angle_deg = 5.0;
    double merge_dist_m = 0.06;
    int max_merged_points = 300;

    // 4. Sensor noise and probabilistic weighting
    double lidar_range_sigma = 0.02;
    double lidar_bearing_sigma_deg = 0.05;
    double meas_sigma_floor = 0.015;
    double min_incidence_cos = 0.12;
    double weight_clamp_min = 0.05;
    double weight_clamp_max = 2.0;

    // 5. Association gating and neighbor search
    double match_sigma_multiplier = 3.0;
    double max_match_residual = 0.50;
    double neighbor_boundary_ratio = 0.25;
    bool fallback_6_neighbors = false;

    // 6. Sliding-window eviction and global-mu guard
    double local_map_half_len = 150.0;
    size_t max_root_voxels = 30000;
    int evict_interval_frames = 20;
    double max_insert_pose_cov_trace = 0.0;
    double mu_freeze_thresh = 0.8;
    double mu_cov_inflate_min_ratio = 0.1;

    int minPointsForLayer(int layer) const noexcept;
    double evalThreshForLayer(int layer) const noexcept;
    double minLambda2ForLayer(int layer) const noexcept;
};

struct VoxelKey {
    int32_t x = 0;
    int32_t y = 0;
    int32_t z = 0;

    bool operator==(const VoxelKey& o) const noexcept {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct VoxelKeyHash {
    size_t operator()(const VoxelKey& k) const noexcept {
        const uint64_t h1 = static_cast<uint64_t>(static_cast<int64_t>(k.x)) * 73856093ULL;
        const uint64_t h2 = static_cast<uint64_t>(static_cast<int64_t>(k.y)) * 19349663ULL;
        const uint64_t h3 = static_cast<uint64_t>(static_cast<int64_t>(k.z)) * 83492791ULL;
        return static_cast<size_t>(h1 ^ h2 ^ h3);
    }
};

struct CompactPointWithCov {
    Eigen::Vector3f p_local = Eigen::Vector3f::Zero();
    float cov_upper[6]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    void setCov(const Eigen::Matrix3d& cov) noexcept;
    Eigen::Matrix3d cov() const noexcept;
};

struct PlaneMoments {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    uint32_t count = 0;
    Eigen::Vector3d sum_p = Eigen::Vector3d::Zero();
    Eigen::Matrix3d sum_pp = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d sum_cov = Eigen::Matrix3d::Zero();

    void clear() noexcept {
        count = 0;
        sum_p.setZero();
        sum_pp.setZero();
        sum_cov.setZero();
    }

    void addPoint(const Eigen::Vector3d& p_rel, const Eigen::Matrix3d& cov) noexcept {
        count++;
        sum_p.noalias() += p_rel;
        sum_pp.noalias() += p_rel * p_rel.transpose();
        sum_cov.noalias() += cov;
    }

    void mergeShifted(const PlaneMoments& other, const Eigen::Vector3d& delta) noexcept {
        if(other.count == 0) return;
        const double n = static_cast<double>(other.count);
        sum_p.noalias() += other.sum_p + n * delta;
        sum_pp.noalias() += other.sum_pp +
                            delta * other.sum_p.transpose() +
                            other.sum_p * delta.transpose() +
                            n * (delta * delta.transpose());
        sum_cov.noalias() += other.sum_cov;
        count += other.count;
    }
};

struct VoxelPlane {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
    double d = 0.0;
    Eigen::Matrix<float, 6, 6> plane_var = Eigen::Matrix<float, 6, 6>::Zero();
    Eigen::Vector3f evals = Eigen::Vector3f::Zero();
    float radius = 0.0f;
    uint16_t points_size = 0;
    bool is_plane = false;
};

enum class NodeState : uint8_t {
    kUninit = 0,
    kLeafPlane = 1,
    kFrozenPlane = 2,
    kInternalSplit = 3,
    kLeafNonPlanar = 4
};

struct OctoTreeNode {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d voxel_center = Eigen::Vector3d::Zero();
    float quarter_length = 0.0f;
    uint8_t layer = 0;
    NodeState state = NodeState::kUninit;

    uint16_t total_points = 0;
    uint16_t new_points_since_fit = 0;

    std::unique_ptr<VoxelPlane> plane;
    PlaneMoments moments;
    std::vector<CompactPointWithCov> temp_points;
    std::array<std::unique_ptr<OctoTreeNode>, 8> leaves;
};

struct MergedPlaneGroup {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    Eigen::Vector3d anchor = Eigen::Vector3d::Zero();
    PlaneMoments moments;
    VoxelPlane plane;
    uint16_t new_points_since_fit = 0;
    std::vector<VoxelKey> member_keys;
};

struct RootVoxelEntry {
    std::unique_ptr<OctoTreeNode> root;
    std::shared_ptr<MergedPlaneGroup> merged_group;
    uint32_t last_updated_frame = 0;
};

struct PlaneMatchResult {
    bool valid = false;
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    double pd2 = 0.0;
    double meas_var = 0.0;
    double gate_var = 0.0;
    uint8_t matched_layer = 0;
};

/**
 * @brief VoxelMap++-style adaptive hash-octree probabilistic voxel plane map.
 *
 * Uses O(1) incremental sufficient statistics, lazy octree allocation,
 * coplanar root merging, lazy matchPoint covariance evaluation, and global-mu
 * freeze/covariance protection.
 */
class VoxelPlaneMap {
public:
    explicit VoxelPlaneMap(const VoxelMapConfig& cfg);

    static Eigen::Matrix3d computeLidarPointCov(const Eigen::Vector3d& p_lidar,
                                                double range_sigma,
                                                double bearing_sigma_rad);

    static Eigen::Matrix3d propagateWorldPointCov(const Eigen::Vector3d& p_lidar,
                                                  const Eigen::Matrix3d& R_wi,
                                                  const Eigen::Matrix3d& R_il,
                                                  const Eigen::Vector3d& t_il,
                                                  const Eigen::Matrix3d& cov_lidar,
                                                  const Eigen::Matrix<double, 6, 6>& P_pose);

    static bool fitPlaneWithCov(const Eigen::Vector3d& node_center,
                                const std::vector<CompactPointWithCov>& pts,
                                double eval_thresh,
                                double min_lambda2,
                                double flatness_ratio,
                                VoxelPlane& out_plane);

    static bool fitPlaneFromMoments(const Eigen::Vector3d& node_center,
                                    const PlaneMoments& moments,
                                    double eval_thresh,
                                    double min_lambda2,
                                    double flatness_ratio,
                                    VoxelPlane& out_plane);

    int insertPoints(const std::vector<Eigen::Vector3d>& pts_lidar,
                     const Eigen::Matrix3d& R_wi,
                     const Eigen::Vector3d& t_wi,
                     const Eigen::Matrix3d& R_il,
                     const Eigen::Vector3d& t_il,
                     const Eigen::Matrix<double, 6, 6>& P_pose_post,
                     uint32_t frame_id,
                     bool mu_valid = false,
                     double mu_min = 1.0,
                     const Eigen::Vector3d& weak_trans_dir_world = Eigen::Vector3d::Zero());

    int insertWorldPointsWithCov(const std::vector<Eigen::Vector3d>& pts_world,
                                 const std::vector<Eigen::Matrix3d>& covs_world,
                                 uint32_t frame_id,
                                 bool allow_freeze = true,
                                 bool allow_merge = true);

    PlaneMatchResult matchPoint(const Eigen::Vector3d& p_lidar,
                                const Eigen::Vector3d& p_world,
                                const Eigen::Matrix3d& R_wi,
                                const Eigen::Matrix3d& R_il,
                                const Eigen::Vector3d& t_il,
                                const Eigen::Matrix<double, 6, 6>& P_pose_curr) const;

    int evictOutsideBox(const Eigen::Vector3d& center_world, uint32_t current_frame);
    void clear();
    void extractPlaneCenters(PointCloudXYZI& out_cloud) const;

    size_t rootVoxelCount() const noexcept { return root_map_.size(); }
    size_t validPlaneCount() const noexcept;
    const VoxelMapConfig& config() const noexcept { return cfg_; }
    const std::unordered_map<VoxelKey, RootVoxelEntry, VoxelKeyHash>& rootMap() const noexcept {
        return root_map_;
    }

private:
    VoxelKey computeRootKey(const Eigen::Vector3d& p_world) const noexcept;
    Eigen::Vector3d computeRootCenter(const VoxelKey& key) const noexcept;
    void insertPointIntoNode(OctoTreeNode& node,
                             const Eigen::Vector3d& p_world,
                             const Eigen::Matrix3d& cov_world,
                             bool allow_freeze);
    void splitNode(OctoTreeNode& node, bool allow_freeze);
    void tryUpdateOrMergeRoot(const VoxelKey& key,
                              RootVoxelEntry& entry,
                              const Eigen::Vector3d& p_world,
                              const Eigen::Matrix3d& cov_world,
                              bool allow_merge);
    void dissolveMergedGroup(const std::shared_ptr<MergedPlaneGroup>& group);
    const OctoTreeNode* findLeafNode(const OctoTreeNode* node,
                                     const Eigen::Vector3d& p_world) const noexcept;
    void evaluatePlaneCandidate(const VoxelPlane& plane,
                                uint8_t layer,
                                double support_scale,
                                const Eigen::Vector3d& p_lidar,
                                const Eigen::Vector3d& p_world,
                                const Eigen::Matrix3d& R_wi,
                                const Eigen::Matrix3d& R_wl,
                                const Eigen::Vector3d& p_imu,
                                const Eigen::Matrix<double, 6, 6>& P_pose_curr,
                                PlaneMatchResult& best,
                                double& best_score) const;
    void evaluateRootCandidate(const VoxelKey& key,
                               const Eigen::Vector3d& p_lidar,
                               const Eigen::Vector3d& p_world,
                               const Eigen::Matrix3d& R_wi,
                               const Eigen::Matrix3d& R_wl,
                               const Eigen::Vector3d& p_imu,
                               const Eigen::Matrix<double, 6, 6>& P_pose_curr,
                               PlaneMatchResult& best,
                               double& best_score) const;

    VoxelMapConfig cfg_;
    std::unordered_map<VoxelKey, RootVoxelEntry, VoxelKeyHash> root_map_;
};

class VoxelPlaneMapBackend final : public FrontendMapBackend {
public:
    explicit VoxelPlaneMapBackend(const VoxelMapConfig& cfg);

    const char* name() const noexcept override { return "voxel_map"; }
    bool isInitialized() const noexcept override { return initialized_; }

    void initialize(const PointCloudXYZI& cloud_body,
                    const PointCloudXYZI& cloud_world,
                    const MapInsertContext& ctx) override;

    int segmentFov(const Eigen::Vector3d& pos_lidar,
                   uint32_t frame_id,
                   double& delete_time_sec) override;

    void prepareMatchBatch(size_t num_points) override;

    MapMatchResult matchPoint(size_t idx,
                              const Eigen::Vector3d& p_lidar,
                              const Eigen::Vector3d& p_world,
                              const MapMatchContext& ctx) override;

    int insertPoints(const PointCloudXYZI& cloud_body,
                     const PointCloudXYZI& cloud_world,
                     const MapInsertContext& ctx,
                     int& added_point_count,
                     double& incremental_time_sec) override;

    void reset(const PointVector& clean_odom_points) override;
    void extractMapPoints(PointCloudXYZI& out_cloud) override;
    size_t validCount() const override;
    size_t totalSize() const override;

    const VoxelPlaneMap& voxelMap() const noexcept { return map_; }

private:
    VoxelPlaneMap map_;
    bool initialized_ = false;
    uint32_t last_evict_frame_ = 0;
};

}  // namespace fast_lio

#endif  // VOXEL_PLANE_MAP_HPP_
