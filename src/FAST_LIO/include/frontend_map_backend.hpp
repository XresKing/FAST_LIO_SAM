#ifndef FRONTEND_MAP_BACKEND_HPP_
#define FRONTEND_MAP_BACKEND_HPP_

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>

#include "common_lib.h"

namespace fast_lio {

enum class MapBackendType : uint8_t {
    kIkdTree = 0,
    kVoxelMap = 1
};

struct MapMatchResult {
    bool valid = false;
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();
    double pd2 = 0.0;         // Raw signed point-to-plane distance n^T (p_w - q)
    double weight = 1.0;      // Row whitening weight sqrt(LASER_POINT_COV / meas_var)
    bool is_weighted = false; // false for ikd-Tree (exact v0.4.0 path), true for voxel_map
};

struct MapMatchContext {
    Eigen::Matrix3d R_wi = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_wi = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_il = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_il = Eigen::Vector3d::Zero();
    Eigen::Matrix<double, 6, 6> P_pose_curr = Eigen::Matrix<double, 6, 6>::Zero();
    bool converge = true;
    double laser_point_cov = 0.001;
};

struct MapInsertContext {
    Eigen::Matrix3d R_wi = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_wi = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_il = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_il = Eigen::Vector3d::Zero();
    Eigen::Matrix<double, 6, 6> P_pose_post = Eigen::Matrix<double, 6, 6>::Zero();
    const PointCloudXYZI* dense_body = nullptr;
    double mu_min = 1.0;
    bool mu_valid = false;
    Eigen::Vector3d weak_trans_dir_world = Eigen::Vector3d::Zero();
    uint32_t frame_id = 0;
    bool ekf_inited = false;
};

/**
 * @brief Abstract frontend map backend interface for scan-to-map registration
 *        and incremental local map maintenance.
 */
class FrontendMapBackend {
public:
    virtual ~FrontendMapBackend() = default;

    virtual const char* name() const noexcept = 0;
    virtual bool isInitialized() const noexcept = 0;

    virtual void initialize(const PointCloudXYZI& cloud_body,
                            const PointCloudXYZI& cloud_world,
                            const MapInsertContext& ctx) = 0;

    virtual int segmentFov(const Eigen::Vector3d& pos_lidar,
                           uint32_t frame_id,
                           double& delete_time_sec) = 0;

    virtual void prepareMatchBatch(size_t num_points) = 0;

    // Thread-safe for distinct idx across OpenMP threads after prepareMatchBatch().
    virtual MapMatchResult matchPoint(size_t idx,
                                      const Eigen::Vector3d& p_lidar,
                                      const Eigen::Vector3d& p_world,
                                      const MapMatchContext& ctx) = 0;

    virtual int insertPoints(const PointCloudXYZI& cloud_body,
                             const PointCloudXYZI& cloud_world,
                             const MapInsertContext& ctx,
                             int& added_point_count,
                             double& incremental_time_sec) = 0;

    virtual void reset(const PointVector& clean_odom_points) = 0;
    virtual void extractMapPoints(PointCloudXYZI& out_cloud) = 0;
    virtual size_t validCount() const = 0;
    virtual size_t totalSize() const = 0;
};

}  // namespace fast_lio

#endif  // FRONTEND_MAP_BACKEND_HPP_
