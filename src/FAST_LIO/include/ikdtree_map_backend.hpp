#ifndef IKD_TREE_MAP_BACKEND_HPP_
#define IKD_TREE_MAP_BACKEND_HPP_

#include <ikd-Tree/ikd_Tree.h>
#include <vector>

#include "frontend_map_backend.hpp"

namespace fast_lio {

struct IkdTreeBackendConfig {
    double filter_size_map_min = 0.5;
    double cube_len = 200.0;
    float det_range = 300.0f;
    float mov_threshold = 1.5f;
    bool sync_rebuild_en = false;
};

/**
 * @brief Bit-identical encapsulation of FAST-LIO's original ikd-Tree backend.
 */
class IkdTreeMapBackend final : public FrontendMapBackend {
public:
    explicit IkdTreeMapBackend(const IkdTreeBackendConfig& cfg);

    const char* name() const noexcept override { return "ikdtree"; }
    bool isInitialized() const noexcept override { return ikdtree_.Root_Node != nullptr; }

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

private:
    IkdTreeBackendConfig cfg_;
    mutable KD_TREE<PointType> ikdtree_;
    BoxPointType local_map_points_{};
    bool localmap_initialized_ = false;
    std::vector<BoxPointType> cub_needrm_;
    std::vector<PointVector> nearest_points_;
    std::vector<uint8_t> selected_surf_cache_;
};

}  // namespace fast_lio

#endif  // IKD_TREE_MAP_BACKEND_HPP_
