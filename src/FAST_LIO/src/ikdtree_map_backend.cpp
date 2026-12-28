#include "ikdtree_map_backend.hpp"

#include <algorithm>
#include <cmath>
#include <omp.h>

namespace fast_lio {

IkdTreeMapBackend::IkdTreeMapBackend(const IkdTreeBackendConfig& cfg)
    : cfg_(cfg)
{
    ikdtree_.set_sync_rebuild(cfg_.sync_rebuild_en);
}

void IkdTreeMapBackend::initialize(const PointCloudXYZI& /*cloud_body*/,
                                   const PointCloudXYZI& cloud_world,
                                   const MapInsertContext& /*ctx*/)
{
    ikdtree_.set_sync_rebuild(cfg_.sync_rebuild_en);
    ikdtree_.set_downsample_param(static_cast<float>(cfg_.filter_size_map_min));
    ikdtree_.Build(cloud_world.points);
}

int IkdTreeMapBackend::segmentFov(const Eigen::Vector3d& pos_lidar,
                                  uint32_t /*frame_id*/,
                                  double& delete_time_sec)
{
    cub_needrm_.clear();
    delete_time_sec = 0.0;
    if(!localmap_initialized_)
    {
        for(int i = 0; i < 3; i++)
        {
            local_map_points_.vertex_min[i] = static_cast<float>(pos_lidar(i) - cfg_.cube_len / 2.0);
            local_map_points_.vertex_max[i] = static_cast<float>(pos_lidar(i) + cfg_.cube_len / 2.0);
        }
        localmap_initialized_ = true;
        return 0;
    }

    float dist_to_map_edge[3][2];
    bool need_move = false;
    for(int i = 0; i < 3; i++)
    {
        dist_to_map_edge[i][0] = std::fabs(static_cast<float>(pos_lidar(i)) - local_map_points_.vertex_min[i]);
        dist_to_map_edge[i][1] = std::fabs(static_cast<float>(pos_lidar(i)) - local_map_points_.vertex_max[i]);
        if(dist_to_map_edge[i][0] <= cfg_.mov_threshold * cfg_.det_range ||
           dist_to_map_edge[i][1] <= cfg_.mov_threshold * cfg_.det_range)
        {
            need_move = true;
        }
    }
    if(!need_move)
        return 0;

    BoxPointType new_local_map_points = local_map_points_;
    BoxPointType tmp_boxpoints{};
    const float mov_dist = static_cast<float>(std::max(
        (cfg_.cube_len - 2.0 * cfg_.mov_threshold * cfg_.det_range) * 0.5 * 0.9,
        static_cast<double>(cfg_.det_range * (cfg_.mov_threshold - 1.0f))));
    for(int i = 0; i < 3; i++)
    {
        tmp_boxpoints = local_map_points_;
        if(dist_to_map_edge[i][0] <= cfg_.mov_threshold * cfg_.det_range)
        {
            new_local_map_points.vertex_max[i] -= mov_dist;
            new_local_map_points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = local_map_points_.vertex_max[i] - mov_dist;
            cub_needrm_.push_back(tmp_boxpoints);
        }
        else if(dist_to_map_edge[i][1] <= cfg_.mov_threshold * cfg_.det_range)
        {
            new_local_map_points.vertex_max[i] += mov_dist;
            new_local_map_points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = local_map_points_.vertex_min[i] + mov_dist;
            cub_needrm_.push_back(tmp_boxpoints);
        }
    }
    local_map_points_ = new_local_map_points;

    PointVector points_history;
    ikdtree_.acquire_removed_points(points_history);

    int delete_counter = 0;
    const double delete_begin = omp_get_wtime();
    if(!cub_needrm_.empty())
        delete_counter = ikdtree_.Delete_Point_Boxes(cub_needrm_);
    delete_time_sec = omp_get_wtime() - delete_begin;
    return delete_counter;
}

void IkdTreeMapBackend::prepareMatchBatch(size_t num_points)
{
    nearest_points_.resize(num_points);
    selected_surf_cache_.assign(num_points, 1);
}

MapMatchResult IkdTreeMapBackend::matchPoint(size_t idx,
                                             const Eigen::Vector3d& p_lidar,
                                             const Eigen::Vector3d& p_world,
                                             const MapMatchContext& ctx)
{
    MapMatchResult result;
    if(idx >= nearest_points_.size() || idx >= selected_surf_cache_.size())
        return result;

    PointType point_world;
    point_world.x = static_cast<float>(p_world(0));
    point_world.y = static_cast<float>(p_world(1));
    point_world.z = static_cast<float>(p_world(2));

    std::vector<float> pointSearchSqDis(NUM_MATCH_POINTS);
    PointVector& points_near = nearest_points_[idx];

    if(ctx.converge)
    {
        ikdtree_.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near, pointSearchSqDis);
        selected_surf_cache_[idx] =
            points_near.size() < NUM_MATCH_POINTS
                ? 0
                : (pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5.0f ? 0 : 1);
    }

    if(!selected_surf_cache_[idx])
        return result;

    VF(4) pabcd;
    selected_surf_cache_[idx] = 0;
    if(esti_plane(pabcd, points_near, 0.1f))
    {
        const float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y +
                          pabcd(2) * point_world.z + pabcd(3);
        const float s = static_cast<float>(1.0 - 0.9 * std::fabs(pd2) / std::sqrt(p_lidar.norm()));
        if(s > 0.9f)
        {
            selected_surf_cache_[idx] = 1;
            result.valid = true;
            result.normal = Eigen::Vector3d(pabcd(0), pabcd(1), pabcd(2));
            result.pd2 = static_cast<double>(pd2);
            result.weight = 1.0;
            result.is_weighted = false;
        }
    }
    return result;
}

int IkdTreeMapBackend::insertPoints(const PointCloudXYZI& /*cloud_body*/,
                                    const PointCloudXYZI& cloud_world,
                                    const MapInsertContext& ctx,
                                    int& added_point_count,
                                    double& incremental_time_sec)
{
    const size_t num_pts = cloud_world.points.size();
    PointVector point_to_add;
    PointVector point_no_need_downsample;
    point_to_add.reserve(num_pts);
    point_no_need_downsample.reserve(num_pts);

    for(size_t i = 0; i < num_pts; i++)
    {
        if(i < nearest_points_.size() && !nearest_points_[i].empty() && ctx.ekf_inited)
        {
            const PointVector& points_near = nearest_points_[i];
            bool need_add = true;
            PointType mid_point;
            const double voxel = cfg_.filter_size_map_min;
            mid_point.x = static_cast<float>(std::floor(cloud_world.points[i].x / voxel) * voxel + 0.5 * voxel);
            mid_point.y = static_cast<float>(std::floor(cloud_world.points[i].y / voxel) * voxel + 0.5 * voxel);
            mid_point.z = static_cast<float>(std::floor(cloud_world.points[i].z / voxel) * voxel + 0.5 * voxel);
            const float dist = calc_dist(cloud_world.points[i], mid_point);
            if(std::fabs(points_near[0].x - mid_point.x) > 0.5 * voxel &&
               std::fabs(points_near[0].y - mid_point.y) > 0.5 * voxel &&
               std::fabs(points_near[0].z - mid_point.z) > 0.5 * voxel)
            {
                point_no_need_downsample.push_back(cloud_world.points[i]);
                continue;
            }
            for(int readd_i = 0; readd_i < NUM_MATCH_POINTS; readd_i++)
            {
                if(points_near.size() < NUM_MATCH_POINTS)
                    break;
                if(calc_dist(points_near[readd_i], mid_point) < dist)
                {
                    need_add = false;
                    break;
                }
            }
            if(need_add)
                point_to_add.push_back(cloud_world.points[i]);
        }
        else
        {
            point_to_add.push_back(cloud_world.points[i]);
        }
    }

    const double st_time = omp_get_wtime();
    const int voxel_ops = ikdtree_.Add_Points(point_to_add, true);
    ikdtree_.Add_Points(point_no_need_downsample, false);
    added_point_count = static_cast<int>(point_to_add.size() + point_no_need_downsample.size());
    incremental_time_sec = omp_get_wtime() - st_time;
    return (DOWNSAMPLE_SWITCH ? voxel_ops : static_cast<int>(point_to_add.size())) +
           static_cast<int>(point_no_need_downsample.size());
}

void IkdTreeMapBackend::reset(const PointVector& clean_odom_points)
{
    ikdtree_.ResetTree(clean_odom_points);
    localmap_initialized_ = false;
}

void IkdTreeMapBackend::extractMapPoints(PointCloudXYZI& out_cloud)
{
    PointVector().swap(ikdtree_.PCL_Storage);
    ikdtree_.flatten(ikdtree_.Root_Node, ikdtree_.PCL_Storage, NOT_RECORD);
    out_cloud.clear();
    out_cloud.points = ikdtree_.PCL_Storage;
}

size_t IkdTreeMapBackend::validCount() const
{
    const int n = ikdtree_.validnum();
    return n > 0 ? static_cast<size_t>(n) : 0;
}

size_t IkdTreeMapBackend::totalSize() const
{
    const int n = ikdtree_.size();
    return n > 0 ? static_cast<size_t>(n) : 0;
}

}  // namespace fast_lio
