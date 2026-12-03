#ifndef FAST_LIO_PGO_MAP_IO_HPP
#define FAST_LIO_PGO_MAP_IO_HPP

#include "pose_graph.hpp"
#include "voxel_select.hpp"
#include <pcl/io/pcd_io.h>
#include <filesystem>
#include <stdexcept>

namespace pgo
{
// Same active-session map for publication and final PCD export. Archived
// sessions are transformed into the active map frame using world_from_session.
inline pcl::PointCloud<PointType>::Ptr buildGlobalMap(const PgoSnapshot& snapshot, double voxel_leaf)
{
    if(snapshot.keyframes.size() != snapshot.optimized_poses.size())
    {
        throw std::invalid_argument("PGO keyframe and optimized-pose counts differ");
    }
    if(!std::isfinite(voxel_leaf) || voxel_leaf < 0.0)
    {
        throw std::invalid_argument("PGO map voxel size must be finite and nonnegative");
    }
    pcl::PointCloud<PointType>::Ptr cloud(new pcl::PointCloud<PointType>());
    cloud -> header.frame_id = "map";
    const Eigen::Isometry3d active_from_world = snapshot.world_from_session.inverse();
    for(const auto& session : snapshot.archived_sessions)
    {
        if(session.clouds.size() != session.poses.size())
            continue;
        const Eigen::Isometry3d active_from_session =
            active_from_world * session.world_from_session;
        for(std::size_t i = 0; i < session.clouds.size(); ++i)
        {
            const auto& local_cloud = session.clouds[i];
            if(!local_cloud)
                continue;
            const Eigen::Isometry3d active_T_kf = active_from_session * session.poses[i];
            if(!active_T_kf.matrix().allFinite())
                continue;
            for(const PointType& point : local_cloud -> points)
            {
                const Eigen::Vector3d xyz = active_T_kf * Eigen::Vector3d(point.x, point.y, point.z);
                if(!xyz.allFinite())
                    continue;
                PointType world = point;
                world.x = xyz.x();
                world.y = xyz.y();
                world.z = xyz.z();
                cloud -> push_back(world);
            }
        }
    }
    for(std::size_t i = 0; i < snapshot.keyframes.size(); ++i)
    {
        const auto& local_cloud = snapshot.keyframes[i].cloud_lidar;
        const auto& pose = snapshot.optimized_poses[i];
        if(!pose.matrix().allFinite())
        {
            throw std::invalid_argument("PGO map contains a nonfinite optimized pose");
        }
        if(!local_cloud)
        {
            continue;
        }
        for(const PointType& point : local_cloud -> points)
        {
            const Eigen::Vector3d xyz = pose * Eigen::Vector3d(point.x, point.y, point.z);
            if(!xyz.allFinite())
            {
                continue;
            }
            PointType world = point;
            world.x = xyz.x();
            world.y = xyz.y();
            world.z = xyz.z();
            cloud -> push_back(world);
        }
    }
    if(voxel_leaf > 0.0 && !cloud -> empty())
    {
        cloud = voxelSelect(cloud, voxel_leaf);
    }
    cloud -> header.frame_id = "map";
    cloud -> is_dense = true;
    return cloud;
}

// Returns the saved point count. Failure is reported to the caller, never as a
// successful empty export. The configured destination is replaced on success.
inline std::size_t saveGlobalMapPcd(const PgoSnapshot& snapshot, double voxel_leaf, const std::string& destination)
{
    const std::filesystem::path path(destination);
    if(destination.empty() || !path.is_absolute() || path.filename().empty())
    {
        throw std::invalid_argument("PGO PCD destination must be an absolute file path");
    }
    const auto cloud = buildGlobalMap(snapshot, voxel_leaf);
    if(cloud -> empty())
    {
        throw std::runtime_error("PGO map has no finite points to save");
    }
    std::filesystem::create_directories(path.parent_path());
    if(pcl::io::savePCDFileBinary(path.string(), *cloud) != 0)
    {
        throw std::runtime_error("Failed to write PGO PCD: " + path.string());
    }
    return cloud -> size();
}
} // namespace pgo

#endif // FAST_LIO_PGO_MAP_IO_HPP