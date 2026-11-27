#ifndef FAST_LIO_VOXEL_SELECT_HPP
#define FAST_LIO_VOXEL_SELECT_HPP

#include <common_lib.h>
#include <cmath>
#include <cstdint>
#include <unordered_set>

namespace pgo
{
struct VoxelKey
{
    std::int64_t x;
    std::int64_t y;
    std::int64_t z;

    bool operator==(const VoxelKey& other) const
    {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct VoxelKeyHash
{
    std::size_t operator()(const VoxelKey& key) const
    {
        std::size_t seed = std::hash<std::int64_t>{}(key.x);
        seed ^= std::hash<std::int64_t>{}(key.y) + 0x9e3779b9U +
                (seed << 6U) + (seed >> 2U);
        seed ^= std::hash<std::int64_t>{}(key.z) + 0x9e3779b9U +
                (seed << 6U) + (seed >> 2U);
        return seed;
    }
};

inline pcl::PointCloud<PointType>::Ptr voxelSelect(
    const pcl::PointCloud<PointType>::ConstPtr& input, const double leaf_size)
{
    pcl::PointCloud<PointType>::Ptr output(new pcl::PointCloud<PointType>());
    if(!input || input -> empty())
    {
        return output;
    }
    if(leaf_size <= 0.0)
    {
        *output = *input;
        return output;
    }

    output -> reserve(input -> size());
    std::unordered_set<VoxelKey, VoxelKeyHash> occupied_voxels;
    occupied_voxels.reserve(input -> size());
    const double inverse_leaf = 1.0 / leaf_size;
    for(const PointType& point : input -> points)
    {
        if(!std::isfinite(point.x) || !std::isfinite(point.y) ||
           !std::isfinite(point.z))
        {
            continue;
        }

        const VoxelKey key{
            static_cast<std::int64_t>(std::floor(point.x * inverse_leaf)),
            static_cast<std::int64_t>(std::floor(point.y * inverse_leaf)),
            static_cast<std::int64_t>(std::floor(point.z * inverse_leaf))
        };
        if(occupied_voxels.insert(key).second)
        {
            output -> push_back(point);
        }
    }
    output -> width = static_cast<std::uint32_t>(output -> size());
    output -> height = 1;
    output -> is_dense = true;
    return output;
}
} // namespace pgo

#endif // FAST_LIO_VOXEL_SELECT_HPP
