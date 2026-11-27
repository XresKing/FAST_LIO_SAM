#ifndef FAST_LIO_SCAN_CONTEXT_HPP_
#define FAST_LIO_SCAN_CONTEXT_HPP_

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace pgo
{

struct ScanContextDescriptor
{
    static constexpr int kRings = 20;
    static constexpr int kSectors = 60;
    static constexpr double kMaxRadius = 60.0;
    static constexpr double kZOffset = 2.0;

    bool valid = false;
    Eigen::MatrixXd mat;
    Eigen::VectorXd ring_key;
};

template <typename PointT>
inline ScanContextDescriptor extractScanContext(
    const typename pcl::PointCloud<PointT>::ConstPtr& cloud,
    const Eigen::Matrix3d& roll_pitch_rot = Eigen::Matrix3d::Identity())
{
    ScanContextDescriptor desc;
    if(!cloud || cloud->empty())
        return desc;

    constexpr int R = ScanContextDescriptor::kRings;
    constexpr int S = ScanContextDescriptor::kSectors;
    desc.mat = Eigen::MatrixXd::Zero(R, S);

    std::size_t used_points = 0;
    for(const auto& pt : cloud->points)
    {
        if(!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
            continue;
        const Eigen::Vector3d p = roll_pitch_rot * Eigen::Vector3d(pt.x, pt.y, pt.z);
        const double range = std::hypot(p.x(), p.y());
        if(range < 0.5 || range >= ScanContextDescriptor::kMaxRadius)
            continue;

        double angle_deg = std::atan2(p.y(), p.x()) * (180.0 / M_PI);
        if(angle_deg < 0.0)
            angle_deg += 360.0;

        int ring_idx = static_cast<int>(std::floor((range / ScanContextDescriptor::kMaxRadius) * R));
        int sector_idx = static_cast<int>(std::floor((angle_deg / 360.0) * S));
        ring_idx = std::clamp(ring_idx, 0, R - 1);
        sector_idx = std::clamp(sector_idx, 0, S - 1);

        const double val = std::max(0.01, p.z() + ScanContextDescriptor::kZOffset);
        if(val > desc.mat(ring_idx, sector_idx))
        {
            desc.mat(ring_idx, sector_idx) = val;
        }
        ++used_points;
    }

    if(used_points < 20)
        return desc;

    desc.ring_key = desc.mat.rowwise().mean();
    desc.valid = true;
    return desc;
}

inline double computeScanContextDistance(
    const ScanContextDescriptor& query,
    const ScanContextDescriptor& candidate,
    double& out_yaw_rad)
{
    out_yaw_rad = 0.0;
    if(!query.valid || !candidate.valid ||
       query.mat.rows() != candidate.mat.rows() ||
       query.mat.cols() != candidate.mat.cols())
    {
        return 1.0;
    }

    const int S = static_cast<int>(query.mat.cols());
    double best_dist = 1.0;
    int best_shift = 0;

    // Precompute column norms
    Eigen::VectorXd q_norms(S);
    Eigen::VectorXd c_norms(S);
    for(int s = 0; s < S; ++s)
    {
        q_norms(s) = query.mat.col(s).norm();
        c_norms(s) = candidate.mat.col(s).norm();
    }

    for(int shift = 0; shift < S; ++shift)
    {
        double sum_cos = 0.0;
        int valid_cols = 0;
        for(int s = 0; s < S; ++s)
        {
            const int cs = (s + shift) % S;
            if(q_norms(s) < 1e-6 || c_norms(cs) < 1e-6)
                continue;
            const double cos_sim = query.mat.col(s).dot(candidate.mat.col(cs)) /
                                   (q_norms(s) * c_norms(cs));
            sum_cos += std::clamp(cos_sim, -1.0, 1.0);
            ++valid_cols;
        }
        if(valid_cols == 0)
            continue;
        const double dist = 1.0 - (sum_cos / static_cast<double>(valid_cols));
        if(dist < best_dist)
        {
            best_dist = dist;
            best_shift = shift;
        }
    }

    // Best shift means candidate column (s + shift) matches query column s -> yaw_a_from_b
    out_yaw_rad = static_cast<double>(best_shift) * (2.0 * M_PI / static_cast<double>(S));
    if(out_yaw_rad > M_PI)
        out_yaw_rad -= 2.0 * M_PI;
    return best_dist;
}

} // namespace pgo

#endif // FAST_LIO_SCAN_CONTEXT_HPP_
