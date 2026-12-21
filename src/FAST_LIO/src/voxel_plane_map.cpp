#include "voxel_plane_map.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <omp.h>
#include <utility>

namespace fast_lio {

namespace {

constexpr double kPi = 3.14159265358979323846;

std::vector<Eigen::Vector3d> extractInsertPointsLidar(const VoxelMapConfig& cfg,
                                                      const PointCloudXYZI& cloud_body,
                                                      const MapInsertContext& ctx) {
    const PointCloudXYZI& src =
        (cfg.use_dense_insert && ctx.dense_body != nullptr &&
         !ctx.dense_body->points.empty())
            ? *ctx.dense_body
            : cloud_body;
    const size_t n = src.points.size();
    const size_t cap = cfg.max_insert_points;
    const size_t stride =
        (cap > 0 && n > cap) ? std::max<size_t>(1, n / cap) : 1;

    std::vector<Eigen::Vector3d> pts_lidar;
    pts_lidar.reserve((n + stride - 1) / stride);
    for(size_t i = 0; i < n; i += stride)
    {
        const auto& pt = src.points[i];
        pts_lidar.emplace_back(pt.x, pt.y, pt.z);
    }
    return pts_lidar;
}

inline Eigen::Matrix3d skewSymmetric(const Eigen::Vector3d& v) noexcept {
    Eigen::Matrix3d m;
    m << 0.0, -v.z(), v.y(),
         v.z(), 0.0, -v.x(),
        -v.y(), v.x(), 0.0;
    return m;
}

inline int octantIndex(const Eigen::Vector3d& p_world,
                       const Eigen::Vector3d& voxel_center) noexcept {
    int idx = 0;
    if(p_world.x() > voxel_center.x()) idx |= 1;
    if(p_world.y() > voxel_center.y()) idx |= 2;
    if(p_world.z() > voxel_center.z()) idx |= 4;
    return idx;
}

inline void freeTempPoints(std::vector<CompactPointWithCov>& pts) noexcept {
    std::vector<CompactPointWithCov>().swap(pts);
}

inline void ensurePlaneAllocated(OctoTreeNode& node) {
    if(!node.plane)
        node.plane = std::make_unique<VoxelPlane>();
}

void collectPlaneCentersRecursive(const OctoTreeNode* node, PointCloudXYZI& out_cloud) {
    if(!node) return;
    if(node->state == NodeState::kInternalSplit)
    {
        for(const auto& child : node->leaves)
        {
            if(child)
                collectPlaneCentersRecursive(child.get(), out_cloud);
        }
        return;
    }
    if(node->plane && node->plane->is_plane)
    {
        PointType pt;
        pt.x = static_cast<float>(node->plane->center.x());
        pt.y = static_cast<float>(node->plane->center.y());
        pt.z = static_cast<float>(node->plane->center.z());
        pt.normal_x = static_cast<float>(node->plane->normal.x());
        pt.normal_y = static_cast<float>(node->plane->normal.y());
        pt.normal_z = static_cast<float>(node->plane->normal.z());
        pt.intensity = static_cast<float>(node->layer);
        out_cloud.points.push_back(pt);
    }
}

size_t countValidPlanesRecursive(const OctoTreeNode* node) noexcept {
    if(!node) return 0;
    if(node->state == NodeState::kInternalSplit)
    {
        size_t cnt = 0;
        for(const auto& child : node->leaves)
        {
            if(child)
                cnt += countValidPlanesRecursive(child.get());
        }
        return cnt;
    }
    return (node->plane && node->plane->is_plane) ? 1U : 0U;
}

}  // namespace

int VoxelMapConfig::minPointsForLayer(int layer) const noexcept {
    if(min_points_for_plane.empty()) return 5;
    const size_t idx = static_cast<size_t>(std::max(0, layer));
    return idx < min_points_for_plane.size() ? min_points_for_plane[idx]
                                             : min_points_for_plane.back();
}

double VoxelMapConfig::evalThreshForLayer(int layer) const noexcept {
    if(plane_eval_thresh.empty()) return 0.01;
    const size_t idx = static_cast<size_t>(std::max(0, layer));
    return idx < plane_eval_thresh.size() ? plane_eval_thresh[idx]
                                          : plane_eval_thresh.back();
}

double VoxelMapConfig::minLambda2ForLayer(int layer) const noexcept {
    if(plane_min_lambda2.empty()) return 0.001;
    const size_t idx = static_cast<size_t>(std::max(0, layer));
    return idx < plane_min_lambda2.size() ? plane_min_lambda2[idx]
                                          : plane_min_lambda2.back();
}

void CompactPointWithCov::setCov(const Eigen::Matrix3d& cov) noexcept {
    cov_upper[0] = static_cast<float>(cov(0, 0));
    cov_upper[1] = static_cast<float>(0.5 * (cov(0, 1) + cov(1, 0)));
    cov_upper[2] = static_cast<float>(0.5 * (cov(0, 2) + cov(2, 0)));
    cov_upper[3] = static_cast<float>(cov(1, 1));
    cov_upper[4] = static_cast<float>(0.5 * (cov(1, 2) + cov(2, 1)));
    cov_upper[5] = static_cast<float>(cov(2, 2));
}

Eigen::Matrix3d CompactPointWithCov::cov() const noexcept {
    Eigen::Matrix3d m;
    m(0, 0) = cov_upper[0];
    m(0, 1) = m(1, 0) = cov_upper[1];
    m(0, 2) = m(2, 0) = cov_upper[2];
    m(1, 1) = cov_upper[3];
    m(1, 2) = m(2, 1) = cov_upper[4];
    m(2, 2) = cov_upper[5];
    return m;
}

VoxelPlaneMap::VoxelPlaneMap(const VoxelMapConfig& cfg)
    : cfg_(cfg)
{
    cfg_.max_layer = std::clamp(cfg_.max_layer, 0, 3);
    if(cfg_.voxel_size <= 0.0) cfg_.voxel_size = 0.8;
    if(cfg_.max_points_size < 10) cfg_.max_points_size = 50;
    if(cfg_.refit_stride < 1) cfg_.refit_stride = 1;
}

Eigen::Matrix3d VoxelPlaneMap::computeLidarPointCov(const Eigen::Vector3d& p_lidar,
                                                    double range_sigma,
                                                    double bearing_sigma_rad)
{
    const double r_var = range_sigma * range_sigma;
    const double d = p_lidar.norm();
    if(d < 1e-6)
        return r_var * Eigen::Matrix3d::Identity();

    const Eigen::Vector3d omega = p_lidar / d;
    const double sigma_t = d * bearing_sigma_rad;
    const double t_var = sigma_t * sigma_t;
    return t_var * Eigen::Matrix3d::Identity() +
           (r_var - t_var) * (omega * omega.transpose());
}

Eigen::Matrix3d VoxelPlaneMap::propagateWorldPointCov(
    const Eigen::Vector3d& p_lidar,
    const Eigen::Matrix3d& R_wi,
    const Eigen::Matrix3d& R_il,
    const Eigen::Vector3d& t_il,
    const Eigen::Matrix3d& cov_lidar,
    const Eigen::Matrix<double, 6, 6>& P_pose)
{
    const Eigen::Vector3d p_imu = R_il * p_lidar + t_il;
    const Eigen::Matrix3d R_wl = R_wi * R_il;

    Eigen::Matrix<double, 3, 6> J_T;
    J_T.leftCols<3>() = Eigen::Matrix3d::Identity();
    J_T.rightCols<3>() = -R_wi * skewSymmetric(p_imu);

    Eigen::Matrix3d cov_world =
        R_wl * cov_lidar * R_wl.transpose() + J_T * P_pose * J_T.transpose();
    return 0.5 * (cov_world + cov_world.transpose());
}

bool VoxelPlaneMap::fitPlaneWithCov(const Eigen::Vector3d& node_center,
                                    const std::vector<CompactPointWithCov>& pts,
                                    double eval_thresh,
                                    double min_lambda2,
                                    double flatness_ratio,
                                    VoxelPlane& out_plane)
{
    out_plane.is_plane = false;
    const size_t n_pts = pts.size();
    if(n_pts < 3)
        return false;

    const double inv_n = 1.0 / static_cast<double>(n_pts);
    Eigen::Vector3d q_local = Eigen::Vector3d::Zero();
    for(const auto& pt : pts)
        q_local += pt.p_local.cast<double>();
    q_local *= inv_n;

    Eigen::Matrix3d scatter = Eigen::Matrix3d::Zero();
    for(const auto& pt : pts)
    {
        const Eigen::Vector3d d = pt.p_local.cast<double>() - q_local;
        scatter.noalias() += d * d.transpose();
    }
    scatter *= inv_n;
    scatter = 0.5 * (scatter + scatter.transpose());

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(scatter);
    if(eig.info() != Eigen::Success)
        return false;

    const Eigen::Vector3d evals = eig.eigenvalues();
    const double lambda3 = evals(0);
    const double lambda2 = evals(1);
    const double lambda1 = evals(2);

    if(lambda3 >= eval_thresh || lambda2 <= min_lambda2 ||
       (lambda3 / lambda2) >= flatness_ratio ||
       (lambda2 - lambda3) <= 1e-6 || (lambda1 - lambda3) <= 1e-6)
    {
        return false;
    }

    const Eigen::Vector3d u3 = eig.eigenvectors().col(0);
    const Eigen::Vector3d u2 = eig.eigenvectors().col(1);
    const Eigen::Vector3d u1 = eig.eigenvectors().col(2);

    Eigen::Matrix3d U;
    U.col(0) = u1;
    U.col(1) = u2;
    U.col(2) = u3;

    const Eigen::Matrix3d S_u1 = u1 * u3.transpose() + u3 * u1.transpose();
    const Eigen::Matrix3d S_u2 = u2 * u3.transpose() + u3 * u2.transpose();
    const double scale1 = inv_n / (lambda3 - lambda1);
    const double scale2 = inv_n / (lambda3 - lambda2);

    Eigen::Matrix<double, 6, 6> plane_var = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 3> G_k = Eigen::Matrix<double, 6, 3>::Zero();
    G_k.bottomRows<3>() = inv_n * Eigen::Matrix3d::Identity();

    Eigen::Matrix3d M_k = Eigen::Matrix3d::Zero();
    for(const auto& pt : pts)
    {
        const Eigen::Vector3d d_k = pt.p_local.cast<double>() - q_local;
        M_k.row(0) = scale1 * (d_k.transpose() * S_u1);
        M_k.row(1) = scale2 * (d_k.transpose() * S_u2);
        G_k.topRows<3>().noalias() = U * M_k;

        const Eigen::Matrix3d cov_k = pt.cov();
        plane_var.noalias() += G_k * cov_k * G_k.transpose();
    }

    out_plane.center = node_center + q_local;
    out_plane.normal = u3;
    out_plane.d = -out_plane.normal.dot(out_plane.center);
    plane_var = 0.5 * (plane_var + plane_var.transpose());
    out_plane.plane_var = plane_var.cast<float>();
    out_plane.evals = Eigen::Vector3f(static_cast<float>(lambda3),
                                      static_cast<float>(lambda2),
                                      static_cast<float>(lambda1));
    out_plane.radius = static_cast<float>(std::sqrt(std::max(lambda1, 0.0)));
    out_plane.points_size = static_cast<uint16_t>(std::min<size_t>(n_pts, 65535));
    out_plane.is_plane = true;
    return true;
}

bool VoxelPlaneMap::fitPlaneFromMoments(const Eigen::Vector3d& node_center,
                                        const PlaneMoments& moments,
                                        double eval_thresh,
                                        double min_lambda2,
                                        double flatness_ratio,
                                        VoxelPlane& out_plane)
{
    out_plane.is_plane = false;
    if(moments.count < 3)
        return false;

    const double N = static_cast<double>(moments.count);
    const double inv_n = 1.0 / N;
    const Eigen::Vector3d q_local = moments.sum_p * inv_n;

    Eigen::Matrix3d scatter = moments.sum_pp * inv_n - q_local * q_local.transpose();
    scatter = 0.5 * (scatter + scatter.transpose());

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(scatter);
    if(eig.info() != Eigen::Success)
        return false;

    const Eigen::Vector3d evals = eig.eigenvalues();
    const double lambda3 = std::max(0.0, evals(0));
    const double lambda2 = evals(1);
    const double lambda1 = evals(2);

    if(lambda3 >= eval_thresh || lambda2 <= min_lambda2 ||
       (lambda3 / lambda2) >= flatness_ratio ||
       (lambda2 - lambda3) <= 1e-6 || (lambda1 - lambda3) <= 1e-6)
    {
        return false;
    }

    const Eigen::Vector3d u3 = eig.eigenvectors().col(0);
    const Eigen::Vector3d u2 = eig.eigenvectors().col(1);
    const Eigen::Vector3d u1 = eig.eigenvectors().col(2);

    Eigen::Matrix3d U;
    U.col(0) = u1;
    U.col(1) = u2;
    U.col(2) = u3;

    const Eigen::Matrix3d avg_cov = 0.5 * inv_n * (moments.sum_cov + moments.sum_cov.transpose());
    const Eigen::Matrix3d C = U.transpose() * avg_cov * U;
    const double lam[2] = {lambda1, lambda2};
    const double gap[2] = {lambda3 - lambda1, lambda3 - lambda2};

    Eigen::Matrix3d D = Eigen::Matrix3d::Zero();
    for(int m = 0; m < 2; ++m)
    {
        for(int l = 0; l < 2; ++l)
        {
            const double num = (m == l ? lam[m] * C(2, 2) : 0.0) + lambda3 * C(m, l);
            D(m, l) = inv_n * num / (gap[m] * gap[l]);
        }
    }

    Eigen::Matrix<double, 6, 6> plane_var = Eigen::Matrix<double, 6, 6>::Zero();
    plane_var.topLeftCorner<3, 3>() = U * D * U.transpose();
    plane_var.bottomRightCorner<3, 3>() = inv_n * avg_cov;
    plane_var = 0.5 * (plane_var + plane_var.transpose());

    out_plane.center = node_center + q_local;
    out_plane.normal = u3;
    out_plane.d = -out_plane.normal.dot(out_plane.center);
    out_plane.plane_var = plane_var.cast<float>();
    out_plane.evals = Eigen::Vector3f(static_cast<float>(lambda3),
                                      static_cast<float>(lambda2),
                                      static_cast<float>(lambda1));
    out_plane.radius = static_cast<float>(std::sqrt(std::max(lambda1, 0.0)));
    out_plane.points_size = static_cast<uint16_t>(std::min<uint32_t>(moments.count, 65535U));
    out_plane.is_plane = true;
    return true;
}

VoxelKey VoxelPlaneMap::computeRootKey(const Eigen::Vector3d& p_world) const noexcept {
    return VoxelKey{
        static_cast<int32_t>(std::floor(p_world.x() / cfg_.voxel_size)),
        static_cast<int32_t>(std::floor(p_world.y() / cfg_.voxel_size)),
        static_cast<int32_t>(std::floor(p_world.z() / cfg_.voxel_size))};
}

Eigen::Vector3d VoxelPlaneMap::computeRootCenter(const VoxelKey& key) const noexcept {
    return Eigen::Vector3d((static_cast<double>(key.x) + 0.5) * cfg_.voxel_size,
                           (static_cast<double>(key.y) + 0.5) * cfg_.voxel_size,
                           (static_cast<double>(key.z) + 0.5) * cfg_.voxel_size);
}

void VoxelPlaneMap::splitNode(OctoTreeNode& node, bool allow_freeze) {
    const uint8_t child_layer = static_cast<uint8_t>(node.layer + 1);
    const float child_quarter = 0.5f * node.quarter_length;

    auto get_or_create_child = [&](int c) -> OctoTreeNode& {
        if(!node.leaves[c])
        {
            auto child = std::make_unique<OctoTreeNode>();
            child->layer = child_layer;
            child->quarter_length = child_quarter;
            child->voxel_center = node.voxel_center;
            child->voxel_center.x() += (c & 1) ? node.quarter_length : -node.quarter_length;
            child->voxel_center.y() += (c & 2) ? node.quarter_length : -node.quarter_length;
            child->voxel_center.z() += (c & 4) ? node.quarter_length : -node.quarter_length;
            node.leaves[c] = std::move(child);
        }
        return *node.leaves[c];
    };

    const bool keep_child_pts = static_cast<int>(child_layer) < cfg_.max_layer;
    for(const auto& pt : node.temp_points)
    {
        const Eigen::Vector3d p_world = node.voxel_center + pt.p_local.cast<double>();
        const int idx = octantIndex(p_world, node.voxel_center);
        OctoTreeNode& child = get_or_create_child(idx);
        const Eigen::Vector3d p_rel = p_world - child.voxel_center;
        const Eigen::Matrix3d cov_w = pt.cov();
        child.moments.addPoint(p_rel, cov_w);
        if(keep_child_pts)
        {
            CompactPointWithCov shifted = pt;
            shifted.p_local = p_rel.cast<float>();
            child.temp_points.push_back(shifted);
        }
        if(child.total_points < std::numeric_limits<uint16_t>::max())
            child.total_points++;
        if(child.new_points_since_fit < std::numeric_limits<uint16_t>::max())
            child.new_points_since_fit++;
    }

    node.state = NodeState::kInternalSplit;
    node.plane.reset();
    freeTempPoints(node.temp_points);

    for(auto& child_ptr : node.leaves)
    {
        if(!child_ptr) continue;
        OctoTreeNode& child = *child_ptr;
        const int min_pts = cfg_.minPointsForLayer(child.layer);
        if(static_cast<int>(child.moments.count) < min_pts)
            continue;

        VoxelPlane candidate;
        if(fitPlaneFromMoments(child.voxel_center, child.moments,
                               cfg_.evalThreshForLayer(child.layer),
                               cfg_.minLambda2ForLayer(child.layer),
                               cfg_.plane_flatness_ratio, candidate))
        {
            ensurePlaneAllocated(child);
            *child.plane = candidate;
            child.new_points_since_fit = 0;
            freeTempPoints(child.temp_points);
            if(allow_freeze && static_cast<int>(child.total_points) >= cfg_.max_points_size)
                child.state = NodeState::kFrozenPlane;
            else
                child.state = NodeState::kLeafPlane;
        }
        else if(static_cast<int>(child.layer) < cfg_.max_layer)
        {
            splitNode(child, allow_freeze);
        }
        else
        {
            child.new_points_since_fit = 0;
            child.state = NodeState::kLeafNonPlanar;
            freeTempPoints(child.temp_points);
        }
    }
}

void VoxelPlaneMap::insertPointIntoNode(OctoTreeNode& node,
                                        const Eigen::Vector3d& p_world,
                                        const Eigen::Matrix3d& cov_world,
                                        bool allow_freeze)
{
    if(node.state == NodeState::kInternalSplit)
    {
        const int idx = octantIndex(p_world, node.voxel_center);
        if(!node.leaves[idx])
        {
            auto child = std::make_unique<OctoTreeNode>();
            child->layer = static_cast<uint8_t>(node.layer + 1);
            child->quarter_length = 0.5f * node.quarter_length;
            child->voxel_center = node.voxel_center;
            child->voxel_center.x() += (idx & 1) ? node.quarter_length : -node.quarter_length;
            child->voxel_center.y() += (idx & 2) ? node.quarter_length : -node.quarter_length;
            child->voxel_center.z() += (idx & 4) ? node.quarter_length : -node.quarter_length;
            node.leaves[idx] = std::move(child);
        }
        insertPointIntoNode(*node.leaves[idx], p_world, cov_world, allow_freeze);
        return;
    }

    if(node.state == NodeState::kFrozenPlane ||
       (node.state == NodeState::kLeafNonPlanar &&
        static_cast<int>(node.total_points) >= cfg_.max_points_size))
    {
        return;
    }

    const Eigen::Vector3d p_rel = p_world - node.voxel_center;
    node.moments.addPoint(p_rel, cov_world);
    if(node.state == NodeState::kUninit && static_cast<int>(node.layer) < cfg_.max_layer)
    {
        CompactPointWithCov pt;
        pt.p_local = p_rel.cast<float>();
        pt.setCov(cov_world);
        node.temp_points.push_back(pt);
    }

    if(node.total_points < std::numeric_limits<uint16_t>::max())
        node.total_points++;
    if(node.new_points_since_fit < std::numeric_limits<uint16_t>::max())
        node.new_points_since_fit++;

    const int min_pts = cfg_.minPointsForLayer(node.layer);
    const double eval_thresh = cfg_.evalThreshForLayer(node.layer);
    const double min_lambda2 = cfg_.minLambda2ForLayer(node.layer);
    const bool at_cap = static_cast<int>(node.total_points) >= cfg_.max_points_size;

    if(node.state == NodeState::kUninit)
    {
        if(static_cast<int>(node.moments.count) < min_pts)
            return;

        VoxelPlane candidate;
        if(fitPlaneFromMoments(node.voxel_center, node.moments,
                               eval_thresh, min_lambda2, cfg_.plane_flatness_ratio,
                               candidate))
        {
            ensurePlaneAllocated(node);
            *node.plane = candidate;
            node.new_points_since_fit = 0;
            freeTempPoints(node.temp_points);
            node.state = (allow_freeze && at_cap) ? NodeState::kFrozenPlane
                                                   : NodeState::kLeafPlane;
        }
        else if(static_cast<int>(node.layer) < cfg_.max_layer)
        {
            splitNode(node, allow_freeze);
        }
        else
        {
            node.new_points_since_fit = 0;
            node.state = NodeState::kLeafNonPlanar;
            freeTempPoints(node.temp_points);
        }
        return;
    }

    if(node.state == NodeState::kLeafPlane)
    {
        if((allow_freeze && at_cap) ||
           static_cast<int>(node.new_points_since_fit) >= cfg_.refit_stride)
        {
            VoxelPlane candidate;
            if(fitPlaneFromMoments(node.voxel_center, node.moments,
                                   eval_thresh, min_lambda2, cfg_.plane_flatness_ratio,
                                   candidate))
            {
                ensurePlaneAllocated(node);
                *node.plane = candidate;
                node.new_points_since_fit = 0;
                node.state = (allow_freeze && at_cap) ? NodeState::kFrozenPlane
                                                       : NodeState::kLeafPlane;
            }
            else
            {
                node.new_points_since_fit = 0;
                node.state = NodeState::kLeafNonPlanar;
                node.plane.reset();
            }
        }
        return;
    }

    if(node.state == NodeState::kLeafNonPlanar)
    {
        if(static_cast<int>(node.new_points_since_fit) >= cfg_.refit_stride)
        {
            VoxelPlane candidate;
            if(fitPlaneFromMoments(node.voxel_center, node.moments,
                                   eval_thresh, min_lambda2, cfg_.plane_flatness_ratio,
                                   candidate))
            {
                ensurePlaneAllocated(node);
                *node.plane = candidate;
                node.new_points_since_fit = 0;
                node.state = (allow_freeze && at_cap) ? NodeState::kFrozenPlane
                                                       : NodeState::kLeafPlane;
            }
            else
            {
                node.new_points_since_fit = 0;
            }
        }
    }
}

void VoxelPlaneMap::dissolveMergedGroup(std::shared_ptr<MergedPlaneGroup> group)
{
    if(!group) return;
    for(const auto& k : group->member_keys)
    {
        auto it = root_map_.find(k);
        if(it != root_map_.end() && it->second.merged_group == group)
            it->second.merged_group.reset();
    }
}

void VoxelPlaneMap::tryUpdateOrMergeRoot(const VoxelKey& key,
                                         RootVoxelEntry& entry,
                                         const Eigen::Vector3d& p_world,
                                         const Eigen::Matrix3d& cov_world,
                                         bool allow_merge)
{
    if(!cfg_.enable_plane_merging || !allow_merge)
        return;

    OctoTreeNode& root = *entry.root;
    if(root.state == NodeState::kInternalSplit || root.state == NodeState::kLeafNonPlanar)
    {
        if(entry.merged_group)
            dissolveMergedGroup(entry.merged_group);
        return;
    }
    if(!root.plane || !root.plane->is_plane)
        return;

    // 1. If already part of a merged group, incrementally update it in O(1).
    if(entry.merged_group)
    {
        auto group = entry.merged_group;
        if(static_cast<int>(group->moments.count) < cfg_.max_merged_points)
        {
            group->moments.addPoint(p_world - group->anchor, cov_world);
            group->new_points_since_fit++;
            if(static_cast<int>(group->new_points_since_fit) >= cfg_.refit_stride)
            {
                VoxelPlane refit;
                if(fitPlaneFromMoments(group->anchor, group->moments,
                                       cfg_.evalThreshForLayer(0),
                                       cfg_.minLambda2ForLayer(0),
                                       cfg_.plane_flatness_ratio, refit))
                {
                    group->plane = refit;
                    group->new_points_since_fit = 0;
                }
                else
                {
                    dissolveMergedGroup(group);
                }
            }
        }
        return;
    }

    // 2. Otherwise search 6 face neighbors for a compatible coplanar root plane.
    const double cos_thresh = std::cos(cfg_.merge_angle_deg * kPi / 180.0);
    static constexpr int kOffsets[6][3] = {
        {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}
    };

    for(const auto& off : kOffsets)
    {
        const VoxelKey nk{key.x + off[0], key.y + off[1], key.z + off[2]};
        auto nit = root_map_.find(nk);
        if(nit == root_map_.end())
            continue;
        RootVoxelEntry& nbr = nit->second;
        if(!nbr.root || nbr.root->state == NodeState::kInternalSplit)
            continue;

        const VoxelPlane* n_plane = nullptr;
        if(nbr.merged_group && nbr.merged_group->plane.is_plane)
            n_plane = &nbr.merged_group->plane;
        else if(nbr.root->plane && nbr.root->plane->is_plane)
            n_plane = nbr.root->plane.get();
        if(!n_plane)
            continue;

        if(std::abs(root.plane->normal.dot(n_plane->normal)) < cos_thresh)
            continue;
        if(std::abs(root.plane->normal.dot(n_plane->center - root.plane->center)) > cfg_.merge_dist_m)
            continue;

        if(nbr.merged_group)
        {
            auto group = nbr.merged_group;
            if(static_cast<int>(group->moments.count + root.moments.count) > cfg_.max_merged_points)
                continue;
            PlaneMoments combined = group->moments;
            combined.mergeShifted(root.moments, root.voxel_center - group->anchor);
            VoxelPlane merged_plane;
            if(fitPlaneFromMoments(group->anchor, combined,
                                   cfg_.evalThreshForLayer(0),
                                   cfg_.minLambda2ForLayer(0),
                                   cfg_.plane_flatness_ratio, merged_plane))
            {
                group->moments = combined;
                group->plane = merged_plane;
                group->new_points_since_fit = 0;
                group->member_keys.push_back(key);
                entry.merged_group = group;
                return;
            }
        }
        else
        {
            if(static_cast<int>(nbr.root->moments.count + root.moments.count) > cfg_.max_merged_points)
                continue;
            auto group = std::make_shared<MergedPlaneGroup>();
            group->anchor = root.voxel_center;
            group->moments = root.moments;
            group->moments.mergeShifted(nbr.root->moments, nbr.root->voxel_center - group->anchor);
            if(fitPlaneFromMoments(group->anchor, group->moments,
                                   cfg_.evalThreshForLayer(0),
                                   cfg_.minLambda2ForLayer(0),
                                   cfg_.plane_flatness_ratio, group->plane))
            {
                group->member_keys.push_back(key);
                group->member_keys.push_back(nk);
                entry.merged_group = group;
                nbr.merged_group = group;
                return;
            }
        }
    }
}

int VoxelPlaneMap::insertPoints(const std::vector<Eigen::Vector3d>& pts_lidar,
                                const Eigen::Matrix3d& R_wi,
                                const Eigen::Vector3d& t_wi,
                                const Eigen::Matrix3d& R_il,
                                const Eigen::Vector3d& t_il,
                                const Eigen::Matrix<double, 6, 6>& P_pose_post,
                                uint32_t frame_id,
                                bool mu_valid,
                                double mu_min,
                                const Eigen::Vector3d& weak_trans_dir_world)
{
    if(cfg_.max_insert_pose_cov_trace > 0.0 &&
       P_pose_post.trace() > cfg_.max_insert_pose_cov_trace)
    {
        return 0;
    }

    const bool degraded_mu =
        mu_valid && cfg_.mu_freeze_thresh > 0.0 && mu_min < cfg_.mu_freeze_thresh;
    const bool allow_freeze = !degraded_mu;
    const bool allow_merge = !degraded_mu;

    Eigen::Matrix3d cov_inflate = Eigen::Matrix3d::Zero();
    if(degraded_mu && weak_trans_dir_world.squaredNorm() > 0.5)
    {
        const Eigen::Vector3d d = weak_trans_dir_world.normalized();
        const double ratio = std::max(mu_min / cfg_.mu_freeze_thresh,
                                      cfg_.mu_cov_inflate_min_ratio);
        const double extra_var = (1.0 / ratio - 1.0) *
                                 (cfg_.lidar_range_sigma * cfg_.lidar_range_sigma);
        if(extra_var > 0.0)
            cov_inflate = extra_var * (d * d.transpose());
    }

    const double bearing_rad = cfg_.lidar_bearing_sigma_deg * kPi / 180.0;
    int inserted = 0;

    for(const auto& p_l : pts_lidar)
    {
        if(!p_l.allFinite())
            continue;
        const Eigen::Vector3d p_imu = R_il * p_l + t_il;
        const Eigen::Vector3d p_w = R_wi * p_imu + t_wi;
        const Eigen::Matrix3d cov_l =
            computeLidarPointCov(p_l, cfg_.lidar_range_sigma, bearing_rad);
        Eigen::Matrix3d cov_w =
            propagateWorldPointCov(p_l, R_wi, R_il, t_il, cov_l, P_pose_post);
        if(degraded_mu)
            cov_w.noalias() += cov_inflate;

        const VoxelKey key = computeRootKey(p_w);
        auto it = root_map_.find(key);
        if(it == root_map_.end())
        {
            RootVoxelEntry entry;
            entry.root = std::make_unique<OctoTreeNode>();
            entry.root->layer = 0;
            entry.root->quarter_length = static_cast<float>(0.25 * cfg_.voxel_size);
            entry.root->voxel_center = computeRootCenter(key);
            entry.last_updated_frame = frame_id;
            it = root_map_.emplace(key, std::move(entry)).first;
        }
        else
        {
            it->second.last_updated_frame = frame_id;
        }
        insertPointIntoNode(*it->second.root, p_w, cov_w, allow_freeze);
        tryUpdateOrMergeRoot(key, it->second, p_w, cov_w, allow_merge);
        inserted++;
    }
    return inserted;
}

int VoxelPlaneMap::insertWorldPointsWithCov(const std::vector<Eigen::Vector3d>& pts_world,
                                            const std::vector<Eigen::Matrix3d>& covs_world,
                                            uint32_t frame_id,
                                            bool allow_freeze,
                                            bool allow_merge)
{
    const size_t n = std::min(pts_world.size(), covs_world.size());
    int inserted = 0;
    for(size_t i = 0; i < n; ++i)
    {
        const Eigen::Vector3d& p_w = pts_world[i];
        if(!p_w.allFinite())
            continue;
        const VoxelKey key = computeRootKey(p_w);
        auto it = root_map_.find(key);
        if(it == root_map_.end())
        {
            RootVoxelEntry entry;
            entry.root = std::make_unique<OctoTreeNode>();
            entry.root->layer = 0;
            entry.root->quarter_length = static_cast<float>(0.25 * cfg_.voxel_size);
            entry.root->voxel_center = computeRootCenter(key);
            entry.last_updated_frame = frame_id;
            it = root_map_.emplace(key, std::move(entry)).first;
        }
        else
        {
            it->second.last_updated_frame = frame_id;
        }
        insertPointIntoNode(*it->second.root, p_w, covs_world[i], allow_freeze);
        tryUpdateOrMergeRoot(key, it->second, p_w, covs_world[i], allow_merge);
        inserted++;
    }
    return inserted;
}

const OctoTreeNode* VoxelPlaneMap::findLeafNode(const OctoTreeNode* node,
                                                const Eigen::Vector3d& p_world) const noexcept
{
    while(node && node->state == NodeState::kInternalSplit)
    {
        const int idx = octantIndex(p_world, node->voxel_center);
        node = node->leaves[idx].get();
    }
    return node;
}

void VoxelPlaneMap::evaluatePlaneCandidate(const VoxelPlane& plane,
                                           uint8_t layer,
                                           double support_scale,
                                           const Eigen::Vector3d& p_lidar,
                                           const Eigen::Vector3d& p_world,
                                           const Eigen::Matrix3d& R_wi,
                                           const Eigen::Matrix3d& R_wl,
                                           const Eigen::Vector3d& p_imu,
                                           const Eigen::Matrix<double, 6, 6>& P_pose_curr,
                                           PlaneMatchResult& best,
                                           double& best_score) const
{
    if(!plane.is_plane)
        return;

    const double node_size = cfg_.voxel_size / static_cast<double>(1U << layer);
    const Eigen::Vector3d diff = p_world - plane.center;
    const double max_support =
        std::min(3.0 * std::max<double>(plane.radius, 0.1 * node_size),
                 support_scale * node_size);
    if(diff.squaredNorm() > max_support * max_support)
        return;

    const double pd2 = plane.normal.dot(diff);
    if(std::abs(pd2) > cfg_.max_match_residual)
        return;

    // Scalar-closed-form projection n_l^T * Sigma_p_lidar * n_l (zero 3x3 matmul!).
    const double d = p_lidar.norm();
    const double r_var = cfg_.lidar_range_sigma * cfg_.lidar_range_sigma;
    double sensor_var = r_var;
    if(d > 1e-6)
    {
        const double bearing_rad = cfg_.lidar_bearing_sigma_deg * kPi / 180.0;
        const double sigma_t = d * bearing_rad;
        const double t_var = sigma_t * sigma_t;
        const Eigen::Vector3d omega = p_lidar / d;
        const Eigen::Vector3d n_lidar = R_wl.transpose() * plane.normal;
        const double cos_inc = std::abs(n_lidar.dot(omega));
        sensor_var = t_var + (r_var - t_var) * (cos_inc * cos_inc);
        if(cfg_.min_incidence_cos > 0.0 && cos_inc < cfg_.min_incidence_cos)
        {
            const double ratio = cfg_.min_incidence_cos / std::max(cos_inc, 0.03);
            sensor_var *= ratio * ratio;
        }
    }

    Eigen::Matrix<double, 1, 6> J_nq;
    J_nq.leftCols<3>() = diff.transpose();
    J_nq.rightCols<3>() = -plane.normal.transpose();
    const double plane_var_proj =
        std::max(0.0, (J_nq * plane.plane_var.cast<double>() * J_nq.transpose())(0, 0));

    const double floor_var = cfg_.meas_sigma_floor * cfg_.meas_sigma_floor;
    const double meas_var = std::max(sensor_var + plane_var_proj + floor_var, floor_var);

    // Compute n^T * J_T = [n^T, (p_imu x (R_wi^T n))^T] without 3x6 matrices.
    Eigen::Matrix<double, 6, 1> j_pose;
    j_pose.head<3>() = plane.normal;
    j_pose.tail<3>() = p_imu.cross(R_wi.transpose() * plane.normal);
    const double pose_var_proj = std::max(0.0, j_pose.dot(P_pose_curr * j_pose));
    const double gate_var = meas_var + pose_var_proj;

    const double gate_bound =
        std::min(cfg_.max_match_residual, cfg_.match_sigma_multiplier * std::sqrt(gate_var));
    if(std::abs(pd2) > gate_bound)
        return;

    const double score = std::abs(pd2) / std::sqrt(meas_var);
    if(!best.valid || score < best_score)
    {
        best_score = score;
        best.valid = true;
        best.normal = plane.normal;
        best.center = plane.center;
        best.pd2 = pd2;
        best.meas_var = meas_var;
        best.gate_var = gate_var;
        best.matched_layer = layer;
    }
}

void VoxelPlaneMap::evaluateRootCandidate(const VoxelKey& key,
                                          const Eigen::Vector3d& p_lidar,
                                          const Eigen::Vector3d& p_world,
                                          const Eigen::Matrix3d& R_wi,
                                          const Eigen::Matrix3d& R_wl,
                                          const Eigen::Vector3d& p_imu,
                                          const Eigen::Matrix<double, 6, 6>& P_pose_curr,
                                          PlaneMatchResult& best,
                                          double& best_score) const
{
    const auto it = root_map_.find(key);
    if(it == root_map_.end())
        return;

    if(it->second.merged_group && it->second.merged_group->plane.is_plane)
    {
        evaluatePlaneCandidate(it->second.merged_group->plane, 0, 2.0,
                               p_lidar, p_world, R_wi, R_wl, p_imu,
                               P_pose_curr, best, best_score);
        return;
    }

    const OctoTreeNode* leaf = findLeafNode(it->second.root.get(), p_world);
    if(!leaf || !leaf->plane || !leaf->plane->is_plane)
        return;

    evaluatePlaneCandidate(*leaf->plane, leaf->layer, 1.5,
                           p_lidar, p_world, R_wi, R_wl, p_imu,
                           P_pose_curr, best, best_score);
}

PlaneMatchResult VoxelPlaneMap::matchPoint(const Eigen::Vector3d& p_lidar,
                                           const Eigen::Vector3d& p_world,
                                           const Eigen::Matrix3d& R_wi,
                                           const Eigen::Matrix3d& R_il,
                                           const Eigen::Vector3d& t_il,
                                           const Eigen::Matrix<double, 6, 6>& P_pose_curr) const
{
    PlaneMatchResult best;
    if(!p_lidar.allFinite() || !p_world.allFinite())
        return best;

    const Eigen::Matrix3d R_wl = R_wi * R_il;
    const Eigen::Vector3d p_imu = R_il * p_lidar + t_il;
    const VoxelKey primary = computeRootKey(p_world);
    double best_score = std::numeric_limits<double>::infinity();

    bool primary_exists = false;
    bool primary_nonplanar = false;
    bool primary_has_merged = false;

    const auto pit = root_map_.find(primary);
    if(pit != root_map_.end())
    {
        primary_exists = true;
        if(pit->second.merged_group && pit->second.merged_group->plane.is_plane)
        {
            primary_has_merged = true;
            evaluatePlaneCandidate(pit->second.merged_group->plane, 0, 2.0,
                                   p_lidar, p_world, R_wi, R_wl, p_imu,
                                   P_pose_curr, best, best_score);
            if(best.valid)
                return best;
        }
        else
        {
            const OctoTreeNode* leaf = findLeafNode(pit->second.root.get(), p_world);
            if(leaf)
            {
                primary_nonplanar = (leaf->state == NodeState::kLeafNonPlanar);
                if(leaf->plane && leaf->plane->is_plane)
                {
                    evaluatePlaneCandidate(*leaf->plane, leaf->layer, 1.5,
                                           p_lidar, p_world, R_wi, R_wl, p_imu,
                                           P_pose_curr, best, best_score);
                }
            }
        }
    }

    const double fx = p_world.x() / cfg_.voxel_size - static_cast<double>(primary.x);
    const double fy = p_world.y() / cfg_.voxel_size - static_cast<double>(primary.y);
    const double fz = p_world.z() / cfg_.voxel_size - static_cast<double>(primary.z);
    const double r = cfg_.neighbor_boundary_ratio;
    const bool near_x = (fx < r) || (fx > 1.0 - r);
    const bool near_y = (fy < r) || (fy > 1.0 - r);
    const bool near_z = (fz < r) || (fz > 1.0 - r);
    const bool near_any = near_x || near_y || near_z;

    if(primary_nonplanar && !near_any)
        return best;

    bool checked_face[6] = {false, false, false, false, false, false};
    auto check_face = [&](int face_id, int dx, int dy, int dz) {
        if(checked_face[face_id]) return;
        checked_face[face_id] = true;
        evaluateRootCandidate(VoxelKey{primary.x + dx, primary.y + dy, primary.z + dz},
                              p_lidar, p_world, R_wi, R_wl, p_imu,
                              P_pose_curr, best, best_score);
    };

    if(!primary_has_merged && near_any)
    {
        if(fx < r) check_face(0, -1, 0, 0);
        else if(fx > 1.0 - r) check_face(1, 1, 0, 0);

        if(fy < r) check_face(2, 0, -1, 0);
        else if(fy > 1.0 - r) check_face(3, 0, 1, 0);

        if(fz < r) check_face(4, 0, 0, -1);
        else if(fz > 1.0 - r) check_face(5, 0, 0, 1);
    }

    if(!best.valid && (!primary_exists || cfg_.fallback_6_neighbors))
    {
        check_face(0, -1, 0, 0);
        check_face(1, 1, 0, 0);
        check_face(2, 0, -1, 0);
        check_face(3, 0, 1, 0);
        check_face(4, 0, 0, -1);
        check_face(5, 0, 0, 1);
    }

    return best;
}

int VoxelPlaneMap::evictOutsideBox(const Eigen::Vector3d& center_world,
                                   uint32_t /*current_frame*/)
{
    int evicted = 0;
    const double max_half = cfg_.local_map_half_len;
    for(auto it = root_map_.begin(); it != root_map_.end();)
    {
        const Eigen::Vector3d c = computeRootCenter(it->first);
        const double dist_cheb = std::max({std::abs(c.x() - center_world.x()),
                                           std::abs(c.y() - center_world.y()),
                                           std::abs(c.z() - center_world.z())});
        if(dist_cheb > max_half)
        {
            if(it->second.merged_group)
                dissolveMergedGroup(it->second.merged_group);
            it = root_map_.erase(it);
            evicted++;
        }
        else
        {
            ++it;
        }
    }

    if(cfg_.max_root_voxels > 0 && root_map_.size() > cfg_.max_root_voxels)
    {
        const size_t target_size =
            static_cast<size_t>(0.85 * static_cast<double>(cfg_.max_root_voxels));
        const size_t to_remove = root_map_.size() - target_size;
        std::vector<std::pair<uint32_t, VoxelKey>> entries;
        entries.reserve(root_map_.size());
        for(const auto& kv : root_map_)
            entries.emplace_back(kv.second.last_updated_frame, kv.first);

        std::nth_element(entries.begin(),
                         entries.begin() + static_cast<ptrdiff_t>(to_remove),
                         entries.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        for(size_t i = 0; i < to_remove; ++i)
        {
            auto it = root_map_.find(entries[i].second);
            if(it != root_map_.end())
            {
                if(it->second.merged_group)
                    dissolveMergedGroup(it->second.merged_group);
                root_map_.erase(it);
                evicted++;
            }
        }
    }

    return evicted;
}

void VoxelPlaneMap::clear()
{
    root_map_.clear();
}

void VoxelPlaneMap::extractPlaneCenters(PointCloudXYZI& out_cloud) const
{
    out_cloud.clear();
    out_cloud.reserve(root_map_.size());
    for(const auto& kv : root_map_)
        collectPlaneCentersRecursive(kv.second.root.get(), out_cloud);
}

size_t VoxelPlaneMap::validPlaneCount() const noexcept
{
    size_t count = 0;
    for(const auto& kv : root_map_)
        count += countValidPlanesRecursive(kv.second.root.get());
    return count;
}

VoxelPlaneMapBackend::VoxelPlaneMapBackend(const VoxelMapConfig& cfg)
    : map_(cfg)
{
}

void VoxelPlaneMapBackend::initialize(const PointCloudXYZI& cloud_body,
                                      const PointCloudXYZI& /*cloud_world*/,
                                      const MapInsertContext& ctx)
{
    const std::vector<Eigen::Vector3d> pts_lidar =
        extractInsertPointsLidar(map_.config(), cloud_body, ctx);

    // First scan defines origin; IMU init_P is Identity, so force zero pose covariance.
    const Eigen::Matrix<double, 6, 6> zero_pose_cov = Eigen::Matrix<double, 6, 6>::Zero();
    map_.insertPoints(pts_lidar, ctx.R_wi, ctx.t_wi, ctx.R_il, ctx.t_il,
                      zero_pose_cov, ctx.frame_id, false, 1.0, Eigen::Vector3d::Zero());
    initialized_ = true;
    last_evict_frame_ = ctx.frame_id;
}

int VoxelPlaneMapBackend::segmentFov(const Eigen::Vector3d& pos_lidar,
                                     uint32_t frame_id,
                                     double& delete_time_sec)
{
    delete_time_sec = 0.0;
    const auto& cfg = map_.config();
    const bool over_cap =
        cfg.max_root_voxels > 0 && map_.rootVoxelCount() > cfg.max_root_voxels;
    const uint32_t stride =
        static_cast<uint32_t>(std::max(1, cfg.evict_interval_frames));
    if(!over_cap && (frame_id - last_evict_frame_) < stride)
        return 0;

    const double t0 = omp_get_wtime();
    const int evicted = map_.evictOutsideBox(pos_lidar, frame_id);
    delete_time_sec = omp_get_wtime() - t0;
    last_evict_frame_ = frame_id;
    return evicted;
}

void VoxelPlaneMapBackend::prepareMatchBatch(size_t /*num_points*/)
{
}

MapMatchResult VoxelPlaneMapBackend::matchPoint(size_t /*idx*/,
                                                const Eigen::Vector3d& p_lidar,
                                                const Eigen::Vector3d& p_world,
                                                const MapMatchContext& ctx)
{
    MapMatchResult out;
    const PlaneMatchResult match = map_.matchPoint(
        p_lidar, p_world, ctx.R_wi, ctx.R_il, ctx.t_il, ctx.P_pose_curr);
    if(!match.valid || match.meas_var <= 0.0 || !std::isfinite(match.meas_var))
        return out;

    const auto& cfg = map_.config();
    const double raw_w = std::sqrt(ctx.laser_point_cov / match.meas_var);
    out.valid = true;
    out.normal = match.normal;
    out.pd2 = match.pd2;
    out.weight = std::clamp(raw_w, cfg.weight_clamp_min, cfg.weight_clamp_max);
    out.is_weighted = true;
    return out;
}

int VoxelPlaneMapBackend::insertPoints(const PointCloudXYZI& cloud_body,
                                       const PointCloudXYZI& /*cloud_world*/,
                                       const MapInsertContext& ctx,
                                       int& added_point_count,
                                       double& incremental_time_sec)
{
    const std::vector<Eigen::Vector3d> pts_lidar =
        extractInsertPointsLidar(map_.config(), cloud_body, ctx);

    const double t0 = omp_get_wtime();
    const int inserted = map_.insertPoints(
        pts_lidar, ctx.R_wi, ctx.t_wi, ctx.R_il, ctx.t_il, ctx.P_pose_post,
        ctx.frame_id, ctx.mu_valid, ctx.mu_min, ctx.weak_trans_dir_world);
    incremental_time_sec = omp_get_wtime() - t0;
    added_point_count = inserted;
    return inserted;
}

void VoxelPlaneMapBackend::reset(const PointVector& clean_odom_points)
{
    map_.clear();
    initialized_ = false;
    last_evict_frame_ = 0;
    if(clean_odom_points.empty())
        return;

    const double sigma_r = map_.config().lidar_range_sigma;
    const Eigen::Matrix3d default_cov = (sigma_r * sigma_r) * Eigen::Matrix3d::Identity();
    std::vector<Eigen::Vector3d> pts_w;
    std::vector<Eigen::Matrix3d> covs_w;
    pts_w.reserve(clean_odom_points.size());
    covs_w.reserve(clean_odom_points.size());
    for(const auto& pt : clean_odom_points)
    {
        pts_w.emplace_back(pt.x, pt.y, pt.z);
        covs_w.push_back(default_cov);
    }
    if(map_.insertWorldPointsWithCov(pts_w, covs_w, 0) > 0)
        initialized_ = true;
}

void VoxelPlaneMapBackend::extractMapPoints(PointCloudXYZI& out_cloud)
{
    map_.extractPlaneCenters(out_cloud);
}

size_t VoxelPlaneMapBackend::validCount() const
{
    return map_.validPlaneCount();
}

size_t VoxelPlaneMapBackend::totalSize() const
{
    return map_.rootVoxelCount();
}

}  // namespace fast_lio
