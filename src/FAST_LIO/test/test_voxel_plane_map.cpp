#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <vector>

#include "voxel_plane_map.hpp"

namespace {

using fast_lio::CompactPointWithCov;
using fast_lio::NodeState;
using fast_lio::OctoTreeNode;
using fast_lio::PlaneMatchResult;
using fast_lio::PlaneMoments;
using fast_lio::VoxelMapConfig;
using fast_lio::VoxelPlane;
using fast_lio::VoxelPlaneMap;

void checkFrozenMemoryReleased(const OctoTreeNode* node, size_t& frozen_count)
{
    if(!node) return;
    if(node->state == NodeState::kFrozenPlane)
    {
        frozen_count++;
        EXPECT_EQ(node->temp_points.capacity(), 0u);
    }
    if(node->state == NodeState::kInternalSplit)
    {
        EXPECT_EQ(node->temp_points.capacity(), 0u);
        for(const auto& child : node->leaves)
        {
            if(child)
                checkFrozenMemoryReleased(child.get(), frozen_count);
        }
    }
}

TEST(VoxelPlaneMapTest, FarOriginNumericalStability)
{
    VoxelMapConfig cfg;
    cfg.voxel_size = 0.8;
    cfg.max_layer = 2;
    cfg.min_points_for_plane = {8, 6, 5};
    cfg.plane_eval_thresh = {0.01, 0.008, 0.005};
    cfg.plane_min_lambda2 = {0.001, 0.0005, 0.0002};
    cfg.plane_flatness_ratio = 0.1;

    VoxelPlaneMap map_origin(cfg);
    VoxelPlaneMap map_far(cfg);

    const Eigen::Vector3d offset(10000.0, -10000.0, 500.0);
    std::vector<Eigen::Vector3d> pts_origin, pts_far;
    std::vector<Eigen::Matrix3d> covs;

    const Eigen::Matrix3d cov_pt =
        Eigen::Vector3d(0.0012, 0.0009, 0.0004).asDiagonal();

    for(int ix = 0; ix < 4; ++ix)
    {
        for(int iy = 0; iy < 4; ++iy)
        {
            const double x = 0.15 + 0.15 * ix;
            const double y = 0.15 + 0.15 * iy;
            const double z = 0.40 + 0.002 * ((ix + iy) % 2 ? 1.0 : -1.0);
            const Eigen::Vector3d p(x, y, z);
            pts_origin.push_back(p);
            pts_far.push_back(p + offset);
            covs.push_back(cov_pt);
        }
    }

    ASSERT_EQ(map_origin.insertWorldPointsWithCov(pts_origin, covs, 1), 16);
    ASSERT_EQ(map_far.insertWorldPointsWithCov(pts_far, covs, 1), 16);
    ASSERT_EQ(map_origin.validPlaneCount(), 1u);
    ASSERT_EQ(map_far.validPlaneCount(), 1u);

    const auto& p0 = map_origin.rootMap().begin()->second.root->plane;
    const auto& p1 = map_far.rootMap().begin()->second.root->plane;
    ASSERT_TRUE(p0 && p0->is_plane);
    ASSERT_TRUE(p1 && p1->is_plane);

    const double cos_angle = std::abs(p0->normal.dot(p1->normal));
    EXPECT_GT(cos_angle, 1.0 - 1e-10);
    EXPECT_NEAR((p1->center - offset - p0->center).norm(), 0.0, 1e-4);

    // plane_var must be symmetric PSD and match origin within 1e-6.
    const Eigen::Matrix<double, 6, 6> pv0 = p0->plane_var.cast<double>();
    Eigen::Matrix<double, 6, 6> pv1 = p1->plane_var.cast<double>();
    EXPECT_NEAR((pv1 - pv1.transpose()).norm(), 0.0, 1e-7);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig(pv1);
    EXPECT_GE(eig.eigenvalues().minCoeff(), -1e-7);
    if(p0->normal.dot(p1->normal) < 0.0)
    {
        pv1.topRightCorner<3, 3>() *= -1.0;
        pv1.bottomLeftCorner<3, 3>() *= -1.0;
    }
    EXPECT_LT((pv0 - pv1).cwiseAbs().maxCoeff(), 1e-6);
}

TEST(VoxelPlaneMapTest, PlaneNormalJacobianMatchesFiniteDifference)
{
    std::vector<CompactPointWithCov> pts;
    const Eigen::Vector3d center(0.4, 0.4, 0.4);
    for(int ix = 0; ix < 4; ++ix)
    {
        for(int iy = 0; iy < 3; ++iy)
        {
            CompactPointWithCov pt;
            const double x = -0.25 + 0.17 * ix;
            const double y = -0.20 + 0.14 * iy;
            const double z = 0.015 * std::sin(1.7 * ix + 2.3 * iy);
            pt.p_local = Eigen::Vector3f(static_cast<float>(x),
                                         static_cast<float>(y),
                                         static_cast<float>(z));
            Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
            cov << 0.0015, 0.0002, -0.0001,
                   0.0002, 0.0012,  0.00015,
                  -0.0001, 0.00015, 0.0008;
            pt.setCov(cov);
            pts.push_back(pt);
        }
    }

    VoxelPlane plane;
    ASSERT_TRUE(VoxelPlaneMap::fitPlaneWithCov(center, pts, 0.05, 0.001, 0.2, plane));

    auto compute_normal = [&](const std::vector<Eigen::Vector3d>& pvec,
                              const Eigen::Vector3d& ref_n) -> Eigen::Vector3d {
        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        for(const auto& p : pvec) mean += p;
        mean /= static_cast<double>(pvec.size());
        Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
        for(const auto& p : pvec)
        {
            const Eigen::Vector3d d = p - mean;
            A.noalias() += d * d.transpose();
        }
        A /= static_cast<double>(pvec.size());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(A);
        Eigen::Vector3d n = eig.eigenvectors().col(0);
        if(n.dot(ref_n) < 0.0) n = -n;
        return n;
    };

    std::vector<Eigen::Vector3d> base_p(pts.size());
    for(size_t i = 0; i < pts.size(); ++i)
        base_p[i] = pts[i].p_local.cast<double>();

    const double eps = 1e-6;
    const double inv_n = 1.0 / static_cast<double>(pts.size());
    Eigen::Matrix<double, 6, 6> num_plane_var = Eigen::Matrix<double, 6, 6>::Zero();
    for(size_t k = 0; k < pts.size(); ++k)
    {
        Eigen::Matrix3d F_num = Eigen::Matrix3d::Zero();
        for(int ax = 0; ax < 3; ++ax)
        {
            auto p_plus = base_p;
            auto p_minus = base_p;
            p_plus[k](ax) += eps;
            p_minus[k](ax) -= eps;
            const Eigen::Vector3d n_plus = compute_normal(p_plus, plane.normal);
            const Eigen::Vector3d n_minus = compute_normal(p_minus, plane.normal);
            F_num.col(ax) = (n_plus - n_minus) / (2.0 * eps);
        }
        Eigen::Matrix<double, 6, 3> G_k = Eigen::Matrix<double, 6, 3>::Zero();
        G_k.topRows<3>() = F_num;
        G_k.bottomRows<3>() = inv_n * Eigen::Matrix3d::Identity();
        num_plane_var.noalias() += G_k * pts[k].cov() * G_k.transpose();
    }

    EXPECT_LT((plane.plane_var.cast<double>() - num_plane_var).cwiseAbs().maxCoeff(), 1e-5);
}

TEST(VoxelPlaneMapTest, ClosedFormMomentCovarianceMatchesExactYuan)
{
    const Eigen::Vector3d center(1.2, -0.4, 0.8);
    Eigen::Matrix3d common_cov = Eigen::Matrix3d::Zero();
    common_cov << 0.0018,  0.00025, -0.00012,
                  0.00025, 0.0011,   0.00018,
                 -0.00012, 0.00018,  0.0007;

    std::vector<CompactPointWithCov> pts;
    PlaneMoments moments;
    for(int ix = 0; ix < 5; ++ix)
    {
        for(int iy = 0; iy < 4; ++iy)
        {
            CompactPointWithCov pt;
            const double x = -0.28 + 0.14 * ix;
            const double y = -0.21 + 0.14 * iy;
            const double z = 0.012 * std::cos(1.3 * ix - 1.9 * iy);
            pt.p_local = Eigen::Vector3f(static_cast<float>(x),
                                         static_cast<float>(y),
                                         static_cast<float>(z));
            pt.setCov(common_cov);
            pts.push_back(pt);
            moments.addPoint(pt.p_local.cast<double>(), common_cov);
        }
    }

    VoxelPlane exact_plane, moment_plane;
    ASSERT_TRUE(VoxelPlaneMap::fitPlaneWithCov(center, pts, 0.05, 0.001, 0.2, exact_plane));
    ASSERT_TRUE(VoxelPlaneMap::fitPlaneFromMoments(center, moments, 0.05, 0.001, 0.2, moment_plane));

    EXPECT_GT(std::abs(exact_plane.normal.dot(moment_plane.normal)), 1.0 - 1e-12);
    EXPECT_NEAR((exact_plane.center - moment_plane.center).norm(), 0.0, 1e-12);
    Eigen::Matrix<double, 6, 6> pv_moment = moment_plane.plane_var.cast<double>();
    if(exact_plane.normal.dot(moment_plane.normal) < 0.0)
    {
        pv_moment.topRightCorner<3, 3>() *= -1.0;
        pv_moment.bottomLeftCorner<3, 3>() *= -1.0;
    }
    EXPECT_LT((exact_plane.plane_var.cast<double>() - pv_moment).cwiseAbs().maxCoeff(), 1e-6);
}

TEST(VoxelPlaneMapTest, Rejects1DScanlineAndSplitsCurvedCylinder)
{
    VoxelMapConfig cfg;
    cfg.voxel_size = 0.8;
    cfg.max_layer = 2;
    cfg.min_points_for_plane = {8, 6, 5};
    cfg.plane_eval_thresh = {0.01, 0.008, 0.005};
    cfg.plane_min_lambda2 = {0.003, 0.0015, 0.0005};
    cfg.plane_flatness_ratio = 0.08;
    cfg.enable_plane_merging = false;

    // 1D collinear points along X inside a single root voxel must be rejected.
    {
        VoxelPlaneMap line_map(cfg);
        std::vector<Eigen::Vector3d> pts_w;
        std::vector<Eigen::Matrix3d> covs;
        const Eigen::Matrix3d cov = 1e-4 * Eigen::Matrix3d::Identity();
        for(int i = 0; i < 20; ++i)
        {
            pts_w.emplace_back(0.05 + 0.035 * i, 0.40, 0.40);
            covs.push_back(cov);
        }
        line_map.insertWorldPointsWithCov(pts_w, covs, 1);
        EXPECT_EQ(line_map.validPlaneCount(), 0u);
    }

    // Smooth R=3.0m cylinder along X axis must split curved root voxels into sub-layers
    // with clean radial normals and negligible axial normal leakage.
    {
        VoxelMapConfig cyl_cfg = cfg;
        cyl_cfg.voxel_size = 0.8;
        cyl_cfg.max_layer = 2;
        cyl_cfg.plane_eval_thresh = {0.003, 0.002, 0.002};
        cyl_cfg.plane_min_lambda2 = {0.002, 0.001, 0.0003};
        cyl_cfg.plane_flatness_ratio = 0.05;

        VoxelPlaneMap cyl_map(cyl_cfg);
        std::vector<Eigen::Vector3d> pts_w;
        std::vector<Eigen::Matrix3d> covs;
        const Eigen::Matrix3d cov = 1e-4 * Eigen::Matrix3d::Identity();
        const double R = 3.0;
        for(int ix = 0; ix < 24; ++ix)
        {
            const double x = 0.05 + 0.03 * ix;
            for(int it = 0; it < 96; ++it)
            {
                const double theta = 2.0 * M_PI * it / 96.0;
                pts_w.emplace_back(x, R * std::cos(theta), R * std::sin(theta));
                covs.push_back(cov);
            }
        }
        cyl_map.insertWorldPointsWithCov(pts_w, covs, 1);
        ASSERT_GT(cyl_map.validPlaneCount(), 0u);

        PointCloudXYZI centers;
        cyl_map.extractPlaneCenters(centers);
        ASSERT_FALSE(centers.empty());
        int sublayer_planes = 0;
        for(const auto& pt : centers.points)
        {
            EXPECT_LT(std::abs(pt.normal_x), 0.02f);
            const double r_yz = std::hypot(pt.y, pt.z);
            const double radial_align =
                std::abs((pt.normal_y * pt.y + pt.normal_z * pt.z) / r_yz);
            EXPECT_GT(radial_align, 0.99);
            if(pt.intensity >= 1.0f)
                sublayer_planes++;
        }
        EXPECT_GT(sublayer_planes, 0);
    }
}

TEST(VoxelPlaneMapTest, CrossRootVoxelBoundaryMatching)
{
    VoxelMapConfig cfg;
    cfg.voxel_size = 0.8;
    cfg.max_layer = 2;
    cfg.min_points_for_plane = {8, 6, 5};
    cfg.plane_eval_thresh = {0.01, 0.008, 0.005};
    cfg.plane_min_lambda2 = {0.001, 0.0005, 0.0002};
    cfg.plane_flatness_ratio = 0.1;
    cfg.neighbor_boundary_ratio = 0.25;
    cfg.fallback_6_neighbors = false;

    VoxelPlaneMap map(cfg);
    std::vector<Eigen::Vector3d> pts_w;
    std::vector<Eigen::Matrix3d> covs;
    const Eigen::Matrix3d cov = 2e-4 * Eigen::Matrix3d::Identity();

    // Wall in voxel [0.8, 1.6) right next to the x = 0.80 boundary.
    for(int iy = 0; iy < 4; ++iy)
    {
        for(int iz = 0; iz < 4; ++iz)
        {
            pts_w.emplace_back(0.805, 0.15 + 0.15 * iy, 0.15 + 0.15 * iz);
            covs.push_back(cov);
        }
    }
    map.insertWorldPointsWithCov(pts_w, covs, 1);
    ASSERT_EQ(map.validPlaneCount(), 1u);

    const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d zero3 = Eigen::Vector3d::Zero();
    const Eigen::Matrix<double, 6, 6> P_zero = Eigen::Matrix<double, 6, 6>::Zero();
    const Eigen::Matrix<double, 6, 6> P_large = 0.04 * Eigen::Matrix<double, 6, 6>::Identity();

    // Query from left neighbor voxel [0.0, 0.8) across boundary x=0.80.
    const Eigen::Vector3d q_left(0.795, 0.375, 0.375);
    const PlaneMatchResult m_left = map.matchPoint(q_left, q_left, I3, I3, zero3, P_zero);
    ASSERT_TRUE(m_left.valid);
    EXPECT_GT(std::abs(m_left.normal.x()), 0.999);
    EXPECT_NEAR(std::abs(m_left.pd2), 0.01, 1e-4);

    // Query from inside primary voxel [0.8, 1.6).
    const Eigen::Vector3d q_right(0.815, 0.375, 0.375);
    const PlaneMatchResult m_right_zero = map.matchPoint(q_right, q_right, I3, I3, zero3, P_zero);
    const PlaneMatchResult m_right_large = map.matchPoint(q_right, q_right, I3, I3, zero3, P_large);
    ASSERT_TRUE(m_right_zero.valid);
    ASSERT_TRUE(m_right_large.valid);
    EXPECT_GT(std::abs(m_right_zero.normal.x()), 0.999);
    EXPECT_NEAR(std::abs(m_right_zero.pd2), 0.01, 1e-4);

    // meas_var must NOT depend on P_pose_curr; gate_var MUST increase with P_pose_curr.
    EXPECT_NEAR(m_right_zero.meas_var, m_right_large.meas_var, 1e-12);
    EXPECT_GT(m_right_large.gate_var, m_right_zero.gate_var);
}

TEST(VoxelPlaneMapTest, CoplanarUnionFindMergingAndMuFreezeGuard)
{
    VoxelMapConfig cfg;
    cfg.voxel_size = 0.8;
    cfg.max_layer = 2;
    cfg.min_points_for_plane = {6, 5, 5};
    cfg.max_points_size = 12;
    cfg.refit_stride = 4;
    cfg.plane_eval_thresh = {0.01, 0.008, 0.005};
    cfg.plane_min_lambda2 = {0.001, 0.0005, 0.0002};
    cfg.plane_flatness_ratio = 0.1;
    cfg.enable_plane_merging = true;
    cfg.mu_freeze_thresh = 0.8;

    VoxelPlaneMap map(cfg);
    const Eigen::Matrix3d cov = 2e-4 * Eigen::Matrix3d::Identity();

    // Two adjacent coplanar root voxels: [0.0, 0.8) and [0.8, 1.6) on floor z=0.40.
    std::vector<Eigen::Vector3d> pts_w;
    std::vector<Eigen::Matrix3d> covs;
    for(int ix = 0; ix < 6; ++ix)
    {
        for(int iy = 0; iy < 3; ++iy)
        {
            const double x = (ix < 3 ? 0.15 + 0.2 * ix : 0.95 + 0.2 * (ix - 3));
            const double y = 0.15 + 0.2 * iy;
            pts_w.emplace_back(x, y, 0.40 + 0.001 * ((ix + iy) % 2 ? 1.0 : -1.0));
            covs.push_back(cov);
        }
    }
    map.insertWorldPointsWithCov(pts_w, covs, 1, true, true);
    ASSERT_EQ(map.rootVoxelCount(), 2u);
    auto it0 = map.rootMap().begin();
    auto it1 = std::next(it0);
    ASSERT_TRUE(it0->second.merged_group != nullptr);
    EXPECT_EQ(it0->second.merged_group, it1->second.merged_group);
    EXPECT_TRUE(it0->second.merged_group->plane.is_plane);
    EXPECT_EQ(it0->second.merged_group->moments.count, 18u);

    // With mu_min = 0.2 < mu_freeze_thresh, inserting > max_points_size points
    // into a fresh map must keep nodes unfrozen (state != kFrozenPlane).
    VoxelPlaneMap guarded_map(cfg);
    std::vector<Eigen::Vector3d> pts_lidar;
    for(int ix = 0; ix < 5; ++ix)
    {
        for(int iy = 0; iy < 5; ++iy)
            pts_lidar.emplace_back(0.12 + 0.12 * ix, 0.12 + 0.12 * iy, 0.40);
    }
    const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d zero3 = Eigen::Vector3d::Zero();
    const Eigen::Matrix<double, 6, 6> P_zero = Eigen::Matrix<double, 6, 6>::Zero();
    guarded_map.insertPoints(pts_lidar, I3, zero3, I3, zero3, P_zero, 1,
                             true, 0.2, Eigen::Vector3d::UnitX());
    ASSERT_EQ(guarded_map.rootVoxelCount(), 1u);
    EXPECT_NE(guarded_map.rootMap().begin()->second.root->state, NodeState::kFrozenPlane);
}

TEST(VoxelPlaneMapTest, SlidingWindowEvictionAndFreezeMemoryRelease)
{
    VoxelMapConfig cfg;
    cfg.voxel_size = 0.8;
    cfg.max_layer = 1;
    cfg.min_points_for_plane = {8, 6};
    cfg.max_points_size = 20;
    cfg.refit_stride = 5;
    cfg.plane_eval_thresh = {0.01, 0.008};
    cfg.plane_min_lambda2 = {0.001, 0.0005};
    cfg.plane_flatness_ratio = 0.1;
    cfg.local_map_half_len = 40.0;
    cfg.max_root_voxels = 120;

    VoxelPlaneMap map(cfg);
    const Eigen::Matrix3d cov = 1e-4 * Eigen::Matrix3d::Identity();

    for(int step = 0; step < 250; ++step)
    {
        const double base_x = 4.0 * step;
        std::vector<Eigen::Vector3d> pts_w;
        std::vector<Eigen::Matrix3d> covs;
        for(int ix = 0; ix < 5; ++ix)
        {
            for(int iy = 0; iy < 5; ++iy)
            {
                pts_w.emplace_back(base_x + 0.1 + 0.12 * ix, 0.1 + 0.12 * iy, 0.4);
                covs.push_back(cov);
            }
        }
        map.insertWorldPointsWithCov(pts_w, covs, static_cast<uint32_t>(step + 1));
        map.evictOutsideBox(Eigen::Vector3d(base_x, 0.4, 0.4),
                            static_cast<uint32_t>(step + 1));
        EXPECT_LE(map.rootVoxelCount(), cfg.max_root_voxels);
    }

    size_t frozen_count = 0;
    for(const auto& kv : map.rootMap())
        checkFrozenMemoryReleased(kv.second.root.get(), frozen_count);
    EXPECT_GT(frozen_count, 0u);
    EXPECT_LE(map.rootVoxelCount(), cfg.max_root_voxels);
}

TEST(VoxelPlaneMapTest, DissolveMergedGroupNoUseAfterFree)
{
    VoxelMapConfig cfg;
    cfg.voxel_size = 0.8;
    cfg.max_layer = 2;
    cfg.min_points_for_plane = {6, 5, 5};
    cfg.max_points_size = 64;
    cfg.refit_stride = 1;
    cfg.plane_eval_thresh = {0.01, 0.008, 0.005};
    cfg.plane_min_lambda2 = {0.001, 0.0005, 0.0002};
    cfg.plane_flatness_ratio = 0.1;
    cfg.enable_plane_merging = true;

    VoxelPlaneMap map(cfg);
    const Eigen::Matrix3d cov = 2e-4 * Eigen::Matrix3d::Identity();

    std::vector<Eigen::Vector3d> pts_w;
    std::vector<Eigen::Matrix3d> covs;
    for(int ix = 0; ix < 6; ++ix)
    {
        for(int iy = 0; iy < 3; ++iy)
        {
            const double x = (ix < 3 ? 0.15 + 0.2 * ix : 0.95 + 0.2 * (ix - 3));
            const double y = 0.15 + 0.2 * iy;
            pts_w.emplace_back(x, y, 0.40 + 0.001 * ((ix + iy) % 2 ? 1.0 : -1.0));
            covs.push_back(cov);
        }
    }
    map.insertWorldPointsWithCov(pts_w, covs, 1, true, true);
    ASSERT_EQ(map.rootVoxelCount(), 2u);
    auto it0 = map.rootMap().begin();
    auto it1 = std::next(it0);
    ASSERT_TRUE(it0->second.merged_group != nullptr);
    ASSERT_EQ(it0->second.merged_group, it1->second.merged_group);

    // Push non-planar scatter into the first root voxel to split it and trigger
    // dissolveMergedGroup(entry.merged_group) on itself (would UAF if passed by const&).
    std::vector<Eigen::Vector3d> scatter_pts;
    std::vector<Eigen::Matrix3d> scatter_covs;
    const Eigen::Vector3d c0 = (it0->first.x + 0.5) * cfg.voxel_size * Eigen::Vector3d::UnitX() +
                               (it0->first.y + 0.5) * cfg.voxel_size * Eigen::Vector3d::UnitY() +
                               (it0->first.z + 0.5) * cfg.voxel_size * Eigen::Vector3d::UnitZ();
    for(int i = 0; i < 16; ++i)
    {
        const double ox = 0.18 * ((i % 2) ? 1.0 : -1.0);
        const double oy = 0.18 * (((i / 2) % 2) ? 1.0 : -1.0);
        const double oz = 0.25 * (((i / 4) % 2) ? 1.0 : -1.0);
        scatter_pts.push_back(c0 + Eigen::Vector3d(ox, oy, oz));
        scatter_covs.push_back(cov);
    }
    map.insertWorldPointsWithCov(scatter_pts, scatter_covs, 2, true, true);

    for(const auto& kv : map.rootMap())
        EXPECT_EQ(kv.second.merged_group, nullptr);
    EXPECT_GT(map.validPlaneCount(), 0u);
}

TEST(VoxelPlaneMapTest, EvictOutsideBoxDissolvesMergedGroup)
{
    VoxelMapConfig cfg;
    cfg.voxel_size = 0.8;
    cfg.max_layer = 2;
    cfg.min_points_for_plane = {6, 5, 5};
    cfg.max_points_size = 64;
    cfg.refit_stride = 4;
    cfg.plane_eval_thresh = {0.01, 0.008, 0.005};
    cfg.plane_min_lambda2 = {0.001, 0.0005, 0.0002};
    cfg.plane_flatness_ratio = 0.1;
    cfg.enable_plane_merging = true;
    cfg.local_map_half_len = 2.0;

    VoxelPlaneMap map(cfg);
    const Eigen::Matrix3d cov = 2e-4 * Eigen::Matrix3d::Identity();
    std::vector<Eigen::Vector3d> pts_w;
    std::vector<Eigen::Matrix3d> covs;
    for(int ix = 0; ix < 6; ++ix)
    {
        for(int iy = 0; iy < 3; ++iy)
        {
            const double x = (ix < 3 ? 0.15 + 0.2 * ix : 0.95 + 0.2 * (ix - 3));
            const double y = 0.15 + 0.2 * iy;
            pts_w.emplace_back(x, y, 0.40 + 0.001 * ((ix + iy) % 2 ? 1.0 : -1.0));
            covs.push_back(cov);
        }
    }
    map.insertWorldPointsWithCov(pts_w, covs, 1, true, true);
    ASSERT_EQ(map.rootVoxelCount(), 2u);
    ASSERT_TRUE(map.rootMap().begin()->second.merged_group != nullptr);

    // Center x = 2.6 keeps root [0.8, 1.6) (center x=1.2, dx=1.4 <= 2.0)
    // and evicts root [0.0, 0.8) (center x=0.4, dx=2.2 > 2.0).
    const int evicted = map.evictOutsideBox(Eigen::Vector3d(2.6, 0.4, 0.4), 2);
    EXPECT_EQ(evicted, 1);
    ASSERT_EQ(map.rootVoxelCount(), 1u);
    EXPECT_EQ(map.rootMap().begin()->second.merged_group, nullptr);

    const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d zero3 = Eigen::Vector3d::Zero();
    const Eigen::Matrix<double, 6, 6> P_zero = Eigen::Matrix<double, 6, 6>::Zero();
    const Eigen::Vector3d q(1.15, 0.35, 0.41);
    const PlaneMatchResult m = map.matchPoint(q, q, I3, I3, zero3, P_zero);
    ASSERT_TRUE(m.valid);
    EXPECT_GT(std::abs(m.normal.z()), 0.99);
}

}  // namespace
