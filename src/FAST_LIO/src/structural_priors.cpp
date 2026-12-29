#include "structural_priors.hpp"
#include "console_log.hpp"

#include <gtsam/linear/LossFunctions.h>
#include <gtsam/nonlinear/Marginals.h>
#include <gtsam/slam/PriorFactor.h>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace pgo
{
namespace
{
constexpr double kDeg2Rad = 3.14159265358979323846 / 180.0;
constexpr double kRad2Deg = 180.0 / 3.14159265358979323846;

double computeMedian(std::vector<double> values)
{
    if(values.empty())
        return 0.0;
    const std::size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(mid), values.end());
    return values[mid];
}

inline Eigen::Matrix3d skewSymmetric(const Eigen::Vector3d& v)
{
    Eigen::Matrix3d m;
    m <<     0.0, -v.z(),  v.y(),
          v.z(),    0.0, -v.x(),
         -v.y(),  v.x(),    0.0;
    return m;
}

gtsam::SharedNoiseModel makePlaneObsNoise(
    const double sigma_n_rad,
    const double sigma_d_m,
    const double dcs_c)
{
    const gtsam::Vector3 sigmas(sigma_n_rad, sigma_n_rad, sigma_d_m);
    const gtsam::SharedNoiseModel gauss = gtsam::noiseModel::Diagonal::Sigmas(sigmas);
    if(std::isfinite(dcs_c) && dcs_c > 0.0)
    {
        return gtsam::noiseModel::Robust::Create(
            gtsam::noiseModel::mEstimator::DCS::Create(dcs_c),
            gauss);
    }
    return gauss;
}

struct VoxelKey
{
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;
    bool operator==(const VoxelKey& other) const
    {
        return x == other.x && y == other.y && z == other.z;
    }
};

struct VoxelKeyHash
{
    std::size_t operator()(const VoxelKey& k) const
    {
        std::size_t seed = std::hash<std::int64_t>{}(k.x);
        seed ^= std::hash<std::int64_t>{}(k.y) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
        seed ^= std::hash<std::int64_t>{}(k.z) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U);
        return seed;
    }
};

struct PlanarVoxel
{
    std::vector<Eigen::Vector3d> points;
    double intensity_sum = 0.0;
    Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    double d_origin = 0.0;
    bool valid = false;
};

inline bool fitCircle3Points(const Eigen::Vector2d& a,
                             const Eigen::Vector2d& b,
                             const Eigen::Vector2d& c,
                             Eigen::Vector2d& center_out,
                             double& radius_out)
{
    const double d = 2.0 * (a.x() * (b.y() - c.y()) +
                            b.x() * (c.y() - a.y()) +
                            c.x() * (a.y() - b.y()));
    if(std::abs(d) < 1e-8)
        return false;
    const double a2 = a.squaredNorm();
    const double b2 = b.squaredNorm();
    const double c2 = c.squaredNorm();
    const double ux = (a2 * (b.y() - c.y()) + b2 * (c.y() - a.y()) + c2 * (a.y() - b.y())) / d;
    const double uy = (a2 * (c.x() - b.x()) + b2 * (a.x() - c.x()) + c2 * (b.x() - a.x())) / d;
    center_out = Eigen::Vector2d(ux, uy);
    radius_out = (a - center_out).norm();
    return std::isfinite(ux) && std::isfinite(uy) && std::isfinite(radius_out) && radius_out > 1e-4;
}

inline bool refineCircleLm(const std::vector<Eigen::Vector2d>& pts,
                           Eigen::Vector2d& center,
                           double& radius,
                           int max_iters = 20)
{
    if(pts.size() < 6 || !center.allFinite() || !std::isfinite(radius) || radius <= 1e-4)
        return false;
    double lambda = 1e-3;
    for(int iter = 0; iter < max_iters; ++iter)
    {
        Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
        Eigen::Vector3d g = Eigen::Vector3d::Zero();
        double cost0 = 0.0;
        int used = 0;
        for(const Eigen::Vector2d& p : pts)
        {
            const Eigen::Vector2d diff = p - center;
            const double dist = diff.norm();
            if(dist < 1e-6)
                continue;
            const double r_err = dist - radius;
            const Eigen::Vector2d dir = diff / dist;
            // residual = dist - radius => J = [-dir.x, -dir.y, -1]
            const Eigen::Vector3d J(-dir.x(), -dir.y(), -1.0);
            H.noalias() += J * J.transpose();
            g.noalias() += J * r_err;
            cost0 += 0.5 * r_err * r_err;
            ++used;
        }
        if(used < 6)
            return false;
        H.diagonal().array() += lambda;
        const Eigen::Vector3d step = H.ldlt().solve(-g);
        if(!step.allFinite())
            return false;
        const Eigen::Vector2d cand_c = center + step.head<2>();
        const double cand_r = radius + step(2);
        if(cand_r <= 1e-4)
        {
            lambda *= 10.0;
            continue;
        }
        double cost1 = 0.0;
        for(const Eigen::Vector2d& p : pts)
        {
            const double d_i = (p - cand_c).norm() - cand_r;
            cost1 += 0.5 * d_i * d_i;
        }
        if(cost1 <= cost0)
        {
            center = cand_c;
            radius = cand_r;
            lambda = std::max(1e-6, lambda * 0.3);
            if(step.norm() < 1e-6)
                break;
        }
        else
        {
            lambda = std::min(1e4, lambda * 10.0);
        }
    }
    return center.allFinite() && std::isfinite(radius) && radius > 1e-4;
}

inline bool isPoseAvailable(const gtsam::Key key,
                            const gtsam::ISAM2& isam,
                            const gtsam::Values& initial_estimates,
                            const gtsam::Values& optimized_estimates)
{
    return initial_estimates.exists(key) || optimized_estimates.exists(key) || isam.valueExists(key);
}

inline bool getCurrentPose(const gtsam::Key key,
                           const gtsam::Values& initial_estimates,
                           const gtsam::Values& optimized_estimates,
                           Eigen::Isometry3d& pose_out)
{
    if(optimized_estimates.exists(key))
    {
        pose_out.matrix() = optimized_estimates.at<gtsam::Pose3>(key).matrix();
        return pose_out.matrix().allFinite();
    }
    if(initial_estimates.exists(key))
    {
        pose_out.matrix() = initial_estimates.at<gtsam::Pose3>(key).matrix();
        return pose_out.matrix().allFinite();
    }
    return false;
}
} // namespace

Eigen::Matrix<double, 3, 2> buildPerpBasis(const Eigen::Vector3d& u)
{
    const Eigen::Vector3d u_unit = u.norm() > 1e-9 ? u.normalized() : Eigen::Vector3d::UnitX();
    const Eigen::Vector3d helper = (std::abs(u_unit.x()) < 0.8)
        ? Eigen::Vector3d::UnitX()
        : Eigen::Vector3d::UnitY();
    const Eigen::Vector3d b1 = helper.cross(u_unit).normalized();
    const Eigen::Vector3d b2 = u_unit.cross(b1).normalized();
    Eigen::Matrix<double, 3, 2> B;
    B.col(0) = b1;
    B.col(1) = b2;
    return B;
}

gtsam::OrientedPlane3 localPlaneToWorld(const Eigen::Isometry3d& world_T_lidar,
                                        const Eigen::Vector3d& normal_lidar,
                                        const double d_lidar)
{
    const Eigen::Vector3d n_l = normal_lidar.norm() > 1e-9 ? normal_lidar.normalized() : Eigen::Vector3d::UnitZ();
    const Eigen::Vector3d n_w = (world_T_lidar.linear() * n_l).normalized();
    const double d_w = d_lidar - n_w.dot(world_T_lidar.translation());
    return gtsam::OrientedPlane3(gtsam::Unit3(n_w), d_w);
}

std::vector<LocalPlaneObservation> extractLocalPlanes(
    const pcl::PointCloud<pcl::PointXYZINormal>& cloud_lidar,
    const StructuralPriorConfig& config,
    const Eigen::Vector3d* gravity_down_lidar)
{
    std::vector<LocalPlaneObservation> result;
    if(cloud_lidar.size() < static_cast<std::size_t>(std::max(10, config.plane_min_points)) ||
       config.plane_voxel_leaf_m <= 0.0 || config.max_planes_per_frame <= 0)
    {
        return result;
    }

    const double inv_leaf = 1.0 / config.plane_voxel_leaf_m;
    std::unordered_map<VoxelKey, PlanarVoxel, VoxelKeyHash> grid;
    grid.reserve(cloud_lidar.size() / 4 + 16);

    for(const auto& pt : cloud_lidar.points)
    {
        if(!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
            continue;
        const double r2 = pt.x * pt.x + pt.y * pt.y + pt.z * pt.z;
        if(r2 < 0.25)
            continue;
        const VoxelKey key{
            static_cast<std::int64_t>(std::floor(pt.x * inv_leaf)),
            static_cast<std::int64_t>(std::floor(pt.y * inv_leaf)),
            static_cast<std::int64_t>(std::floor(pt.z * inv_leaf))};
        auto& cell = grid[key];
        cell.points.emplace_back(pt.x, pt.y, pt.z);
        cell.intensity_sum += std::isfinite(pt.intensity) ? static_cast<double>(pt.intensity) : 0.0;
    }

    std::vector<PlanarVoxel*> planar_cells;
    planar_cells.reserve(grid.size());
    for(auto& kv : grid)
    {
        PlanarVoxel& cell = kv.second;
        if(cell.points.size() < 6)
            continue;
        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        for(const auto& p : cell.points)
            mean += p;
        mean /= static_cast<double>(cell.points.size());

        Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
        for(const auto& p : cell.points)
        {
            const Eigen::Vector3d q = p - mean;
            cov.noalias() += q * q.transpose();
        }
        cov /= static_cast<double>(cell.points.size());
        cov = 0.5 * (cov + cov.transpose());

        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov);
        if(es.info() != Eigen::Success || !es.eigenvalues().allFinite() || !es.eigenvectors().allFinite())
            continue;
        const double l0 = std::max(0.0, es.eigenvalues()(0));
        const double l1 = std::max(0.0, es.eigenvalues()(1));
        const double l2 = std::max(0.0, es.eigenvalues()(2));
        const double lsum = l0 + l1 + l2;
        if(lsum <= 1e-12)
            continue;
        const double planarity = l0 / lsum;
        if(planarity >= config.plane_planarity_max || std::sqrt(l0) > 0.06 || std::sqrt(l1) < 0.10)
            continue;

        Eigen::Vector3d n = es.eigenvectors().col(0).normalized();
        if(n.dot(mean) > 0.0)
            n = -n;
        cell.normal = n;
        cell.centroid = mean;
        cell.d_origin = -n.dot(mean);
        cell.valid = true;
        planar_cells.push_back(&cell);
    }

    if(planar_cells.size() < static_cast<std::size_t>(std::max(1, config.plane_min_voxels)))
        return result;

    struct Cluster
    {
        Eigen::Vector3d normal_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d normal_unit = Eigen::Vector3d::UnitZ();
        double d_sum = 0.0;
        std::vector<const PlanarVoxel*> cells;
    };
    std::vector<Cluster> clusters;
    const double cos_cluster = std::cos(12.0 * kDeg2Rad);
    for(const PlanarVoxel* cell : planar_cells)
    {
        bool matched = false;
        for(auto& cl : clusters)
        {
            const double dot = std::clamp(cell->normal.dot(cl.normal_unit), -1.0, 1.0);
            const double d_avg = cl.d_sum / static_cast<double>(cl.cells.size());
            if(dot >= cos_cluster && std::abs(cell->d_origin - d_avg) <= 0.25)
            {
                cl.normal_sum += cell->normal;
                cl.normal_unit = cl.normal_sum.normalized();
                cl.d_sum += cell->d_origin;
                cl.cells.push_back(cell);
                matched = true;
                break;
            }
        }
        if(!matched)
        {
            Cluster cl;
            cl.normal_sum = cell->normal;
            cl.normal_unit = cell->normal;
            cl.d_sum = cell->d_origin;
            cl.cells.push_back(cell);
            clusters.push_back(std::move(cl));
        }
    }

    std::sort(clusters.begin(), clusters.end(),
              [](const Cluster& a, const Cluster& b) { return a.cells.size() > b.cells.size(); });

    const double sep_cos = std::cos(15.0 * kDeg2Rad);
    Eigen::Vector3d g_down_hat = Eigen::Vector3d::Zero();
    bool has_grav = false;
    if(gravity_down_lidar != nullptr && gravity_down_lidar->allFinite() && gravity_down_lidar->norm() > 0.5)
    {
        g_down_hat = gravity_down_lidar->normalized();
        has_grav = true;
    }

    for(const auto& cl : clusters)
    {
        if(static_cast<int>(result.size()) >= config.max_planes_per_frame)
            break;
        if(static_cast<int>(cl.cells.size()) < config.plane_min_voxels)
            continue;

        std::size_t total_pts = 0;
        double intensity_sum = 0.0;
        for(const PlanarVoxel* c : cl.cells)
        {
            total_pts += c->points.size();
            intensity_sum += c->intensity_sum;
        }
        if(static_cast<int>(total_pts) < config.plane_min_points)
            continue;

        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        for(const PlanarVoxel* c : cl.cells)
            for(const auto& p : c->points)
                mean += p;
        mean /= static_cast<double>(total_pts);

        Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
        for(const PlanarVoxel* c : cl.cells)
        {
            for(const auto& p : c->points)
            {
                const Eigen::Vector3d q = p - mean;
                cov.noalias() += q * q.transpose();
            }
        }
        cov /= static_cast<double>(total_pts);
        cov = 0.5 * (cov + cov.transpose());

        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov);
        if(es.info() != Eigen::Success || !es.eigenvalues().allFinite() || !es.eigenvectors().allFinite())
            continue;

        Eigen::Vector3d n = es.eigenvectors().col(0).normalized();
        if(n.dot(mean) > 0.0)
            n = -n;
        double d = -n.dot(mean);

        // One trimmed IRLS refit pass against 2.5 * max_rmse outliers
        const double gate_m = std::max(0.08, 2.5 * config.plane_max_rmse_m);
        std::vector<Eigen::Vector3d> inliers;
        inliers.reserve(total_pts);
        for(const PlanarVoxel* c : cl.cells)
            for(const auto& p : c->points)
                if(std::abs(n.dot(p) + d) <= gate_m)
                    inliers.push_back(p);

        if(static_cast<int>(inliers.size()) < config.plane_min_points)
            continue;

        Eigen::Vector3d mean2 = Eigen::Vector3d::Zero();
        for(const auto& p : inliers)
            mean2 += p;
        mean2 /= static_cast<double>(inliers.size());
        Eigen::Matrix3d cov2 = Eigen::Matrix3d::Zero();
        for(const auto& p : inliers)
        {
            const Eigen::Vector3d q = p - mean2;
            cov2.noalias() += q * q.transpose();
        }
        cov2 /= static_cast<double>(inliers.size());
        cov2 = 0.5 * (cov2 + cov2.transpose());

        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es2(cov2);
        if(es2.info() != Eigen::Success || !es2.eigenvalues().allFinite())
            continue;

        n = es2.eigenvectors().col(0).normalized();
        if(n.dot(mean2) > 0.0)
            n = -n;
        d = -n.dot(mean2);

        const double span = 2.0 * std::sqrt(std::max(0.0, es2.eigenvalues()(1) + es2.eigenvalues()(2)));
        if(span < config.plane_min_span_m)
            continue;

        double sq_err = 0.0;
        for(const auto& p : inliers)
        {
            const double r = n.dot(p) + d;
            sq_err += r * r;
        }
        const double rmse = std::sqrt(sq_err / static_cast<double>(inliers.size()));
        if(rmse > config.plane_max_rmse_m)
            continue;

        bool duplicate = false;
        for(const auto& prev : result)
        {
            const double dot = std::clamp(n.dot(prev.normal_lidar), -1.0, 1.0);
            if(dot >= sep_cos && std::abs(d - prev.d_lidar) < 0.35)
            {
                duplicate = true;
                break;
            }
        }
        if(duplicate)
            continue;

        LocalPlaneObservation obs;
        obs.normal_lidar = n;
        obs.d_lidar = d;
        obs.centroid_lidar = mean2;
        obs.rmse_m = rmse;
        obs.span_m = span;
        obs.mean_intensity = intensity_sum / static_cast<double>(total_pts);
        obs.inlier_points = static_cast<int>(inliers.size());
        if(has_grav)
        {
            const bool pointing_up = n.dot(-g_down_hat) > std::cos(45.0 * kDeg2Rad);
            const bool below_sensor = mean2.dot(g_down_hat) > 0.15;
            if(pointing_up && below_sensor && (rmse > 0.025 || obs.mean_intensity < 5.0))
                obs.is_floor_candidate = true;
        }
        PlaneCovarianceParams cov_params;
        cov_params.sensor_range_sigma_m = config.plane_cov_range_sigma_m;
        cov_params.sensor_bearing_sigma_rad = config.plane_cov_bearing_sigma_deg * kDeg2Rad;
        cov_params.min_normal_sigma_rad = config.plane_normal_sigma_deg * kDeg2Rad;
        cov_params.min_dist_sigma_m = config.plane_dist_sigma_m;
        const PlaneCovarianceEstimate cov_est =
            computePlaneTangentCovariance(inliers, mean2, n, cov2, 1.0, cov_params);
        if(cov_est.valid)
        {
            obs.cov_tangent_lidar = cov_est.cov_tangent;
            obs.pca_eigenvalues = cov_est.eigenvalues;
            obs.roughness_inflate = cov_est.roughness_inflate;
        }
        result.push_back(obs);
    }

    return result;
}

bool detectCylinderSection(
    const pcl::PointCloud<pcl::PointXYZINormal>& cloud_lidar,
    const Eigen::Vector3d& axis_hint_lidar,
    const StructuralPriorConfig& config,
    CylinderSectionObservation& out)
{
    out = CylinderSectionObservation{};
    if(!axis_hint_lidar.allFinite() || axis_hint_lidar.norm() < 1e-6 ||
       cloud_lidar.size() < static_cast<std::size_t>(std::max(10, config.cylinder_min_points)))
    {
        return false;
    }

    const Eigen::Vector3d u = axis_hint_lidar.normalized();
    const Eigen::Matrix<double, 3, 2> B = buildPerpBasis(u);

    std::vector<Eigen::Vector2d> pts_2d;
    pts_2d.reserve(cloud_lidar.size() / 2 + 16);
    for(const auto& pt : cloud_lidar.points)
    {
        if(!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
            continue;
        const Eigen::Vector3d p(pt.x, pt.y, pt.z);
        const double axial = p.dot(u);
        if(std::abs(axial) > config.cylinder_slice_half_width_m)
            continue;
        const Eigen::Vector2d q(p.dot(B.col(0)), p.dot(B.col(1)));
        const double rq = q.norm();
        if(rq < config.cylinder_min_radius_m * 0.5 || rq > config.cylinder_max_radius_m + 1.5)
            continue;
        pts_2d.push_back(q);
    }

    out.slice_points = static_cast<int>(pts_2d.size());
    if(static_cast<int>(pts_2d.size()) < config.cylinder_min_points)
        return false;

    const double inlier_tol = std::max(0.08, 2.2 * config.cylinder_max_rmse_m);
    Eigen::Vector2d best_center = Eigen::Vector2d::Zero();
    double best_radius = 0.0;
    int best_inliers = -1;
    double best_score = std::numeric_limits<double>::infinity();

    const std::size_t N = pts_2d.size();
    const std::size_t step = std::max<std::size_t>(1, N / 24);
    for(std::size_t i = 0; i < N; i += step)
    {
        const std::size_t j = (i + N / 3) % N;
        const std::size_t k = (i + (2 * N) / 3) % N;
        Eigen::Vector2d c_try;
        double r_try = 0.0;
        if(!fitCircle3Points(pts_2d[i], pts_2d[j], pts_2d[k], c_try, r_try))
            continue;
        if(r_try < config.cylinder_min_radius_m || r_try > config.cylinder_max_radius_m)
            continue;
        int cnt = 0;
        double sq = 0.0;
        for(const auto& q : pts_2d)
        {
            const double err = std::abs((q - c_try).norm() - r_try);
            if(err <= inlier_tol)
            {
                ++cnt;
                sq += err * err;
            }
        }
        const double avg_sq = cnt > 0 ? sq / static_cast<double>(cnt) : 1e9;
        if(cnt > best_inliers || (cnt == best_inliers && avg_sq < best_score))
        {
            best_inliers = cnt;
            best_score = avg_sq;
            best_center = c_try;
            best_radius = r_try;
        }
    }

    // Fallback algebraic Kasa init centered at origin if triples were collinear
    if(best_inliers < config.cylinder_min_points / 2)
    {
        double mean_r = 0.0;
        for(const auto& q : pts_2d)
            mean_r += q.norm();
        mean_r /= static_cast<double>(N);
        best_center = Eigen::Vector2d::Zero();
        best_radius = std::clamp(mean_r, config.cylinder_min_radius_m, config.cylinder_max_radius_m);
    }

    // Refine using LM on all points near best circle, then strictly on inliers
    std::vector<Eigen::Vector2d> inliers;
    inliers.reserve(N);
    for(const auto& q : pts_2d)
    {
        if(std::abs((q - best_center).norm() - best_radius) <= inlier_tol * 1.5)
            inliers.push_back(q);
    }
    if(static_cast<int>(inliers.size()) < config.cylinder_min_points)
        return false;

    if(!refineCircleLm(inliers, best_center, best_radius, 25))
        return false;
    if(best_radius < config.cylinder_min_radius_m || best_radius > config.cylinder_max_radius_m)
        return false;

    inliers.clear();
    double sq_err = 0.0;
    std::array<bool, 12> sector_hit{};
    sector_hit.fill(false);
    for(const auto& q : pts_2d)
    {
        const Eigen::Vector2d dvec = q - best_center;
        const double dist = dvec.norm();
        const double err = std::abs(dist - best_radius);
        if(err <= inlier_tol)
        {
            inliers.push_back(q);
            sq_err += err * err;
            double ang = std::atan2(dvec.y(), dvec.x());
            if(ang < 0.0)
                ang += 2.0 * 3.14159265358979323846;
            const int sec = std::clamp(static_cast<int>(ang / (2.0 * 3.14159265358979323846) * 12.0), 0, 11);
            sector_hit[static_cast<std::size_t>(sec)] = true;
        }
    }
    if(static_cast<int>(inliers.size()) < config.cylinder_min_points)
        return false;

    // One clean refit purely on final inliers
    if(!refineCircleLm(inliers, best_center, best_radius, 15))
        return false;
    if(best_radius < config.cylinder_min_radius_m || best_radius > config.cylinder_max_radius_m)
        return false;

    sq_err = 0.0;
    sector_hit.fill(false);
    int final_inliers = 0;
    for(const auto& q : pts_2d)
    {
        const Eigen::Vector2d dvec = q - best_center;
        const double err = std::abs(dvec.norm() - best_radius);
        if(err <= inlier_tol)
        {
            ++final_inliers;
            sq_err += err * err;
            double ang = std::atan2(dvec.y(), dvec.x());
            if(ang < 0.0)
                ang += 2.0 * 3.14159265358979323846;
            const int sec = std::clamp(static_cast<int>(ang / (2.0 * 3.14159265358979323846) * 12.0), 0, 11);
            sector_hit[static_cast<std::size_t>(sec)] = true;
        }
    }
    if(final_inliers < config.cylinder_min_points)
        return false;

    int occupied_sectors = 0;
    for(bool hit : sector_hit)
        if(hit)
            ++occupied_sectors;

    const double radial_rmse = std::sqrt(sq_err / static_cast<double>(final_inliers));
    const double inlier_ratio = static_cast<double>(final_inliers) / static_cast<double>(pts_2d.size());

    if(radial_rmse > config.cylinder_max_rmse_m ||
       inlier_ratio < config.cylinder_min_inlier_ratio ||
       occupied_sectors < config.cylinder_min_sectors)
    {
        return false;
    }

    out.valid = true;
    out.axis_lidar = u;
    out.center_perp_lidar = B.col(0) * best_center.x() + B.col(1) * best_center.y();
    out.radius_m = best_radius;
    out.radial_rmse_m = radial_rmse;
    out.inlier_ratio = inlier_ratio;
    out.occupied_sectors = occupied_sectors;
    return true;
}

LocalPlaneAnchorFactor::LocalPlaneAnchorFactor(
    const gtsam::Vector4& measured_abcd,
    const gtsam::SharedNoiseModel& noise_model,
    const gtsam::Key plane_key)
    : Base(noise_model, plane_key), measured_p_(measured_abcd)
{
}

gtsam::Vector LocalPlaneAnchorFactor::evaluateError(
    const gtsam::OrientedPlane3& a_plane,
    boost::optional<gtsam::Matrix&> H) const
{
    gtsam::Matrix33 err_H;
    gtsam::Vector3 err = a_plane.errorVector(measured_p_, H ? &err_H : nullptr);
    if(H)
        *H = err_H;
    return err;
}

gtsam::NonlinearFactor::shared_ptr LocalPlaneAnchorFactor::clone() const
{
    return boost::static_pointer_cast<gtsam::NonlinearFactor>(
        gtsam::NonlinearFactor::shared_ptr(new LocalPlaneAnchorFactor(*this)));
}

bool LocalPlaneAnchorFactor::equals(const gtsam::NonlinearFactor& other, const double tol) const
{
    const auto* rhs = dynamic_cast<const LocalPlaneAnchorFactor*>(&other);
    return rhs && Base::equals(other, tol) && measured_p_.equals(rhs->measured_p_, tol);
}

LocalPlane3Factor::LocalPlane3Factor(
    const gtsam::Vector4& measured_abcd,
    const gtsam::SharedNoiseModel& noise_model,
    const gtsam::Key pose_key,
    const gtsam::Key anchor_pose_key,
    const gtsam::Key plane_key)
    : Base(noise_model, pose_key, anchor_pose_key, plane_key), measured_p_(measured_abcd)
{
}

gtsam::Vector LocalPlane3Factor::evaluateError(
    const gtsam::Pose3& w_T_i,
    const gtsam::Pose3& w_T_a,
    const gtsam::OrientedPlane3& a_plane,
    boost::optional<gtsam::Matrix&> H1,
    boost::optional<gtsam::Matrix&> H2,
    boost::optional<gtsam::Matrix&> H3) const
{
    gtsam::Matrix66 aTi_H_wTa, aTi_H_wTi;
    const gtsam::Pose3 aTi = w_T_a.between(
        w_T_i,
        (H1 || H2) ? &aTi_H_wTa : nullptr,
        (H1 || H2) ? &aTi_H_wTi : nullptr);
    gtsam::Matrix33 pred_H_plane;
    gtsam::Matrix36 pred_H_aTi;
    const gtsam::OrientedPlane3 i_plane = a_plane.transform(
        aTi,
        H3 ? &pred_H_plane : nullptr,
        (H1 || H2) ? &pred_H_aTi : nullptr);
    gtsam::Matrix33 err_H_pred;
    const gtsam::Vector3 err = i_plane.errorVector(
        measured_p_, (H1 || H2 || H3) ? &err_H_pred : nullptr);
    if(H1)
        *H1 = err_H_pred * pred_H_aTi * aTi_H_wTi;
    if(H2)
        *H2 = err_H_pred * pred_H_aTi * aTi_H_wTa;
    if(H3)
        *H3 = err_H_pred * pred_H_plane;
    return err;
}

gtsam::NonlinearFactor::shared_ptr LocalPlane3Factor::clone() const
{
    return boost::static_pointer_cast<gtsam::NonlinearFactor>(
        gtsam::NonlinearFactor::shared_ptr(new LocalPlane3Factor(*this)));
}

bool LocalPlane3Factor::equals(const gtsam::NonlinearFactor& other, const double tol) const
{
    const auto* rhs = dynamic_cast<const LocalPlane3Factor*>(&other);
    return rhs && Base::equals(other, tol) && measured_p_.equals(rhs->measured_p_, tol);
}

InterSegmentPlaneFactor::InterSegmentPlaneFactor(
    const gtsam::Key anchor1_pose_key,
    const gtsam::Key plane1_key,
    const gtsam::Key anchor2_pose_key,
    const gtsam::Key plane2_key,
    const gtsam::SharedNoiseModel& noise_model)
    : Base(noise_model, anchor1_pose_key, plane1_key, anchor2_pose_key, plane2_key)
{
}

gtsam::Vector InterSegmentPlaneFactor::evaluateError(
    const gtsam::Pose3& w_T_a1,
    const gtsam::OrientedPlane3& a1_plane,
    const gtsam::Pose3& w_T_a2,
    const gtsam::OrientedPlane3& a2_plane,
    boost::optional<gtsam::Matrix&> H1,
    boost::optional<gtsam::Matrix&> H2,
    boost::optional<gtsam::Matrix&> H3,
    boost::optional<gtsam::Matrix&> H4) const
{
    gtsam::Matrix66 a1Ta2_H_wTa1, a1Ta2_H_wTa2;
    const gtsam::Pose3 a1_T_a2 = w_T_a1.between(
        w_T_a2,
        (H1 || H3) ? &a1Ta2_H_wTa1 : nullptr,
        (H1 || H3) ? &a1Ta2_H_wTa2 : nullptr);
    gtsam::Matrix33 pred_H_p1;
    gtsam::Matrix36 pred_H_a1Ta2;
    const gtsam::OrientedPlane3 pred_p2 = a1_plane.transform(
        a1_T_a2,
        H2 ? &pred_H_p1 : nullptr,
        (H1 || H3) ? &pred_H_a1Ta2 : nullptr);
    gtsam::Matrix33 err_H_pred, err_H_p2;
    const gtsam::Vector3 err = pred_p2.errorVector(
        a2_plane,
        (H1 || H2 || H3) ? &err_H_pred : nullptr,
        H4 ? &err_H_p2 : nullptr);
    if(H1)
        *H1 = err_H_pred * pred_H_a1Ta2 * a1Ta2_H_wTa1;
    if(H2)
        *H2 = err_H_pred * pred_H_p1;
    if(H3)
        *H3 = err_H_pred * pred_H_a1Ta2 * a1Ta2_H_wTa2;
    if(H4)
        *H4 = err_H_p2;
    return err;
}

gtsam::NonlinearFactor::shared_ptr InterSegmentPlaneFactor::clone() const
{
    return boost::static_pointer_cast<gtsam::NonlinearFactor>(
        gtsam::NonlinearFactor::shared_ptr(new InterSegmentPlaneFactor(*this)));
}

bool InterSegmentPlaneFactor::equals(const gtsam::NonlinearFactor& other, const double tol) const
{
    const auto* rhs = dynamic_cast<const InterSegmentPlaneFactor*>(&other);
    return rhs && Base::equals(other, tol);
}

CylinderSectionFactor::CylinderSectionFactor(
    const gtsam::Key root_pose_key,
    const gtsam::Key curr_pose_key,
    const Eigen::Vector3d& c_root_lidar,
    const Eigen::Vector3d& c_curr_lidar,
    const Eigen::Vector3d& u_curr_lidar,
    const Eigen::Matrix<double, 3, 2>& B_perp_root,
    const gtsam::SharedNoiseModel& noise_model)
    : Base(noise_model, root_pose_key, curr_pose_key),
      c_root_(c_root_lidar),
      c_curr_(c_curr_lidar),
      u_curr_(u_curr_lidar.norm() > 1e-9 ? u_curr_lidar.normalized() : Eigen::Vector3d::UnitX()),
      B_perp_(B_perp_root)
{
}

gtsam::Vector CylinderSectionFactor::evaluateError(
    const gtsam::Pose3& root_pose,
    const gtsam::Pose3& curr_pose,
    boost::optional<gtsam::Matrix&> H1,
    boost::optional<gtsam::Matrix&> H2) const
{
    const Eigen::Matrix3d R0 = root_pose.rotation().matrix();
    const Eigen::Vector3d t0 = root_pose.translation();
    const Eigen::Matrix3d Rk = curr_pose.rotation().matrix();
    const Eigen::Vector3d tk = curr_pose.translation();

    const Eigen::Matrix3d R0k = R0.transpose() * Rk;
    const Eigen::Vector3d c_hat_0 = R0.transpose() * (Rk * c_curr_ + tk - t0);
    const Eigen::Vector3d u_hat_0 = R0k * u_curr_;

    gtsam::Vector4 err;
    err.head<2>() = B_perp_.transpose() * (c_hat_0 - c_root_);
    err.tail<2>() = B_perp_.transpose() * u_hat_0;

    if(H1)
    {
        gtsam::Matrix46 J1 = gtsam::Matrix46::Zero();
        // Right perturbation T0' = T0 * Exp([dtheta; dp]):
        // delta(R0^T w) = [R0^T w]_x dtheta; delta(-R0^T t0) = -dp
        J1.block<2, 3>(0, 0) = B_perp_.transpose() * skewSymmetric(c_hat_0);
        J1.block<2, 3>(0, 3) = -B_perp_.transpose();
        J1.block<2, 3>(2, 0) = B_perp_.transpose() * skewSymmetric(u_hat_0);
        *H1 = J1;
    }
    if(H2)
    {
        gtsam::Matrix46 J2 = gtsam::Matrix46::Zero();
        // Right perturbation Tk' = Tk * Exp([dtheta; dp]):
        // delta(Rk v) = -Rk [v]_x dtheta; delta(tk) = Rk dp
        J2.block<2, 3>(0, 0) = -B_perp_.transpose() * R0k * skewSymmetric(c_curr_);
        J2.block<2, 3>(0, 3) = B_perp_.transpose() * R0k;
        J2.block<2, 3>(2, 0) = -B_perp_.transpose() * R0k * skewSymmetric(u_curr_);
        *H2 = J2;
    }
    return err;
}

gtsam::NonlinearFactor::shared_ptr CylinderSectionFactor::clone() const
{
    return boost::static_pointer_cast<gtsam::NonlinearFactor>(
        gtsam::NonlinearFactor::shared_ptr(new CylinderSectionFactor(*this)));
}

bool CylinderSectionFactor::equals(const gtsam::NonlinearFactor& other, const double tol) const
{
    const auto* rhs = dynamic_cast<const CylinderSectionFactor*>(&other);
    if(!rhs || !Base::equals(other, tol))
        return false;
    return c_root_.isApprox(rhs->c_root_, tol) &&
           c_curr_.isApprox(rhs->c_curr_, tol) &&
           u_curr_.isApprox(rhs->u_curr_, tol) &&
           B_perp_.isApprox(rhs->B_perp_, tol);
}

BiasDecoupledGravityFactor::BiasDecoupledGravityFactor(
    const gtsam::Key pose_key,
    const gtsam::Key calib_key,
    const Eigen::Vector3d& g_ref_world,
    const Eigen::Matrix<double, 3, 2>& M_world,
    const Eigen::Vector3d& meas_down_lidar,
    const Eigen::Matrix<double, 3, 2>& B_body,
    const gtsam::SharedNoiseModel& noise_model)
    : Base(noise_model, pose_key, calib_key),
      g_ref_world_(g_ref_world.norm() > 1e-9 ? g_ref_world.normalized() : Eigen::Vector3d(0.0, 0.0, -1.0)),
      M_world_(M_world),
      meas_down_lidar_(meas_down_lidar.norm() > 1e-9 ? meas_down_lidar.normalized() : Eigen::Vector3d(0.0, 0.0, -1.0)),
      B_body_(B_body)
{
}

gtsam::Vector BiasDecoupledGravityFactor::evaluateError(
    const gtsam::Pose3& w_T_l,
    const gtsam::Vector2& b_tilt,
    boost::optional<gtsam::Matrix&> H1,
    boost::optional<gtsam::Matrix&> H2) const
{
    const Eigen::Vector3d u = g_ref_world_ - M_world_ * b_tilt;
    const double n = u.norm();
    if(!std::isfinite(n) || n < 1e-6)
    {
        if(H1) *H1 = gtsam::Matrix::Zero(2, 6);
        if(H2) *H2 = gtsam::Matrix::Zero(2, 2);
        return gtsam::Vector2::Zero();
    }

    const Eigen::Vector3d g_w = u / n;
    const Eigen::Matrix3d R_wl = w_T_l.rotation().matrix();
    const Eigen::Matrix3d R_lw = R_wl.transpose();
    const Eigen::Vector3d g_pred_l = R_lw * g_w;

    const gtsam::Vector2 err = B_body_.transpose() * (g_pred_l - meas_down_lidar_) + b_tilt;

    if(H1)
    {
        gtsam::Matrix J1 = gtsam::Matrix::Zero(2, 6);
        // Right perturbation R_wl' = R_wl * Exp(dtheta) => delta(R_wl^T g_w) = [g_pred_l]_x dtheta
        J1.leftCols<3>() = B_body_.transpose() * skewSymmetric(g_pred_l);
        *H1 = J1;
    }
    if(H2)
    {
        const Eigen::Matrix<double, 3, 2> J_gw =
            -((Eigen::Matrix3d::Identity() - g_w * g_w.transpose()) * M_world_) / n;
        *H2 = B_body_.transpose() * R_lw * J_gw + Eigen::Matrix2d::Identity();
    }
    return err;
}

gtsam::NonlinearFactor::shared_ptr BiasDecoupledGravityFactor::clone() const
{
    return boost::static_pointer_cast<gtsam::NonlinearFactor>(
        gtsam::NonlinearFactor::shared_ptr(new BiasDecoupledGravityFactor(*this)));
}

bool BiasDecoupledGravityFactor::equals(const gtsam::NonlinearFactor& other, const double tol) const
{
    const auto* rhs = dynamic_cast<const BiasDecoupledGravityFactor*>(&other);
    if(!rhs || !Base::equals(other, tol))
        return false;
    return g_ref_world_.isApprox(rhs->g_ref_world_, tol) &&
           M_world_.isApprox(rhs->M_world_, tol) &&
           meas_down_lidar_.isApprox(rhs->meas_down_lidar_, tol) &&
           B_body_.isApprox(rhs->B_body_, tol);
}

void StructuralPriorManager::resetSession()
{
    active_planes_.clear();
    cylinder_track_ = CylinderSegmentTrack{};
    active_seg_ = ActiveSegmentBuffer{};
    matured_segments_.clear();
    last_median_plane_norm_res_ = 0.0;
    last_median_bridge_norm_res_ = 0.0;
    plane_res_window_.clear();
    bridge_res_window_.clear();
    recent_bridges_.clear();
}

void StructuralPriorManager::bindNewIsamFactorIndices(
    const gtsam::FactorIndices& new_indices,
    const std::vector<StructuralStepReport::PendingSmartFactorSlot>& slots)
{
    for(const auto& slot : slots)
    {
        if(slot.graph_index >= new_indices.size())
            continue;
        for(auto& tr : active_planes_)
        {
            if(tr.plane_id == slot.plane_id)
            {
                tr.in_isam = true;
                tr.isam_factor_idx = new_indices[slot.graph_index];
                break;
            }
        }
    }
}

RollPitchSupportSummary StructuralPriorManager::currentRollPitchSupport(const std::size_t kf_id) const
{
    RollPitchSupportSummary summary;
    double span_sum = 0.0;
    double chain_sum = 0.0;
    for(const auto& tr : active_planes_)
    {
        if(kf_id > tr.last_kf_id &&
           static_cast<int>(kf_id - tr.last_kf_id) > config_.plane_max_gap_keyframes)
        {
            continue;
        }
        ++summary.active_tracks;
        if(tr.initialized_in_graph)
        {
            ++summary.initialized_tracks;
            const double local_span = std::max(0.0, tr.last_arc_len_m - tr.start_arc_len_m);
            span_sum += local_span;
            chain_sum += tr.inherited_chain_span_m + local_span;
            if(tr.has_parent_bridge)
            {
                ++summary.bridged_tracks;
            }
        }
    }
    if(summary.initialized_tracks > 0)
    {
        const double denom = static_cast<double>(summary.initialized_tracks);
        summary.mean_track_span_m = span_sum / denom;
        summary.mean_chain_span_m = chain_sum / denom;
    }

    const std::size_t plane_win = static_cast<std::size_t>(std::max(1, config_.plane_residual_window_frames));
    std::vector<double> win_norm_res;
    std::vector<double> win_grav_ratio;
    for(const auto& e : plane_res_window_)
    {
        if(kf_id >= e.kf_id && (kf_id - e.kf_id) <= plane_win)
        {
            win_norm_res.push_back(e.median_norm_res);
            win_grav_ratio.push_back(e.grav_inconsistent_ratio);
        }
    }
    if(!win_norm_res.empty())
    {
        summary.has_residual_stats = true;
        summary.median_plane_norm_res = computeMedian(std::move(win_norm_res));
        summary.grav_inconsistent_ratio = computeMedian(std::move(win_grav_ratio));
    }

    const std::size_t bridge_win = static_cast<std::size_t>(std::max(10, 2 * config_.plane_residual_window_frames));
    std::vector<double> win_bridge_res;
    for(const auto& e : bridge_res_window_)
    {
        if(kf_id >= e.kf_id && (kf_id - e.kf_id) <= bridge_win)
        {
            win_bridge_res.push_back(e.norm_res);
        }
    }
    if(!win_bridge_res.empty())
    {
        summary.has_bridge_stats = true;
        summary.median_bridge_norm_res = computeMedian(std::move(win_bridge_res));
    }

    if(summary.has_residual_stats && summary.has_bridge_stats)
    {
        summary.combined_struct_norm_res =
            std::max(summary.median_plane_norm_res, summary.median_bridge_norm_res);
    }
    else if(summary.has_residual_stats)
    {
        summary.combined_struct_norm_res = summary.median_plane_norm_res;
    }
    else if(summary.has_bridge_stats)
    {
        summary.combined_struct_norm_res = summary.median_bridge_norm_res;
    }
    return summary;
}

bool StructuralPriorManager::tryAddInterSegmentBridge(
    const std::size_t kf_id,
    const PlaneLandmarkTrack& child,
    const gtsam::OrientedPlane3& child_init_plane,
    const double plane_arb_sigma_scale,
    const gtsam::ISAM2& isam,
    gtsam::NonlinearFactorGraph& graph,
    const gtsam::Values& initial_estimates,
    const gtsam::Values& optimized_estimates,
    StructuralStepReport& report)
{
    if(!config_.enable_inter_segment_plane_bridge || !child.has_parent_bridge)
        return false;
    if(child.parent_anchor_kf_id == child.anchor_kf_id || child.parent_plane_id == child.plane_id)
        return false;
    if(config_.plane_bridge_max_parent_norm_res > 0.0 &&
       child.parent_norm_res_count > 0 &&
       child.parent_mean_norm_res > config_.plane_bridge_max_parent_norm_res)
    {
        return false;
    }

    const gtsam::Symbol a1_sym('x', child.parent_anchor_kf_id);
    const gtsam::Symbol p1_sym('p', child.parent_plane_id);
    const gtsam::Symbol a2_sym('x', child.anchor_kf_id);
    const gtsam::Symbol p2_sym('p', child.plane_id);

    Eigen::Isometry3d w_T_a1 = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d w_T_a2 = Eigen::Isometry3d::Identity();
    if(!isPoseAvailable(a1_sym, isam, initial_estimates, optimized_estimates) ||
       !isPoseAvailable(a2_sym, isam, initial_estimates, optimized_estimates) ||
       !getCurrentPose(a1_sym, initial_estimates, optimized_estimates, w_T_a1) ||
       !getCurrentPose(a2_sym, initial_estimates, optimized_estimates, w_T_a2))
    {
        return false;
    }

    gtsam::OrientedPlane3 p1;
    if(optimized_estimates.exists(p1_sym))
        p1 = optimized_estimates.at<gtsam::OrientedPlane3>(p1_sym);
    else if(initial_estimates.exists(p1_sym))
        p1 = initial_estimates.at<gtsam::OrientedPlane3>(p1_sym);
    else
        return false;

    const gtsam::Pose3 pose_a1(gtsam::Rot3(w_T_a1.linear()), gtsam::Point3(w_T_a1.translation()));
    const gtsam::Pose3 pose_a2(gtsam::Rot3(w_T_a2.linear()), gtsam::Point3(w_T_a2.translation()));
    const gtsam::Pose3 a1_T_a2 = pose_a1.between(pose_a2);
    const gtsam::OrientedPlane3 pred_p2 = p1.transform(a1_T_a2);

    const double max_ang_rad = config_.plane_bridge_max_angle_deg * kDeg2Rad;
    const double min_dot = std::max(0.5, std::cos(max_ang_rad));
    const double local_dist_err = std::abs(
        pred_p2.normal().unitVector().dot(child.anchor_centroid_lidar) + pred_p2.distance());
    if(pred_p2.normal().unitVector().dot(child_init_plane.normal().unitVector()) < min_dot ||
       local_dist_err > config_.plane_bridge_max_dist_m * 1.5)
    {
        return false;
    }

    if(config_.plane_bridge_max_chain_angle_deg > 0.0 &&
       child.has_chain_root &&
       child.chain_root_plane_id != child.parent_plane_id)
    {
        const gtsam::Symbol root_a_sym('x', child.chain_root_anchor_kf_id);
        const gtsam::Symbol root_p_sym('p', child.chain_root_plane_id);
        Eigen::Isometry3d w_T_root = Eigen::Isometry3d::Identity();
        gtsam::OrientedPlane3 p_root;
        bool have_root_p = false;
        if(optimized_estimates.exists(root_p_sym))
        {
            p_root = optimized_estimates.at<gtsam::OrientedPlane3>(root_p_sym);
            have_root_p = true;
        }
        else if(initial_estimates.exists(root_p_sym))
        {
            p_root = initial_estimates.at<gtsam::OrientedPlane3>(root_p_sym);
            have_root_p = true;
        }
        if(!have_root_p ||
           !getCurrentPose(root_a_sym, initial_estimates, optimized_estimates, w_T_root))
        {
            return false;
        }
        const gtsam::Pose3 pose_root(gtsam::Rot3(w_T_root.linear()), gtsam::Point3(w_T_root.translation()));
        const gtsam::OrientedPlane3 pred_from_root = p_root.transform(pose_root.between(pose_a2));
        const double min_root_dot = std::cos(config_.plane_bridge_max_chain_angle_deg * kDeg2Rad);
        if(pred_from_root.normal().unitVector().dot(child_init_plane.normal().unitVector()) < min_root_dot)
        {
            return false;
        }
    }

    // Independent multi-observation verification across child's buffered LiDAR frames
    if(config_.plane_bridge_require_multi_obs && !child.buffered_obs.empty())
    {
        const double gross_min_dot = std::max(0.2, std::cos(2.0 * max_ang_rad));
        const double max_obs_dist = config_.plane_bridge_max_dist_m * 1.5;
        int obs_pass = 0;
        for(const auto& bo : child.buffered_obs)
        {
            const gtsam::Symbol bk_sym('x', bo.kf_id);
            Eigen::Isometry3d w_T_bk = Eigen::Isometry3d::Identity();
            if(!getCurrentPose(bk_sym, initial_estimates, optimized_estimates, w_T_bk))
            {
                ++report.plane_bridges_rejected_multi_obs;
                return false;
            }
            const gtsam::Pose3 pose_bk(gtsam::Rot3(w_T_bk.linear()), gtsam::Point3(w_T_bk.translation()));
            const gtsam::OrientedPlane3 pred_pk = p1.transform(pose_a1.between(pose_bk));
            const Eigen::Vector3d n_obs = bo.local_abcd.head<3>().normalized();
            const double ang_dot = pred_pk.normal().unitVector().dot(n_obs);
            const double dist_obs = std::abs(pred_pk.normal().unitVector().dot(bo.centroid_lidar) + pred_pk.distance());
            if(ang_dot < gross_min_dot || dist_obs > 2.0 * max_obs_dist)
            {
                ++report.plane_bridges_rejected_multi_obs;
                return false;
            }
            if(ang_dot >= min_dot && dist_obs <= max_obs_dist)
            {
                ++obs_pass;
            }
        }
        const int req_pass = std::min<int>(2, static_cast<int>(child.buffered_obs.size()));
        if(obs_pass < req_pass)
        {
            ++report.plane_bridges_rejected_multi_obs;
            return false;
        }
    }

    double bridge_grav_scale = 1.0;
    if(config_.enable_plane_gravity_invariance &&
       child.parent_has_grav_angle && child.has_anchor_grav_angle)
    {
        const double delta_theta = std::abs(child.anchor_grav_angle_rad - child.parent_grav_angle_rad);
        const double base_sigma_rad = std::max(0.0, config_.plane_gravity_base_sigma_deg) * kDeg2Rad;
        const double envelope = std::sqrt(
            child.parent_grav_sigma_rad * child.parent_grav_sigma_rad +
            child.anchor_grav_sigma_rad * child.anchor_grav_sigma_rad +
            base_sigma_rad * base_sigma_rad);
        if(delta_theta > max_ang_rad + envelope)
            return false;
        const double scale_rad = std::max(1e-3, config_.plane_gravity_scale_deg * kDeg2Rad);
        const double excess = std::max(0.0, delta_theta - envelope) / scale_rad;
        const double max_inf = std::max(1.0, config_.plane_gravity_max_inflate);
        bridge_grav_scale = std::min(max_inf, std::sqrt(1.0 + excess * excess));
    }

    const double floor_scale = child.is_floor_candidate ? config_.plane_floor_sigma_scale : 1.0;
    const double base_sn = (config_.plane_bridge_normal_sigma_deg * kDeg2Rad) *
        child.bridge_mu_scale * floor_scale * bridge_grav_scale;
    const double base_sd = config_.plane_bridge_dist_sigma_m * child.bridge_mu_scale * floor_scale;

    double unc_sn = base_sn;
    double unc_sd = base_sd;
    if(config_.plane_bridge_use_uncertainty_scale)
    {
        const double L0 = std::max(1.0, config_.plane_max_segment_arc_m);
        const double seg_arc = std::max(0.0, child.start_arc_len_m - child.parent_start_arc_len_m);
        const double arc_excess = std::max(0.0, seg_arc - L0);
        const double arc_scale = std::sqrt(1.0 + arc_excess / L0);
        unc_sn *= arc_scale;
        unc_sd *= arc_scale;

        if(isam.valueExists(a1_sym) && isam.valueExists(a2_sym))
        {
            try
            {
                const gtsam::Matrix cov1 = isam.marginalCovariance(a1_sym);
                const gtsam::Matrix cov2 = isam.marginalCovariance(a2_sym);
                if(cov1.rows() == 6 && cov1.cols() == 6 && cov1.allFinite() &&
                   cov2.rows() == 6 && cov2.cols() == 6 && cov2.allFinite())
                {
                    const double rot_tr1 = std::max(0.0, cov1.topLeftCorner<3, 3>().trace());
                    const double rot_tr2 = std::max(0.0, cov2.topLeftCorner<3, 3>().trace());
                    const double trans_tr1 = std::max(0.0, cov1.bottomRightCorner<3, 3>().trace());
                    const double trans_tr2 = std::max(0.0, cov2.bottomRightCorner<3, 3>().trace());
                    const double rel_rot_var = std::max(0.0, rot_tr2 - rot_tr1) / 3.0;
                    const double rel_trans_var = std::max(0.0, trans_tr2 - trans_tr1) / 3.0;
                    unc_sn = std::min(base_sn * 4.0, std::hypot(unc_sn, std::sqrt(rel_rot_var)));
                    unc_sd = std::min(base_sd * 4.0, std::hypot(unc_sd, std::sqrt(rel_trans_var)));
                }
            }
            catch(const std::exception&)
            {
                // Fall back to arc-excess uncertainty scale
            }
        }
    }

    const gtsam::Vector3 init_err = pred_p2.errorVector(child_init_plane);
    const double init_norm_res = std::sqrt(
        std::pow(init_err(0) / std::max(1e-4, unc_sn), 2.0) +
        std::pow(init_err(1) / std::max(1e-4, unc_sn), 2.0) +
        std::pow(init_err(2) / std::max(1e-4, unc_sd), 2.0));
    bridge_res_window_.push_back(BridgeResidualEntry{kf_id, init_norm_res});
    while(bridge_res_window_.size() > 64u)
        bridge_res_window_.pop_front();
    last_median_bridge_norm_res_ = init_norm_res;

    const double arb_scale = std::clamp(plane_arb_sigma_scale, 1.0, 10.0);
    const double sn = unc_sn * arb_scale;
    const double sd = unc_sd;
    const auto noise = makePlaneObsNoise(sn, sd, config_.plane_bridge_dcs_c);
    graph.add(InterSegmentPlaneFactor(a1_sym, p1_sym, a2_sym, p2_sym, noise));
    recent_bridges_.push_back(BridgeRecord{
        kf_id, a1_sym, p1_sym, a2_sym, p2_sym, unc_sn, unc_sd, config_.plane_bridge_dcs_c, false});
    if(recent_bridges_.size() > 16u)
    {
        recent_bridges_.erase(recent_bridges_.begin());
    }
    ++report.plane_bridges_added;
    ++total_plane_bridges_;
    return true;
}

StructuralStepReport StructuralPriorManager::processKeyframe(
    const std::size_t kf_id,
    const double arc_len_m,
    const Eigen::Isometry3d& world_T_lidar,
    const pcl::PointCloud<pcl::PointXYZINormal>::ConstPtr& cloud_lidar,
    const GeometrySnapshot& geometry,
    const Eigen::Vector3d* gravity_down_lidar,
    const bool quarantined,
    const gtsam::ISAM2& isam,
    gtsam::NonlinearFactorGraph& graph,
    gtsam::Values& initial_estimates,
    const gtsam::Values& optimized_estimates,
    const MeasuredGravityHint* measured_gravity,
    const double plane_arb_sigma_scale,
    const Eigen::Isometry3d* odom_pose_lidar,
    const Matrix6* prior_pose_cov_lidar)
{
    StructuralStepReport report;
    const double arb_scale = std::clamp(plane_arb_sigma_scale, 1.0, 10.0);
    if(quarantined || !cloud_lidar || cloud_lidar->empty() || !world_T_lidar.matrix().allFinite())
    {
        if(quarantined)
        {
            cylinder_track_.active = false;
        }
        return report;
    }

    const gtsam::Symbol curr_sym('x', kf_id);
    if(!isPoseAvailable(curr_sym, isam, initial_estimates, optimized_estimates))
        return report;

    const double min_mu = (geometry.mu_valid && geometry.mu.allFinite())
        ? std::max(0.0, geometry.mu(0))
        : 0.0;

    // 1. Piecewise Local Plane Constraints (legacy anchored vs M2/M3 gauge-free Schur)
    if(config_.enable_plane_priors && config_.structural_backend_mode == "gauge_free")
    {
        const Eigen::Isometry3d& odom_T =
            (odom_pose_lidar != nullptr && odom_pose_lidar->matrix().allFinite())
                ? *odom_pose_lidar
                : world_T_lidar;
        report = processKeyframeGaugeFree(
            kf_id, arc_len_m, world_T_lidar, odom_T, cloud_lidar, geometry,
            gravity_down_lidar, isam, graph, initial_estimates, optimized_estimates,
            measured_gravity, arb_scale, prior_pose_cov_lidar);
    }
    else if(config_.enable_plane_priors)
    {
        active_planes_.erase(
            std::remove_if(active_planes_.begin(), active_planes_.end(),
                           [&](const PlaneLandmarkTrack& t) {
                               return (kf_id > t.last_kf_id) &&
                                      (static_cast<int>(kf_id - t.last_kf_id) > config_.plane_max_gap_keyframes);
                           }),
            active_planes_.end());

        const bool mu_admits_plane = !geometry.mu_valid || config_.plane_mu_hard_cutoff <= 0.0 ||
            min_mu <= config_.plane_mu_hard_cutoff;
        if(mu_admits_plane)
        {
            const auto planes = extractLocalPlanes(*cloud_lidar, config_, gravity_down_lidar);
            report.planes_extracted = static_cast<int>(planes.size());

            const double mu_scale = geometry.mu_valid
                ? std::min(4.0, std::sqrt(1.0 + min_mu / std::max(1e-6, config_.plane_mu_thresh)))
                : 1.0;

            const double max_ang_cos = std::cos(config_.plane_max_angle_deg * kDeg2Rad);
            const std::size_t existing_tracks = active_planes_.size();
            std::vector<std::uint8_t> track_used(existing_tracks, 0u);
            std::vector<double> step_norm_residuals;

            for(const auto& obs : planes)
            {
                const gtsam::OrientedPlane3 pred_world =
                    localPlaneToWorld(world_T_lidar, obs.normal_lidar, obs.d_lidar);
                const Eigen::Vector3d n_w = pred_world.normal().unitVector();
                const double d_w = pred_world.distance();
                const Eigen::Vector3d c_w = world_T_lidar * obs.centroid_lidar;

                const double floor_scale = obs.is_floor_candidate ? config_.plane_floor_sigma_scale : 1.0;
                const double sigma_n = (config_.plane_normal_sigma_deg * kDeg2Rad) * mu_scale * floor_scale;
                const double sigma_d = config_.plane_dist_sigma_m * mu_scale * floor_scale;

                int best_idx = -1;
                double best_d_err = config_.plane_max_dist_m;
                for(std::size_t ti = 0; ti < existing_tracks; ++ti)
                {
                    if(track_used[ti] != 0u)
                        continue;
                    const PlaneLandmarkTrack& tr = active_planes_[ti];
                    if((arc_len_m - tr.start_arc_len_m) > config_.plane_max_segment_arc_m)
                        continue;

                    Eigen::Vector3d ref_n = tr.normal_map;
                    double ref_d = tr.d_map;
                    const gtsam::Symbol p_sym('p', tr.plane_id);
                    const gtsam::Symbol anchor_sym('x', tr.anchor_kf_id);
                    Eigen::Isometry3d world_T_anchor = Eigen::Isometry3d::Identity();
                    if(tr.initialized_in_graph && optimized_estimates.exists(p_sym) &&
                       getCurrentPose(anchor_sym, initial_estimates, optimized_estimates, world_T_anchor))
                    {
                        const auto opt_a_p = optimized_estimates.at<gtsam::OrientedPlane3>(p_sym);
                        const gtsam::OrientedPlane3 world_p = localPlaneToWorld(
                            world_T_anchor, opt_a_p.normal().unitVector(), opt_a_p.distance());
                        ref_n = world_p.normal().unitVector();
                        ref_d = world_p.distance();
                    }

                    const double dot = std::clamp(n_w.dot(ref_n), -1.0, 1.0);
                    const double d_err = config_.plane_use_centroid_dist_matching
                        ? std::abs(ref_n.dot(c_w) + ref_d)
                        : std::abs(d_w - ref_d);
                    if(dot >= max_ang_cos && d_err < best_d_err)
                    {
                        best_d_err = d_err;
                        best_idx = static_cast<int>(ti);
                    }
                }

                BufferedPlaneObs bobs{kf_id, obs.abcd(), obs.centroid_lidar, sigma_n, sigma_d};
                const bool have_meas_grav = config_.enable_plane_gravity_invariance &&
                    measured_gravity != nullptr && measured_gravity->valid &&
                    measured_gravity->down_lidar.allFinite() &&
                    measured_gravity->down_lidar.norm() > 1e-6;
                const Eigen::Vector3d g_meas_dir = have_meas_grav
                    ? measured_gravity->down_lidar.normalized()
                    : Eigen::Vector3d::UnitZ();
                const double g_meas_sigma = have_meas_grav
                    ? std::max(0.0, measured_gravity->sigma_rad)
                    : 0.0;
                const Eigen::Vector3d n_obs_dir = obs.normal_lidar.normalized();

                if(best_idx >= 0)
                {
                    track_used[static_cast<std::size_t>(best_idx)] = 1u;
                    PlaneLandmarkTrack& tr = active_planes_[static_cast<std::size_t>(best_idx)];
                    tr.last_kf_id = kf_id;
                    tr.last_arc_len_m = arc_len_m;

                    // Zero-Manhattan cross-frame gravity angle invariance (only inflates normal sigma on bending/mismatch)
                    double grav_inv_scale = 1.0;
                    if(have_meas_grav)
                    {
                        const double theta_k = std::acos(std::clamp(n_obs_dir.dot(g_meas_dir), -1.0, 1.0));
                        if(!tr.has_anchor_grav_angle)
                        {
                            tr.has_anchor_grav_angle = true;
                            tr.anchor_grav_angle_rad = theta_k;
                            tr.anchor_grav_sigma_rad = g_meas_sigma;
                        }
                        else
                        {
                            const double delta_theta = std::abs(theta_k - tr.anchor_grav_angle_rad);
                            const double base_sigma_rad =
                                std::max(0.0, config_.plane_gravity_base_sigma_deg) * kDeg2Rad;
                            const double envelope = std::sqrt(
                                tr.anchor_grav_sigma_rad * tr.anchor_grav_sigma_rad +
                                g_meas_sigma * g_meas_sigma +
                                base_sigma_rad * base_sigma_rad);
                            const double scale_rad =
                                std::max(1e-3, config_.plane_gravity_scale_deg * kDeg2Rad);
                            const double excess = std::max(0.0, delta_theta - envelope) / scale_rad;
                            const double max_inf = std::max(1.0, config_.plane_gravity_max_inflate);
                            grav_inv_scale = std::min(max_inf, std::sqrt(1.0 + excess * excess));
                            ++report.plane_grav_inv_checks;
                            ++total_plane_grav_inv_checks_;
                            report.plane_max_delta_theta_g_deg =
                                std::max(report.plane_max_delta_theta_g_deg, delta_theta / kDeg2Rad);
                            if(grav_inv_scale > 1.001)
                            {
                                ++report.plane_grav_inv_inflated;
                                ++total_plane_grav_inv_inflated_;
                            }
                        }
                    }
                    bobs.sigma_n_rad *= grav_inv_scale;

                    if(!tr.initialized_in_graph)
                    {
                        tr.buffered_obs.push_back(bobs);
                        if(static_cast<int>(tr.buffered_obs.size()) >= std::max(1, config_.plane_min_track_obs))
                        {
                            const gtsam::Symbol p_sym('p', tr.plane_id);
                            const gtsam::Symbol anchor_sym('x', tr.anchor_kf_id);
                            const gtsam::OrientedPlane3 init_a_p(tr.buffered_obs.front().local_abcd);
                            bool all_poses_ok =
                                isPoseAvailable(anchor_sym, isam, initial_estimates, optimized_estimates);
                            for(const auto& bo : tr.buffered_obs)
                            {
                                if(!all_poses_ok ||
                                   !isPoseAvailable(gtsam::Symbol('x', bo.kf_id), isam, initial_estimates, optimized_estimates))
                                {
                                    all_poses_ok = false;
                                    break;
                                }
                            }
                            if(all_poses_ok && !initial_estimates.exists(p_sym) && !optimized_estimates.exists(p_sym))
                            {
                                initial_estimates.insert(p_sym, init_a_p);
                                for(const auto& bo : tr.buffered_obs)
                                {
                                    if(bo.kf_id == tr.anchor_kf_id)
                                    {
                                        gtsam::Vector3 sigmas(bo.sigma_n_rad, bo.sigma_n_rad, bo.sigma_d_m);
                                        const auto noise = gtsam::noiseModel::Diagonal::Sigmas(sigmas);
                                        graph.add(LocalPlaneAnchorFactor(bo.local_abcd, noise, p_sym));
                                    }
                                    else
                                    {
                                        const auto noise = makePlaneObsNoise(
                                            bo.sigma_n_rad * arb_scale, bo.sigma_d_m, config_.plane_dcs_c);
                                        graph.add(LocalPlane3Factor(
                                            bo.local_abcd, noise, gtsam::Symbol('x', bo.kf_id), anchor_sym, p_sym));
                                    }
                                    ++report.plane_factors_added;
                                    ++total_plane_factors_;
                                }
                                tr.initialized_in_graph = true;
                                ++report.plane_landmarks_created;
                                const bool bridged = tryAddInterSegmentBridge(
                                    kf_id, tr, init_a_p, arb_scale,
                                    isam, graph, initial_estimates, optimized_estimates, report);
                                if(bridged)
                                {
                                    for(auto& p : active_planes_)
                                    {
                                        if(p.plane_id == tr.parent_plane_id)
                                            p.has_bridged_successor = true;
                                    }
                                }
                                else if(tr.has_parent_bridge)
                                {
                                    tr.has_parent_bridge = false;
                                    tr.inherited_chain_span_m = 0.0;
                                    tr.chain_root_plane_id = tr.plane_id;
                                    tr.chain_root_anchor_kf_id = tr.anchor_kf_id;
                                }
                                tr.buffered_obs.clear();
                            }
                        }
                    }
                    else
                    {
                        const gtsam::Symbol p_sym('p', tr.plane_id);
                        const gtsam::Symbol anchor_sym('x', tr.anchor_kf_id);
                        Eigen::Isometry3d world_T_anchor = Eigen::Isometry3d::Identity();
                        if(!isPoseAvailable(anchor_sym, isam, initial_estimates, optimized_estimates) ||
                           !getCurrentPose(anchor_sym, initial_estimates, optimized_estimates, world_T_anchor))
                        {
                            continue;
                        }
                        gtsam::OrientedPlane3 cur_a_p(gtsam::Unit3(obs.normal_lidar), obs.d_lidar);
                        if(optimized_estimates.exists(p_sym))
                            cur_a_p = optimized_estimates.at<gtsam::OrientedPlane3>(p_sym);
                        else if(initial_estimates.exists(p_sym))
                            cur_a_p = initial_estimates.at<gtsam::OrientedPlane3>(p_sym);

                        const Eigen::Isometry3d anchor_T_curr = world_T_anchor.inverse() * world_T_lidar;
                        const gtsam::Pose3 pose_anchor_curr(
                            gtsam::Rot3(anchor_T_curr.linear()), gtsam::Point3(anchor_T_curr.translation()));
                        const gtsam::OrientedPlane3 pred_curr = cur_a_p.transform(pose_anchor_curr);
                        // Guard against near-orthogonal normals where Unit3::errorVector Jacobian vanishes.
                        if(pred_curr.normal().unitVector().dot(obs.normal_lidar.normalized()) < 0.5)
                            continue;
                        const gtsam::Vector3 err = pred_curr.errorVector(gtsam::OrientedPlane3(obs.abcd()));
                        const bool use_dcs = std::isfinite(config_.plane_dcs_c) && config_.plane_dcs_c > 0.0;
                        double obs_sn = sigma_n * grav_inv_scale * arb_scale;
                        double obs_sd = sigma_d;
                        if(!use_dcs)
                        {
                            const double irls_d = std::sqrt(1.0 + std::pow(err(2) / std::max(0.05, sigma_d), 2.0));
                            obs_sn *= irls_d;
                            obs_sd *= irls_d;
                        }
                        if(kf_id == tr.anchor_kf_id)
                        {
                            const auto noise = gtsam::noiseModel::Diagonal::Sigmas(
                                gtsam::Vector3(sigma_n, sigma_n, obs_sd));
                            graph.add(LocalPlaneAnchorFactor(obs.abcd(), noise, p_sym));
                        }
                        else
                        {
                            // Uninflated residual against base (sigma_n, sigma_d) avoids Δθ_g / arb_scale circularity
                            const double norm_res = std::sqrt(
                                std::pow(err(0) / std::max(1e-4, sigma_n), 2.0) +
                                std::pow(err(1) / std::max(1e-4, sigma_n), 2.0) +
                                std::pow(err(2) / std::max(1e-4, sigma_d), 2.0));
                            step_norm_residuals.push_back(norm_res);
                            tr.norm_res_sum += norm_res;
                            ++tr.norm_res_count;
                            const auto noise = makePlaneObsNoise(obs_sn, obs_sd, config_.plane_dcs_c);
                            graph.add(LocalPlane3Factor(obs.abcd(), noise, curr_sym, anchor_sym, p_sym));
                        }
                        ++report.plane_factors_added;
                        ++total_plane_factors_;
                    }
                }
                else
                {
                    PlaneLandmarkTrack tr;
                    tr.plane_id = next_plane_id_++;
                    tr.anchor_kf_id = kf_id;
                    tr.initialized_in_graph = false;
                    tr.normal_map = n_w;
                    tr.d_map = d_w;
                    tr.start_arc_len_m = arc_len_m;
                    tr.last_arc_len_m = arc_len_m;
                    tr.last_kf_id = kf_id;
                    tr.is_floor_candidate = obs.is_floor_candidate;
                    tr.bridge_mu_scale = mu_scale;
                    tr.anchor_centroid_lidar = obs.centroid_lidar;
                    tr.has_chain_root = true;
                    tr.chain_root_plane_id = tr.plane_id;
                    tr.chain_root_anchor_kf_id = tr.anchor_kf_id;
                    if(have_meas_grav)
                    {
                        tr.has_anchor_grav_angle = true;
                        tr.anchor_grav_angle_rad = std::acos(std::clamp(n_obs_dir.dot(g_meas_dir), -1.0, 1.0));
                        tr.anchor_grav_sigma_rad = g_meas_sigma;
                    }
                    if(config_.enable_inter_segment_plane_bridge)
                    {
                        const double bridge_ang_cos = std::cos(config_.plane_bridge_max_angle_deg * kDeg2Rad);
                        const double max_bridge_gap_arc = std::max(2.0, 0.35 * config_.plane_max_segment_arc_m);
                        int best_parent_idx = -1;
                        double best_parent_d_err = config_.plane_bridge_max_dist_m;
                        for(std::size_t ti = 0; ti < existing_tracks; ++ti)
                        {
                            const PlaneLandmarkTrack& tr_prev = active_planes_[ti];
                            if(!tr_prev.initialized_in_graph || tr_prev.has_bridged_successor)
                                continue;
                            if((arc_len_m - tr_prev.start_arc_len_m) <= config_.plane_max_segment_arc_m)
                                continue;
                            if(kf_id <= tr_prev.last_kf_id ||
                               static_cast<int>(kf_id - tr_prev.last_kf_id) > config_.plane_max_gap_keyframes)
                                continue;
                            if((arc_len_m - tr_prev.last_arc_len_m) > max_bridge_gap_arc)
                                continue;
                            if(tr_prev.anchor_kf_id == kf_id || tr_prev.is_floor_candidate != obs.is_floor_candidate)
                                continue;

                            Eigen::Vector3d ref_n = tr_prev.normal_map;
                            double ref_d = tr_prev.d_map;
                            const gtsam::Symbol prev_p_sym('p', tr_prev.plane_id);
                            const gtsam::Symbol prev_anchor_sym('x', tr_prev.anchor_kf_id);
                            Eigen::Isometry3d prev_w_T_anchor = Eigen::Isometry3d::Identity();
                            if(optimized_estimates.exists(prev_p_sym) &&
                               getCurrentPose(prev_anchor_sym, initial_estimates, optimized_estimates, prev_w_T_anchor))
                            {
                                const auto opt_p = optimized_estimates.at<gtsam::OrientedPlane3>(prev_p_sym);
                                const gtsam::OrientedPlane3 wp = localPlaneToWorld(
                                    prev_w_T_anchor, opt_p.normal().unitVector(), opt_p.distance());
                                ref_n = wp.normal().unitVector();
                                ref_d = wp.distance();
                            }

                            const double dot = std::clamp(n_w.dot(ref_n), -1.0, 1.0);
                            const double d_err = config_.plane_use_centroid_dist_matching
                                ? std::abs(ref_n.dot(c_w) + ref_d)
                                : std::abs(d_w - ref_d);
                            if(dot >= bridge_ang_cos && d_err < best_parent_d_err)
                            {
                                best_parent_d_err = d_err;
                                best_parent_idx = static_cast<int>(ti);
                            }
                        }
                        if(best_parent_idx >= 0)
                        {
                            const PlaneLandmarkTrack& tr_prev = active_planes_[static_cast<std::size_t>(best_parent_idx)];
                            tr.has_parent_bridge = true;
                            tr.parent_plane_id = tr_prev.plane_id;
                            tr.parent_anchor_kf_id = tr_prev.anchor_kf_id;
                            tr.has_chain_root = true;
                            tr.chain_root_plane_id = tr_prev.has_chain_root ? tr_prev.chain_root_plane_id : tr_prev.plane_id;
                            tr.chain_root_anchor_kf_id = tr_prev.has_chain_root ? tr_prev.chain_root_anchor_kf_id : tr_prev.anchor_kf_id;
                            tr.parent_norm_res_count = tr_prev.norm_res_count;
                            tr.parent_mean_norm_res = (tr_prev.norm_res_count > 0)
                                ? (tr_prev.norm_res_sum / static_cast<double>(tr_prev.norm_res_count))
                                : 0.0;
                            tr.parent_has_grav_angle = tr_prev.has_anchor_grav_angle;
                            tr.parent_grav_angle_rad = tr_prev.anchor_grav_angle_rad;
                            tr.parent_grav_sigma_rad = tr_prev.anchor_grav_sigma_rad;
                            tr.parent_start_arc_len_m = tr_prev.start_arc_len_m;
                            tr.inherited_chain_span_m =
                                tr_prev.inherited_chain_span_m +
                                std::max(0.0, tr_prev.last_arc_len_m - tr_prev.start_arc_len_m);
                        }
                    }
                    tr.buffered_obs.push_back(bobs);
                    if(static_cast<int>(tr.buffered_obs.size()) >= std::max(1, config_.plane_min_track_obs))
                    {
                        const gtsam::Symbol p_sym('p', tr.plane_id);
                        const gtsam::OrientedPlane3 init_a_p(obs.abcd());
                        if(!initial_estimates.exists(p_sym) && !optimized_estimates.exists(p_sym))
                        {
                            initial_estimates.insert(p_sym, init_a_p);
                            gtsam::Vector3 sigmas(sigma_n, sigma_n, sigma_d);
                            const auto noise = gtsam::noiseModel::Diagonal::Sigmas(sigmas);
                            graph.add(LocalPlaneAnchorFactor(obs.abcd(), noise, p_sym));
                            tr.initialized_in_graph = true;
                            ++report.plane_factors_added;
                            ++total_plane_factors_;
                            ++report.plane_landmarks_created;
                            const bool bridged = tryAddInterSegmentBridge(
                                kf_id, tr, init_a_p, arb_scale,
                                isam, graph, initial_estimates, optimized_estimates, report);
                            if(bridged)
                            {
                                for(auto& p : active_planes_)
                                {
                                    if(p.plane_id == tr.parent_plane_id)
                                        p.has_bridged_successor = true;
                                }
                            }
                            else if(tr.has_parent_bridge)
                            {
                                tr.has_parent_bridge = false;
                                tr.inherited_chain_span_m = 0.0;
                                tr.chain_root_plane_id = tr.plane_id;
                                tr.chain_root_anchor_kf_id = tr.anchor_kf_id;
                            }
                            tr.buffered_obs.clear();
                        }
                    }
                    active_planes_.push_back(std::move(tr));
                }
            }
            const double step_grav_inc_ratio = (report.plane_grav_inv_checks > 0)
                ? (static_cast<double>(report.plane_grav_inv_inflated) /
                   static_cast<double>(report.plane_grav_inv_checks))
                : 0.0;
            const std::size_t plane_win =
                static_cast<std::size_t>(std::max(1, config_.plane_residual_window_frames));
            if(!step_norm_residuals.empty())
            {
                const double med = computeMedian(std::move(step_norm_residuals));
                last_median_plane_norm_res_ = med;
                report.median_plane_norm_res = med;
                plane_res_window_.push_back(FrameResidualEntry{kf_id, med, step_grav_inc_ratio});
            }
        }
        const std::size_t plane_win =
            static_cast<std::size_t>(std::max(1, config_.plane_residual_window_frames));
        while(!plane_res_window_.empty() && kf_id >= plane_res_window_.front().kf_id &&
              (kf_id - plane_res_window_.front().kf_id) > plane_win)
        {
            plane_res_window_.pop_front();
        }

        // Re-evaluate post-optimization residuals of recent inter-segment bridges
        if(!recent_bridges_.empty())
        {
            std::vector<double> step_bridge_res;
            for(auto& br : recent_bridges_)
            {
                if(!optimized_estimates.exists(br.a1_sym) || !optimized_estimates.exists(br.p1_sym) ||
                   !optimized_estimates.exists(br.a2_sym) || !optimized_estimates.exists(br.p2_sym))
                {
                    continue;
                }
                const gtsam::Pose3 pose_a1 = optimized_estimates.at<gtsam::Pose3>(br.a1_sym);
                const gtsam::Pose3 pose_a2 = optimized_estimates.at<gtsam::Pose3>(br.a2_sym);
                const gtsam::OrientedPlane3 p1 = optimized_estimates.at<gtsam::OrientedPlane3>(br.p1_sym);
                const gtsam::OrientedPlane3 p2 = optimized_estimates.at<gtsam::OrientedPlane3>(br.p2_sym);
                const gtsam::Vector3 err = p1.transform(pose_a1.between(pose_a2)).errorVector(p2);
                const double n0 = err(0) / std::max(1e-4, br.base_sn_rad);
                const double n1 = err(1) / std::max(1e-4, br.base_sn_rad);
                const double n2 = err(2) / std::max(1e-4, br.base_sd_m);
                const double r2 = n0 * n0 + n1 * n1 + n2 * n2;
                const double nr = std::sqrt(r2);
                step_bridge_res.push_back(nr);
                bridge_res_window_.push_back(BridgeResidualEntry{kf_id, nr});
                if(!br.post_opt_counted)
                {
                    br.post_opt_counted = true;
                    ++total_plane_bridges_evaluated_;
                    const double c = br.dcs_c;
                    const double w_dcs = (std::isfinite(c) && c > 0.0 && r2 > c)
                        ? (2.0 * c / (c + r2))
                        : 1.0;
                    if(w_dcs < 0.8)
                    {
                        ++total_plane_bridges_dcs_downweighted_;
                    }
                }
            }
            const std::size_t bridge_win =
                static_cast<std::size_t>(std::max(10, 2 * config_.plane_residual_window_frames));
            while(!bridge_res_window_.empty() && kf_id >= bridge_res_window_.front().kf_id &&
                  (kf_id - bridge_res_window_.front().kf_id) > bridge_win)
            {
                bridge_res_window_.pop_front();
            }
            if(!step_bridge_res.empty())
            {
                report.median_bridge_norm_res = computeMedian(std::move(step_bridge_res));
                last_median_bridge_norm_res_ = report.median_bridge_norm_res;
            }
        }
    }

    // 2. 4-DoF Circular Pipe / Shield Tunnel Section Factor (CylinderSectionFactor)
    if(config_.enable_cylinder_priors && geometry.valid)
    {
        const bool cyl_mu_within_cutoff =
            !geometry.mu_valid || config_.cylinder_mu_hard_cutoff <= 0.0 ||
            min_mu <= config_.cylinder_mu_hard_cutoff;
        const bool mu_admits_cyl = config_.supervision.enable_three_quantity_gate
            ? (cyl_mu_within_cutoff &&
               classifySupervisionRegime(geometry, config_.supervision) ==
                   SupervisionRegime::DegradedHighTrust)
            : cyl_mu_within_cutoff;
        Eigen::Vector3d axis_hint = (geometry.imu_T_lidar.linear().transpose() * geometry.V_t_imu.col(0));
        if(axis_hint.norm() < 0.5)
            axis_hint = Eigen::Vector3d::UnitX();
        else
            axis_hint.normalize();

        CylinderSectionObservation cyl_obs;
        if(mu_admits_cyl && detectCylinderSection(*cloud_lidar, axis_hint, config_, cyl_obs))
        {
            report.cylinder_detected = true;
            if(cylinder_track_.active)
            {
                const gtsam::Symbol root_sym('x', cylinder_track_.root_kf_id);
                const bool gap_ok = (kf_id > cylinder_track_.last_kf_id) &&
                    (static_cast<int>(kf_id - cylinder_track_.last_kf_id) <= config_.cylinder_max_gap_keyframes);
                const bool arc_ok = (arc_len_m - cylinder_track_.start_arc_len_m) <= config_.cylinder_max_segment_arc_m;
                const bool rad_ok = std::abs(cyl_obs.radius_m - cylinder_track_.radius_m) <= config_.cylinder_radius_tol_m;
                const bool root_ok = isPoseAvailable(root_sym, isam, initial_estimates, optimized_estimates);

                Eigen::Vector3d u_curr_map = (world_T_lidar.linear() * cyl_obs.axis_lidar).normalized();
                if(u_curr_map.dot(cylinder_track_.root_axis_map) < 0.0)
                {
                    cyl_obs.axis_lidar = -cyl_obs.axis_lidar;
                    u_curr_map = -u_curr_map;
                }
                const double bend_sin = u_curr_map.cross(cylinder_track_.root_axis_map).norm();
                const bool bend_ok = bend_sin <= std::sin(config_.cylinder_max_bend_deg * kDeg2Rad);

                Eigen::Isometry3d root_pose_iso = Eigen::Isometry3d::Identity();
                const bool have_poses = root_ok &&
                    getCurrentPose(root_sym, initial_estimates, optimized_estimates, root_pose_iso);

                if(gap_ok && arc_ok && rad_ok && bend_ok && have_poses)
                {
                    const gtsam::Pose3 p0(
                        gtsam::Rot3(root_pose_iso.linear()), gtsam::Point3(root_pose_iso.translation()));
                    const gtsam::Pose3 pk(
                        gtsam::Rot3(world_T_lidar.linear()), gtsam::Point3(world_T_lidar.translation()));
                    const double mu_scale = geometry.mu_valid
                        ? std::min(4.0, std::sqrt(1.0 + min_mu / std::max(1e-6, config_.cylinder_mu_thresh)))
                        : 1.0;
                    const double s_pos = config_.cylinder_pos_sigma_m * mu_scale;
                    const double s_dir = (config_.cylinder_dir_sigma_deg * kDeg2Rad) * mu_scale;
                    gtsam::Vector4 sigmas(s_pos, s_pos, s_dir, s_dir);
                    const gtsam::SharedNoiseModel gauss = gtsam::noiseModel::Diagonal::Sigmas(sigmas);
                    const gtsam::SharedNoiseModel robust = gtsam::noiseModel::Robust::Create(
                        gtsam::noiseModel::mEstimator::Cauchy::Create(1.5), gauss);

                    CylinderSectionFactor factor(
                        root_sym, curr_sym,
                        cylinder_track_.root_c_lidar,
                        cyl_obs.center_perp_lidar,
                        cyl_obs.axis_lidar,
                        cylinder_track_.B_perp_root,
                        robust);
                    const gtsam::Vector err = factor.evaluateError(p0, pk);
                    if(err.head<2>().norm() < 0.75 && err.tail<2>().norm() < std::sin(12.0 * kDeg2Rad))
                    {
                        graph.add(factor);
                        cylinder_track_.last_kf_id = kf_id;
                        ++report.cylinder_factors_added;
                        ++total_cylinder_factors_;
                        return report;
                    }
                }
                cylinder_track_.active = false;
            }

            // Start new cylinder segment anchored at curr_kf
            cylinder_track_.active = true;
            cylinder_track_.segment_id = next_cylinder_seg_id_++;
            cylinder_track_.root_kf_id = kf_id;
            cylinder_track_.last_kf_id = kf_id;
            cylinder_track_.start_arc_len_m = arc_len_m;
            cylinder_track_.radius_m = cyl_obs.radius_m;
            cylinder_track_.root_c_lidar = cyl_obs.center_perp_lidar;
            cylinder_track_.root_axis_lidar = cyl_obs.axis_lidar;
            cylinder_track_.root_axis_map = (world_T_lidar.linear() * cyl_obs.axis_lidar).normalized();
            cylinder_track_.B_perp_root = buildPerpBasis(cyl_obs.axis_lidar);
            ++report.cylinder_segments_created;
        }
        else
        {
            cylinder_track_.active = false;
        }
    }

    return report;
}

void StructuralPriorManager::sealOrTrimTrack(
    PlaneLandmarkTrack& tr,
    gtsam::NonlinearFactorGraph& graph,
    const gtsam::Values& initial_estimates,
    const gtsam::Values& optimized_estimates,
    StructuralStepReport& report)
{
    if(!tr.in_isam || tr.smart_obs.size() < 2u || tr.pose_kf_ids.size() != tr.smart_obs.size())
        return;

    const std::size_t n = tr.smart_obs.size();
    const std::size_t cap = static_cast<std::size_t>(std::max(3, config_.max_sealed_track_poses));
    double info_loss = 0.0;

    if(n > cap)
    {
        gtsam::KeyVector full_keys;
        full_keys.reserve(n);
        gtsam::Values track_vals;
        bool vals_ok = true;
        for(std::size_t j = 0; j < n; ++j)
        {
            const gtsam::Symbol xj('x', tr.pose_kf_ids[j]);
            full_keys.push_back(xj);
            Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
            if(getCurrentPose(xj, initial_estimates, optimized_estimates, iso))
            {
                track_vals.insert(xj, gtsam::Pose3(gtsam::Rot3(iso.linear()), gtsam::Point3(iso.translation())));
            }
            else
            {
                vals_ok = false;
            }
        }

        // Uniformly subsample indices including endpoints [0, ..., n-1]
        std::vector<std::size_t> keep_idx;
        keep_idx.reserve(cap);
        for(std::size_t i = 0; i < cap; ++i)
        {
            const std::size_t idx = (i * (n - 1u)) / (cap - 1u);
            if(keep_idx.empty() || keep_idx.back() != idx)
                keep_idx.push_back(idx);
        }

        gtsam::KeyVector kept_keys;
        std::vector<SmartPlaneObs> kept_obs;
        kept_keys.reserve(keep_idx.size());
        kept_obs.reserve(keep_idx.size());
        for(const std::size_t idx : keep_idx)
        {
            kept_keys.push_back(full_keys[idx]);
            kept_obs.push_back(tr.smart_obs[idx]);
        }

        SmartPlaneTrackFactor full_fac(full_keys, tr.smart_obs);
        SmartPlaneTrackFactor kept_fac(kept_keys, kept_obs);
        if(vals_ok)
        {
            const double tr_full = full_fac.schurInformationTrace(track_vals);
            const double tr_kept = kept_fac.schurInformationTrace(track_vals);
            if(tr_full > 1e-9)
                info_loss = std::clamp(1.0 - tr_kept / tr_full, 0.0, 1.0);
        }

        report.remove_factor_indices.push_back(tr.isam_factor_idx);
        graph.add(kept_fac);
    }

    report.last_marg_info_loss = info_loss;
    marg_info_loss_sum_ += info_loss;
    ++marg_info_loss_cnt_;
    ++report.plane_tracks_sealed;
}

SegmentConstellation StructuralPriorManager::finalizeSegmentConstellation(const ActiveSegmentBuffer& buf)
{
    SegmentConstellation out;
    if(buf.frames.size() < 3u)
        return out;

    const std::size_t mid = buf.frames.size() / 2u;
    const SegmentFrameObs& anchor = buf.frames[mid];
    out.segment_id = next_segment_id_++;
    out.anchor_kf_id = anchor.kf_id;
    out.last_kf_id = buf.frames.back().kf_id;
    out.start_arc_len_m = buf.start_arc_len_m;
    out.end_arc_len_m = buf.end_arc_len_m;
    out.anchor_odom_pose = anchor.odom_pose;

    struct SegCluster
    {
        bool is_floor = false;
        Eigen::Vector3d normal_sum = Eigen::Vector3d::Zero();
        Eigen::Vector3d centroid_sum = Eigen::Vector3d::Zero();
        std::vector<gtsam::OrientedPlane3> planes_A;
        std::vector<Eigen::Matrix3d> covs_A;
    };

    std::vector<SegCluster> clusters;
    const double cluster_ang_deg = (config_.plane_max_obs_norm_res > 0.0)
        ? std::min(10.0, std::max(2.0, config_.plane_max_angle_deg))
        : 10.0;
    const double min_dot = std::cos(cluster_ang_deg * kDeg2Rad);
    const gtsam::Pose3 pose_A(gtsam::Rot3(anchor.odom_pose.linear()), gtsam::Point3(anchor.odom_pose.translation()));

    for(const auto& f : buf.frames)
    {
        const Eigen::Isometry3d A_T_k_iso = anchor.odom_pose.inverse() * f.odom_pose;
        const gtsam::Pose3 pose_k(gtsam::Rot3(f.odom_pose.linear()), gtsam::Point3(f.odom_pose.translation()));
        const gtsam::Pose3 k_T_A = pose_k.between(pose_A);
        const double baseline = A_T_k_iso.translation().norm();

        // Short-baseline odometry uncertainty (rad^2, m^2)
        Matrix6 odom_cov_kA = Matrix6::Zero();
        const double rot_var = std::pow(0.005 * baseline + 0.002, 2.0);
        const double trn_var = std::pow(0.015 * baseline + 0.005, 2.0);
        odom_cov_kA.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * rot_var;
        odom_cov_kA.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity() * trn_var;

        for(const auto& obs : f.planes)
        {
            const gtsam::OrientedPlane3 p_k(obs.abcd());
            gtsam::Matrix33 H_pk = gtsam::Matrix33::Identity();
            gtsam::Matrix36 H_T = gtsam::Matrix36::Zero();
            const gtsam::OrientedPlane3 p_A = p_k.transform(k_T_A, &H_pk, &H_T);
            const Eigen::Vector3d n_A = p_A.normal().unitVector();
            const Eigen::Vector3d c_A = A_T_k_iso * obs.centroid_lidar;

            gtsam::Matrix33 err_H_meas_k = gtsam::Matrix33::Identity();
            gtsam::Matrix33 err_H_meas_A = gtsam::Matrix33::Identity();
            (void)p_k.errorVector(p_k, boost::none, err_H_meas_k);
            (void)p_A.errorVector(p_A, boost::none, err_H_meas_A);
            const Eigen::Matrix3d k_err_to_ret = (std::abs(err_H_meas_k.determinant()) > 1e-12)
                ? Eigen::Matrix3d(err_H_meas_k.inverse())
                : Eigen::Matrix3d::Identity();
            const Eigen::Matrix3d J_pk = err_H_meas_A * H_pk * k_err_to_ret;
            const Eigen::Matrix<double, 3, 6> J_T = err_H_meas_A * H_T;

            const double floor_scale = obs.is_floor_candidate ? config_.plane_floor_sigma_scale : 1.0;
            const Eigen::Matrix3d cov_k = scalePlaneTangentCovariance(
                obs.cov_tangent_lidar, obs.normal_lidar, obs.centroid_lidar,
                f.mu_scale * floor_scale, f.mu_scale * floor_scale);
            Eigen::Matrix3d cov_A = J_pk * cov_k * J_pk.transpose() + J_T * odom_cov_kA * J_T.transpose();
            cov_A = 0.5 * (cov_A + cov_A.transpose());

            int matched_idx = -1;
            double best_err = (config_.plane_max_obs_norm_res > 0.0)
                ? std::min(0.25, std::max(0.05, config_.plane_max_dist_m))
                : 0.25;
            for(std::size_t ci = 0; ci < clusters.size(); ++ci)
            {
                auto& cl = clusters[ci];
                if(cl.is_floor != obs.is_floor_candidate)
                    continue;
                const Eigen::Vector3d avg_n = cl.normal_sum.normalized();
                const Eigen::Vector3d avg_c = cl.centroid_sum / static_cast<double>(cl.planes_A.size());
                if(n_A.dot(avg_n) < min_dot)
                    continue;
                const double dist = std::abs(avg_n.dot(c_A - avg_c));
                if(dist < best_err)
                {
                    best_err = dist;
                    matched_idx = static_cast<int>(ci);
                }
            }

            if(matched_idx >= 0)
            {
                auto& cl = clusters[static_cast<std::size_t>(matched_idx)];
                cl.normal_sum += n_A;
                cl.centroid_sum += c_A;
                cl.planes_A.push_back(p_A);
                cl.covs_A.push_back(cov_A);
            }
            else
            {
                SegCluster cl;
                cl.is_floor = obs.is_floor_candidate;
                cl.normal_sum = n_A;
                cl.centroid_sum = c_A;
                cl.planes_A.push_back(p_A);
                cl.covs_A.push_back(cov_A);
                clusters.push_back(std::move(cl));
            }
        }
    }

    for(const auto& cl : clusters)
    {
        if(cl.planes_A.size() < 2u || out.planes.size() >= 8u)
            continue;

        // Tangent-space Gauss-Newton precision fusion inside segment frame A
        gtsam::OrientedPlane3 p_fused = cl.planes_A.front();
        Eigen::Matrix3d info_sum = Eigen::Matrix3d::Zero();
        std::vector<Eigen::Matrix3d> infos(cl.planes_A.size());
        for(std::size_t i = 0; i < cl.planes_A.size(); ++i)
        {
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(0.5 * (cl.covs_A[i] + cl.covs_A[i].transpose()));
            Eigen::Matrix3d inf = Eigen::Matrix3d::Identity() * 100.0;
            if(eig.info() == Eigen::Success)
            {
                Eigen::Vector3d inv_v;
                for(int k = 0; k < 3; ++k)
                    inv_v(k) = 1.0 / std::max(1e-8, eig.eigenvalues()(k));
                inf = eig.eigenvectors() * inv_v.asDiagonal() * eig.eigenvectors().transpose();
            }
            infos[i] = 0.5 * (inf + inf.transpose());
        }

        for(int it = 0; it < 3; ++it)
        {
            Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
            Eigen::Vector3d g = Eigen::Vector3d::Zero();
            info_sum.setZero();
            for(std::size_t i = 0; i < cl.planes_A.size(); ++i)
            {
                gtsam::Matrix33 H_err = gtsam::Matrix33::Identity();
                const gtsam::Vector3 e = p_fused.errorVector(cl.planes_A[i], H_err);
                const Eigen::Matrix3d om = infos[i];
                H.noalias() += H_err.transpose() * om * H_err;
                g.noalias() += H_err.transpose() * om * e;
                info_sum.noalias() += H_err.transpose() * om * H_err;
            }
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eh(0.5 * (H + H.transpose()));
            if(eh.info() != Eigen::Success || eh.eigenvalues().minCoeff() <= 1e-8)
                break;
            const Eigen::Vector3d dp = -(eh.eigenvectors() * eh.eigenvalues().cwiseInverse().asDiagonal() *
                                         eh.eigenvectors().transpose()) * g;
            if(!dp.allFinite() || dp.norm() < 1e-8)
                break;
            p_fused = p_fused.retract(dp);
        }

        if(config_.plane_max_obs_norm_res > 0.0)
        {
            double chi2_sum = 0.0;
            for(std::size_t i = 0; i < cl.planes_A.size(); ++i)
            {
                const gtsam::Vector3 e = p_fused.errorVector(cl.planes_A[i]);
                chi2_sum += e.dot(infos[i] * e);
            }
            const double rms_norm_res = std::sqrt(
                chi2_sum / std::max(1.0, 3.0 * static_cast<double>(cl.planes_A.size())));
            if(!std::isfinite(rms_norm_res) || rms_norm_res > config_.plane_max_obs_norm_res)
                continue;
        }

        // Adjacent lidar frames overlap spatially -> temper naive info summation by sqrt(K) factor
        // (matching SmartPlaneTrackFactor floor scaling without over-softening corridor bridges).
        const double overlap_factor = std::sqrt(static_cast<double>(cl.planes_A.size()));
        Eigen::Matrix3d fused_cov = cl.covs_A.front();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> einf(0.5 * (info_sum + info_sum.transpose()));
        if(einf.info() == Eigen::Success && einf.eigenvalues().minCoeff() > 1e-8)
        {
            const Eigen::Matrix3d cov_retract = overlap_factor *
                (einf.eigenvectors() * einf.eigenvalues().cwiseInverse().asDiagonal() *
                 einf.eigenvectors().transpose());
            gtsam::Matrix33 err_H_meas_f = gtsam::Matrix33::Identity();
            (void)p_fused.errorVector(p_fused, boost::none, err_H_meas_f);
            fused_cov = err_H_meas_f * cov_retract * err_H_meas_f.transpose();
        }
        fused_cov = 0.5 * (fused_cov + fused_cov.transpose());

        SegmentPlaneFeature feat;
        feat.plane_seg = p_fused;
        feat.centroid_seg = cl.centroid_sum / static_cast<double>(cl.planes_A.size());
        feat.cov_tangent = fused_cov;
        feat.obs_count = static_cast<int>(cl.planes_A.size());
        feat.is_floor_candidate = cl.is_floor;
        out.planes.push_back(feat);
    }

    return out;
}

PlaneThinningPolicy parsePlaneThinningPolicy(const std::string& name)
{
    if(name == "recent_only" || name == "A" || name == "a")
        return PlaneThinningPolicy::RecentOnly_A;
    if(name == "uniform_time" || name == "B" || name == "b")
        return PlaneThinningPolicy::UniformTime_B;
    if(name == "arc_length" || name == "C" || name == "c")
        return PlaneThinningPolicy::ArcLength_C;
    if(name == "full_info" || name == "D" || name == "d")
        return PlaneThinningPolicy::FullInfoGain_D;
    return PlaneThinningPolicy::WeakSubspaceInfo_E;
}

const char* planeThinningPolicyName(const PlaneThinningPolicy policy) noexcept
{
    switch(policy)
    {
        case PlaneThinningPolicy::RecentOnly_A: return "recent_only";
        case PlaneThinningPolicy::UniformTime_B: return "uniform_time";
        case PlaneThinningPolicy::ArcLength_C: return "arc_length";
        case PlaneThinningPolicy::FullInfoGain_D: return "full_info";
        case PlaneThinningPolicy::WeakSubspaceInfo_E: return "weak_subspace_info";
    }
    return "weak_subspace_info";
}

void stridePlaneTrackObservations(
    std::vector<std::size_t>& pose_kf_ids,
    std::vector<SmartPlaneObs>& smart_obs,
    std::vector<double>& pose_arc_lens_m,
    const std::size_t max_keep,
    const std::size_t tail_keep)
{
    thinPlaneTrackObservations(
        pose_kf_ids, smart_obs, pose_arc_lens_m, max_keep, tail_keep,
        PlaneThinningPolicy::ArcLength_C, nullptr, nullptr, nullptr);
}

void thinPlaneTrackObservations(
    std::vector<std::size_t>& pose_kf_ids,
    std::vector<SmartPlaneObs>& smart_obs,
    std::vector<double>& pose_arc_lens_m,
    const std::size_t max_keep,
    const std::size_t tail_keep,
    const PlaneThinningPolicy policy,
    const gtsam::Values* values,
    const Eigen::Vector3d* weak_dir_world,
    double* retained_weak_ratio_out)
{
    if(retained_weak_ratio_out)
        *retained_weak_ratio_out = 1.0;
    if(pose_kf_ids.size() != smart_obs.size() || pose_kf_ids.size() != pose_arc_lens_m.size())
        return;
    if(max_keep < 2u || pose_kf_ids.size() <= max_keep)
        return;
    const std::size_t safe_tail = std::min(tail_keep, max_keep - 1u);
    while(pose_kf_ids.size() > max_keep)
    {
        const std::size_t n = pose_kf_ids.size();
        if(n <= safe_tail + 2u)
            break;
        const std::size_t last_interior = n - safe_tail - 1u;
        std::size_t best_idx = 1u;

        if(policy == PlaneThinningPolicy::RecentOnly_A)
        {
            best_idx = 1u;
        }
        else if(policy == PlaneThinningPolicy::UniformTime_B)
        {
            std::size_t best_gap = pose_kf_ids[2u] - pose_kf_ids[0u];
            for(std::size_t i = 2u; i <= last_interior; ++i)
            {
                const std::size_t gap = pose_kf_ids[i + 1u] - pose_kf_ids[i - 1u];
                if(gap < best_gap)
                {
                    best_gap = gap;
                    best_idx = i;
                }
            }
        }
        else if(policy == PlaneThinningPolicy::ArcLength_C || !values)
        {
            double best_span = pose_arc_lens_m[2u] - pose_arc_lens_m[0u];
            for(std::size_t i = 2u; i <= last_interior; ++i)
            {
                const double span = pose_arc_lens_m[i + 1u] - pose_arc_lens_m[i - 1u];
                if(span < best_span)
                {
                    best_span = span;
                    best_idx = i;
                }
            }
        }
        else
        {
            // Policies D (FullInfoGain_D) and E (WeakSubspaceInfo_E)
            gtsam::KeyVector keys;
            keys.reserve(n);
            bool all_exist = true;
            for(std::size_t i = 0; i < n; ++i)
            {
                const gtsam::Key k = gtsam::Symbol('x', pose_kf_ids[i]);
                if(!values->exists(k))
                {
                    all_exist = false;
                    break;
                }
                keys.push_back(k);
            }
            if(!all_exist)
            {
                double best_span = pose_arc_lens_m[2u] - pose_arc_lens_m[0u];
                for(std::size_t i = 2u; i <= last_interior; ++i)
                {
                    const double span = pose_arc_lens_m[i + 1u] - pose_arc_lens_m[i - 1u];
                    if(span < best_span)
                    {
                        best_span = span;
                        best_idx = i;
                    }
                }
            }
            else
            {
                std::vector<bool> protected_mask(n, false);
                protected_mask[0] = true;
                for(std::size_t i = n - safe_tail; i < n; ++i)
                    protected_mask[i] = true;
                const bool use_weak = (policy == PlaneThinningPolicy::WeakSubspaceInfo_E);
                const Eigen::Vector3d wdir = (weak_dir_world && weak_dir_world->allFinite() &&
                                              weak_dir_world->norm() > 1e-6)
                    ? weak_dir_world->normalized()
                    : Eigen::Vector3d::UnitX();
                SmartPlaneTrackFactor factor(keys, smart_obs);
                const std::vector<double> losses = factor.evaluateWeakSubspaceDropLosses(
                    *values, wdir, protected_mask, use_weak, retained_weak_ratio_out);
                double best_loss = std::numeric_limits<double>::infinity();
                bool found = false;
                for(std::size_t i = 1u; i <= last_interior; ++i)
                {
                    if(std::isfinite(losses[i]) && losses[i] < best_loss)
                    {
                        best_loss = losses[i];
                        best_idx = i;
                        found = true;
                    }
                }
                if(!found)
                {
                    // Graceful arc-length fallback if every interior drop would make C singular.
                    double best_span = pose_arc_lens_m[2u] - pose_arc_lens_m[0u];
                    for(std::size_t i = 2u; i <= last_interior; ++i)
                    {
                        const double span = pose_arc_lens_m[i + 1u] - pose_arc_lens_m[i - 1u];
                        if(span < best_span)
                        {
                            best_span = span;
                            best_idx = i;
                        }
                    }
                }
            }
        }
        pose_kf_ids.erase(pose_kf_ids.begin() + static_cast<std::ptrdiff_t>(best_idx));
        smart_obs.erase(smart_obs.begin() + static_cast<std::ptrdiff_t>(best_idx));
        pose_arc_lens_m.erase(pose_arc_lens_m.begin() + static_cast<std::ptrdiff_t>(best_idx));
    }
}

StructuralStepReport StructuralPriorManager::processKeyframeGaugeFree(
    const std::size_t kf_id,
    const double arc_len_m,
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
    const double plane_arb_sigma_scale,
    const Matrix6* prior_pose_cov_lidar)
{
    StructuralStepReport report;
    const double arb_scale = std::clamp(plane_arb_sigma_scale, 1.0, 10.0);
    const gtsam::Symbol curr_sym('x', kf_id);
    const double min_mu = (geometry.mu_valid && geometry.mu.allFinite())
        ? std::max(0.0, geometry.mu(0))
        : 0.0;

    const double effective_max_arc = config_.plane_long_horizon_striding_en
        ? std::max(config_.plane_max_segment_arc_m, config_.plane_long_horizon_max_arc_m)
        : config_.plane_max_segment_arc_m;

    // 1. Bounded active track expiry & Module F sealing (or M3 long-horizon anchor striding)
    const std::size_t max_obs = static_cast<std::size_t>(std::max(3, config_.max_obs_per_track));
    for(auto it = active_planes_.begin(); it != active_planes_.end();)
    {
        const bool gap_expired = (kf_id > it->last_kf_id) &&
            (static_cast<int>(kf_id - it->last_kf_id) > config_.plane_max_gap_keyframes);
        const bool obs_capped = (it->smart_obs.size() >= max_obs);
        if(gap_expired)
        {
            sealOrTrimTrack(*it, graph, initial_estimates, optimized_estimates, report);
            it = active_planes_.erase(it);
        }
        else if(obs_capped)
        {
            const bool within_long_horizon =
                config_.plane_long_horizon_striding_en &&
                (arc_len_m - it->start_arc_len_m) <= effective_max_arc &&
                it->pose_arc_lens_m.size() == it->smart_obs.size();
            const bool within_seg = (arc_len_m - it->start_arc_len_m) <= config_.plane_max_segment_arc_m;
            if(within_long_horizon)
            {
                const std::size_t tail_keep =
                    static_cast<std::size_t>(std::max(1, config_.plane_strided_tail_size));
                gtsam::Values track_vals;
                if(config_.plane_thinning_policy == PlaneThinningPolicy::FullInfoGain_D ||
                   config_.plane_thinning_policy == PlaneThinningPolicy::WeakSubspaceInfo_E)
                {
                    for(std::size_t id : it->pose_kf_ids)
                    {
                        const gtsam::Key k = gtsam::Symbol('x', id);
                        if(optimized_estimates.exists(k))
                            track_vals.insert(k, optimized_estimates.at<gtsam::Pose3>(k));
                        else if(initial_estimates.exists(k))
                            track_vals.insert(k, initial_estimates.at<gtsam::Pose3>(k));
                    }
                }
                const Eigen::Vector3d weak_dir_world =
                    (geometry.valid && geometry.V_t_imu.allFinite())
                        ? (geometry.world_T_imu.linear() * geometry.V_t_imu.col(0)).normalized()
                        : Eigen::Vector3d::UnitX();
                double retained_weak_ratio = 1.0;
                thinPlaneTrackObservations(
                    it->pose_kf_ids, it->smart_obs, it->pose_arc_lens_m,
                    max_obs - 1u, tail_keep, config_.plane_thinning_policy,
                    &track_vals, &weak_dir_world, &retained_weak_ratio);
                if(config_.plane_thinning_policy == PlaneThinningPolicy::WeakSubspaceInfo_E ||
                   config_.plane_thinning_policy == PlaneThinningPolicy::FullInfoGain_D)
                {
                    FL_DETAIL("STRUCT", "plane_thinning",
                              "policy=" << planeThinningPolicyName(config_.plane_thinning_policy)
                                        << " retained_weak_info_ratio=" << retained_weak_ratio);
                }
                ++it;
            }
            else if(within_seg && !it->pose_kf_ids.empty() && !it->smart_obs.empty())
            {
                it->smart_obs.back().cov_tangent *= 2.0;
                const std::size_t carry_kf = it->pose_kf_ids.back();
                const SmartPlaneObs carry_obs = it->smart_obs.back();
                const double carry_arc = it->pose_arc_lens_m.empty()
                    ? it->last_arc_len_m
                    : it->pose_arc_lens_m.back();
                sealOrTrimTrack(*it, graph, initial_estimates, optimized_estimates, report);
                it->plane_id = next_plane_id_++;
                it->anchor_kf_id = carry_kf;
                it->in_isam = false;
                it->isam_factor_idx = 0;
                it->initialized_in_graph = false;
                it->pose_kf_ids.assign(1u, carry_kf);
                it->smart_obs.assign(1u, carry_obs);
                it->pose_arc_lens_m.assign(1u, carry_arc);
                ++it;
            }
            else
            {
                sealOrTrimTrack(*it, graph, initial_estimates, optimized_estimates, report);
                it = active_planes_.erase(it);
            }
        }
        else
        {
            ++it;
        }
    }

    const bool plane_mu_within_cutoff =
        !geometry.mu_valid || config_.plane_mu_hard_cutoff <= 0.0 ||
        min_mu <= config_.plane_mu_hard_cutoff;
    const bool admits_plane = config_.supervision.enable_three_quantity_gate
        ? (plane_mu_within_cutoff &&
           classifySupervisionRegime(geometry, config_.supervision) ==
               SupervisionRegime::DegradedHighTrust)
        : plane_mu_within_cutoff;
    if(admits_plane)
    {
        const auto extracted_planes = extractLocalPlanes(*cloud_lidar, config_, gravity_down_lidar);
        report.planes_extracted = static_cast<int>(extracted_planes.size());
        std::vector<LocalPlaneObservation> admitted_planes;
        admitted_planes.reserve(extracted_planes.size());
        const bool use_subspace_mu =
            config_.enable_plane_subspace_mu_gate &&
            geometry.mu_valid &&
            config_.plane_mu_hard_cutoff > 0.0;
        for(const auto& obs : extracted_planes)
        {
            if(use_subspace_mu)
            {
                const Eigen::Vector3d n_obs_dir = obs.normal_lidar.normalized();
                const Eigen::Vector3d n_imu =
                    (geometry.imu_T_lidar.linear() * n_obs_dir).normalized();
                Eigen::Matrix<double, 6, 1> d_t = Eigen::Matrix<double, 6, 1>::Zero();
                d_t.head<3>() = n_imu;
                const double mu_n_trans = computeDirectionalMu(geometry, d_t);
                const double mu_n_rot = computeAttitudeSubspaceMinMu(geometry, n_imu);
                double mu_plane = -1.0;
                if(mu_n_trans >= 0.0 && mu_n_rot >= 0.0)
                    mu_plane = std::min(mu_n_trans, mu_n_rot);
                else
                    mu_plane = std::max(mu_n_trans, mu_n_rot);
                if(mu_plane >= 0.0 && mu_plane > config_.plane_mu_hard_cutoff)
                    continue;
            }
            admitted_planes.push_back(obs);
        }
        const auto& planes = admitted_planes;
        const double cosource_scale = std::max(1.0, config_.plane_cosource_sigma_scale);

        const double mu_scale = geometry.mu_valid
            ? std::min(4.0, std::sqrt(1.0 + min_mu / std::max(1e-6, config_.plane_mu_thresh)))
            : 1.0;

        // Buffer observations for M3 multi-plane segment registration (resetting cleanly across gaps)
        if(config_.enable_inter_segment_plane_bridge && !planes.empty())
        {
            if(active_seg_.active)
            {
                const bool seg_kf_gap = (kf_id > active_seg_.last_kf_id) &&
                    (static_cast<int>(kf_id - active_seg_.last_kf_id) > config_.plane_max_gap_keyframes);
                const bool seg_arc_gap =
                    (arc_len_m - active_seg_.end_arc_len_m) > 0.5 * std::max(2.0, config_.plane_max_segment_arc_m);
                if(seg_kf_gap || seg_arc_gap)
                {
                    active_seg_ = ActiveSegmentBuffer{};
                }
            }
            if(!active_seg_.active)
            {
                active_seg_.active = true;
                active_seg_.start_arc_len_m = arc_len_m;
            }
            active_seg_.end_arc_len_m = arc_len_m;
            active_seg_.last_kf_id = kf_id;
            constexpr std::size_t kMaxSegmentFrames = 64u;
            if(active_seg_.frames.size() >= kMaxSegmentFrames)
            {
                active_seg_.frames.erase(active_seg_.frames.begin());
            }
            active_seg_.frames.push_back(SegmentFrameObs{kf_id, arc_len_m, odom_T_lidar, planes, mu_scale});
        }

        const double max_ang_cos = std::cos(config_.plane_max_angle_deg * kDeg2Rad);
        std::size_t existing_tracks = active_planes_.size();
        std::vector<std::uint8_t> track_used(existing_tracks, 0u);
        std::vector<double> step_norm_residuals;

        const bool have_meas_grav = config_.enable_plane_gravity_invariance &&
            measured_gravity != nullptr && measured_gravity->valid &&
            measured_gravity->down_lidar.allFinite() &&
            measured_gravity->down_lidar.norm() > 1e-6;
        const Eigen::Vector3d g_meas_dir = have_meas_grav
            ? measured_gravity->down_lidar.normalized()
            : Eigen::Vector3d::UnitZ();
        const double g_meas_sigma = have_meas_grav
            ? std::max(0.0, measured_gravity->sigma_rad)
            : 0.0;

        for(const auto& obs : planes)
        {
            const gtsam::OrientedPlane3 pred_world =
                localPlaneToWorld(world_T_lidar, obs.normal_lidar, obs.d_lidar);
            const Eigen::Vector3d n_w = pred_world.normal().unitVector();
            const double d_w = pred_world.distance();
            const Eigen::Vector3d c_w = world_T_lidar * obs.centroid_lidar;
            const double floor_scale = obs.is_floor_candidate ? config_.plane_floor_sigma_scale : 1.0;
            const Eigen::Vector3d n_obs_dir = obs.normal_lidar.normalized();

            int best_idx = -1;
            double best_d_err = config_.plane_max_dist_m;
            for(std::size_t ti = 0; ti < existing_tracks; ++ti)
            {
                if(track_used[ti] != 0u)
                    continue;
                const PlaneLandmarkTrack& tr = active_planes_[ti];
                if((arc_len_m - tr.start_arc_len_m) > effective_max_arc)
                    continue;
                if(tr.is_floor_candidate != obs.is_floor_candidate)
                    continue;

                Eigen::Vector3d ref_n = tr.normal_map;
                double ref_d = tr.d_map;
                if(!tr.pose_kf_ids.empty() && !tr.smart_obs.empty())
                {
                    const gtsam::Symbol a_sym('x', tr.pose_kf_ids.front());
                    Eigen::Isometry3d w_T_a = Eigen::Isometry3d::Identity();
                    if(getCurrentPose(a_sym, initial_estimates, optimized_estimates, w_T_a))
                    {
                        const gtsam::OrientedPlane3 wp = localPlaneToWorld(
                            w_T_a,
                            tr.smart_obs.front().measured_plane.normal().unitVector(),
                            tr.smart_obs.front().measured_plane.distance());
                        ref_n = wp.normal().unitVector();
                        ref_d = wp.distance();
                    }
                }

                // Split tracks smoothly when tunnel wall curves past max angle relative to track start
                const double dot_init = std::clamp(n_w.dot(tr.init_normal_map), -1.0, 1.0);
                const double dot = std::clamp(n_w.dot(ref_n), -1.0, 1.0);
                const double d_err = config_.plane_use_centroid_dist_matching
                    ? std::abs(ref_n.dot(c_w) + ref_d)
                    : std::abs(d_w - ref_d);
                if(dot_init >= max_ang_cos && dot >= max_ang_cos && d_err < best_d_err)
                {
                    best_d_err = d_err;
                    best_idx = static_cast<int>(ti);
                }
            }

            if(best_idx >= 0)
            {
                PlaneLandmarkTrack& tr = active_planes_[static_cast<std::size_t>(best_idx)];

                // Evaluate pre-factor residual against anchor plane BEFORE mutating track state
                const double base_sn = (config_.plane_normal_sigma_deg * kDeg2Rad) * mu_scale * floor_scale;
                const double base_sd = config_.plane_dist_sigma_m * mu_scale * floor_scale;
                bool have_norm_res = false;
                double norm_res_val = 0.0;
                if(!tr.pose_kf_ids.empty() && !tr.smart_obs.empty())
                {
                    const gtsam::Symbol a_sym('x', tr.pose_kf_ids.front());
                    Eigen::Isometry3d w_T_a = Eigen::Isometry3d::Identity();
                    if(getCurrentPose(a_sym, initial_estimates, optimized_estimates, w_T_a))
                    {
                        const Eigen::Isometry3d a_T_k = w_T_a.inverse() * world_T_lidar;
                        const gtsam::Pose3 pose_a_k(gtsam::Rot3(a_T_k.linear()), gtsam::Point3(a_T_k.translation()));
                        const gtsam::OrientedPlane3 pred_curr = tr.smart_obs.front().measured_plane.transform(pose_a_k);
                        if(pred_curr.normal().unitVector().dot(n_obs_dir) < 0.5)
                            continue;
                        const gtsam::Vector3 err = pred_curr.errorVector(gtsam::OrientedPlane3(obs.abcd()));
                        norm_res_val = std::sqrt(
                            std::pow(err(0) / std::max(1e-4, base_sn), 2.0) +
                            std::pow(err(1) / std::max(1e-4, base_sn), 2.0) +
                            std::pow(err(2) / std::max(1e-4, base_sd), 2.0));
                        if(config_.plane_max_obs_norm_res > 0.0)
                        {
                            const double raw_sn = std::max(1e-4, config_.plane_normal_sigma_deg * kDeg2Rad);
                            const double raw_sd = std::max(1e-4, config_.plane_dist_sigma_m);
                            const double raw_norm_res = std::sqrt(
                                std::pow(err(0) / raw_sn, 2.0) +
                                std::pow(err(1) / raw_sn, 2.0) +
                                std::pow(err(2) / raw_sd, 2.0));
                            if(!std::isfinite(raw_norm_res) || raw_norm_res > config_.plane_max_obs_norm_res)
                            {
                                continue;
                            }
                        }
                        have_norm_res = true;
                    }
                }

                track_used[static_cast<std::size_t>(best_idx)] = 1u;
                tr.last_kf_id = kf_id;
                tr.last_arc_len_m = arc_len_m;
                if(have_norm_res)
                {
                    step_norm_residuals.push_back(norm_res_val);
                    tr.norm_res_sum += norm_res_val;
                    ++tr.norm_res_count;
                }

                double grav_inv_scale = 1.0;
                if(have_meas_grav)
                {
                    const double theta_k = std::acos(std::clamp(n_obs_dir.dot(g_meas_dir), -1.0, 1.0));
                    if(!tr.has_anchor_grav_angle)
                    {
                        tr.has_anchor_grav_angle = true;
                        tr.anchor_grav_angle_rad = theta_k;
                        tr.anchor_grav_sigma_rad = g_meas_sigma;
                    }
                    else
                    {
                        const double delta_theta = std::abs(theta_k - tr.anchor_grav_angle_rad);
                        const double base_sigma_rad =
                            std::max(0.0, config_.plane_gravity_base_sigma_deg) * kDeg2Rad;
                        const double envelope = std::sqrt(
                            tr.anchor_grav_sigma_rad * tr.anchor_grav_sigma_rad +
                            g_meas_sigma * g_meas_sigma +
                            base_sigma_rad * base_sigma_rad);
                        const double scale_rad =
                            std::max(1e-3, config_.plane_gravity_scale_deg * kDeg2Rad);
                        const double excess = std::max(0.0, delta_theta - envelope) / scale_rad;
                        const double max_inf = std::max(1.0, config_.plane_gravity_max_inflate);
                        grav_inv_scale = std::min(max_inf, std::sqrt(1.0 + excess * excess));
                        ++report.plane_grav_inv_checks;
                        ++total_plane_grav_inv_checks_;
                        report.plane_max_delta_theta_g_deg =
                            std::max(report.plane_max_delta_theta_g_deg, delta_theta / kDeg2Rad);
                        if(grav_inv_scale > 1.001)
                        {
                            ++report.plane_grav_inv_inflated;
                            ++total_plane_grav_inv_inflated_;
                        }
                    }
                }

                const Eigen::Matrix3d scaled_cov = scalePlaneTangentCovariance(
                    obs.cov_tangent_lidar,
                    obs.normal_lidar,
                    obs.centroid_lidar,
                    mu_scale * floor_scale * grav_inv_scale * arb_scale * cosource_scale,
                    mu_scale * floor_scale * cosource_scale);
                tr.smart_obs.push_back(SmartPlaneObs{
                    gtsam::OrientedPlane3(obs.abcd()), scaled_cov, config_.plane_dcs_c});
                tr.pose_kf_ids.push_back(kf_id);
                tr.pose_arc_lens_m.push_back(arc_len_m);

                const std::size_t min_obs = static_cast<std::size_t>(std::max(2, config_.plane_min_track_obs));
                if(tr.smart_obs.size() >= min_obs)
                {
                    gtsam::KeyVector pose_keys;
                    pose_keys.reserve(tr.pose_kf_ids.size());
                    bool all_poses_ok = true;
                    for(const std::size_t pkf : tr.pose_kf_ids)
                    {
                        const gtsam::Symbol psym('x', pkf);
                        if(!isPoseAvailable(psym, isam, initial_estimates, optimized_estimates))
                        {
                            all_poses_ok = false;
                            break;
                        }
                        pose_keys.push_back(psym);
                    }
                    if(all_poses_ok && pose_keys.size() >= 2u)
                    {
                        // v0.7.3 (N17): directional MSE risk gate for structural plane updates.
                        bool plane_risk_ok = true;
                        if(config_.risk_limited.enabled && config_.risk_limited.enable_plane_risk_gate &&
                           prior_pose_cov_lidar != nullptr && prior_pose_cov_lidar->allFinite())
                        {
                            const gtsam::Symbol a_sym('x', tr.pose_kf_ids.front());
                            Eigen::Isometry3d w_T_a = Eigen::Isometry3d::Identity();
                            if(getCurrentPose(a_sym, initial_estimates, optimized_estimates, w_T_a))
                            {
                                const Eigen::Isometry3d w_T_k = world_T_lidar;
                                const Eigen::Isometry3d a_T_k = w_T_a.inverse() * w_T_k;
                                const gtsam::Pose3 pose_a_k(
                                    gtsam::Rot3(a_T_k.linear()), gtsam::Point3(a_T_k.translation()));
                                gtsam::Matrix36 H_pose_3x6 = gtsam::Matrix36::Zero();
                                (void)tr.smart_obs.front().measured_plane.transform(
                                    pose_a_k, boost::none, H_pose_3x6);
                                const Eigen::Matrix3d B_plane = buildPlaneBiasEllipsoid(
                                    obs.rmse_m, obs.span_m, obs.is_floor_candidate,
                                    config_.plane_floor_sigma_scale, config_.risk_limited);
                                const RiskEvaluationResult risk_res = evaluatePlaneRiskLimited(
                                    *prior_pose_cov_lidar, H_pose_3x6, scaled_cov, B_plane,
                                    std::max(1.0, obs.span_m), config_.risk_limited);
                                if(risk_res.valid && !risk_res.admitted)
                                {
                                    plane_risk_ok = false;
                                    ++total_plane_rejected_risk_;
                                    FL_DETAIL("STRUCT", "plane_rejected_risk",
                                              "kf=" << kf_id << " plane=" << tr.plane_id
                                                    << " margin=" << risk_res.min_active_mse_margin
                                                    << " reason=" << risk_res.rejection_reason);
                                }
                            }
                        }
                        if(plane_risk_ok)
                        {
                            if(tr.in_isam)
                            {
                                report.remove_factor_indices.push_back(tr.isam_factor_idx);
                            }
                            else
                            {
                                tr.initialized_in_graph = true;
                                ++report.plane_landmarks_created;
                            }
                            graph.add(SmartPlaneTrackFactor(pose_keys, tr.smart_obs));
                            report.pending_smart_factor_slots.push_back(
                                StructuralStepReport::PendingSmartFactorSlot{tr.plane_id, graph.size() - 1u});
                            ++report.plane_factors_added;
                            ++total_plane_factors_;
                        }
                    }
                }
            }
            else
            {
                // Enforce active track cap before inserting a new track, evicting only an unmodified track
                const std::size_t max_active = static_cast<std::size_t>(std::max(4, config_.max_active_plane_tracks));
                if(active_planes_.size() >= max_active)
                {
                    for(std::size_t ei = 0; ei < active_planes_.size(); ++ei)
                    {
                        const bool modified_this_step = (ei < track_used.size() && track_used[ei] != 0u);
                        const bool created_this_step = (active_planes_[ei].anchor_kf_id == kf_id);
                        if(!modified_this_step && !created_this_step)
                        {
                            sealOrTrimTrack(active_planes_[ei], graph, initial_estimates, optimized_estimates, report);
                            active_planes_.erase(active_planes_.begin() + static_cast<std::ptrdiff_t>(ei));
                            if(ei < track_used.size())
                            {
                                track_used.erase(track_used.begin() + static_cast<std::ptrdiff_t>(ei));
                                existing_tracks = track_used.size();
                            }
                            break;
                        }
                    }
                }

                PlaneLandmarkTrack tr;
                tr.plane_id = next_plane_id_++;
                tr.anchor_kf_id = kf_id;
                tr.initialized_in_graph = false;
                tr.init_normal_map = n_w;
                tr.normal_map = n_w;
                tr.d_map = d_w;
                tr.start_arc_len_m = arc_len_m;
                tr.last_arc_len_m = arc_len_m;
                tr.last_kf_id = kf_id;
                tr.is_floor_candidate = obs.is_floor_candidate;
                tr.anchor_centroid_lidar = obs.centroid_lidar;
                if(have_meas_grav)
                {
                    tr.has_anchor_grav_angle = true;
                    tr.anchor_grav_angle_rad = std::acos(std::clamp(n_obs_dir.dot(g_meas_dir), -1.0, 1.0));
                    tr.anchor_grav_sigma_rad = g_meas_sigma;
                }
                if(!matured_segments_.empty() && matured_segments_.back().inherited_chain_span_m > 0.0 &&
                   (arc_len_m - matured_segments_.back().end_arc_len_m) <= config_.plane_max_segment_arc_m)
                {
                    tr.has_parent_bridge = true;
                    tr.inherited_chain_span_m = matured_segments_.back().inherited_chain_span_m;
                }
                const Eigen::Matrix3d scaled_cov = scalePlaneTangentCovariance(
                    obs.cov_tangent_lidar,
                    obs.normal_lidar,
                    obs.centroid_lidar,
                    mu_scale * floor_scale * arb_scale * cosource_scale,
                    mu_scale * floor_scale * cosource_scale);
                tr.smart_obs.push_back(SmartPlaneObs{
                    gtsam::OrientedPlane3(obs.abcd()), scaled_cov, config_.plane_dcs_c});
                tr.pose_kf_ids.push_back(kf_id);
                tr.pose_arc_lens_m.push_back(arc_len_m);
                active_planes_.push_back(std::move(tr));
            }
        }

        max_active_tracks_observed_ = std::max(max_active_tracks_observed_, active_planes_.size());

        const double step_grav_inc_ratio = (report.plane_grav_inv_checks > 0)
            ? (static_cast<double>(report.plane_grav_inv_inflated) /
               static_cast<double>(report.plane_grav_inv_checks))
            : 0.0;
        if(!step_norm_residuals.empty())
        {
            const double med = computeMedian(std::move(step_norm_residuals));
            last_median_plane_norm_res_ = med;
            report.median_plane_norm_res = med;
            plane_res_window_.push_back(FrameResidualEntry{kf_id, med, step_grav_inc_ratio});
        }

        // 2. Module B / M3: Independent Multi-Plane Segment Registration + Partial-Rank Factor
        if(config_.enable_inter_segment_plane_bridge && active_seg_.active)
        {
            const bool arc_ready = (active_seg_.end_arc_len_m - active_seg_.start_arc_len_m) >=
                config_.plane_max_segment_arc_m;
            if(arc_ready && active_seg_.frames.size() >= 3u)
            {
                SegmentConstellation seg_b = finalizeSegmentConstellation(active_seg_);
                if(!seg_b.planes.empty())
                {
                    const gtsam::Symbol xb_sym('x', seg_b.anchor_kf_id);
                    const bool xb_ok = isPoseAvailable(xb_sym, isam, initial_estimates, optimized_estimates);
                    Eigen::Isometry3d w_T_b_est = Eigen::Isometry3d::Identity();
                    const bool have_xb_est = xb_ok &&
                        getCurrentPose(xb_sym, initial_estimates, optimized_estimates, w_T_b_est);

                    if(xb_ok && have_xb_est && !matured_segments_.empty())
                    {
                        PlaneRegistrationConfig reg_cfg;
                        reg_cfg.length_scale_m = config_.reg_length_scale_m;
                        reg_cfg.min_norm_eigenvalue = config_.reg_min_norm_eigenvalue;
                        reg_cfg.max_match_angle_deg = config_.reg_max_match_angle_deg;
                        reg_cfg.max_match_centroid_dist_m = config_.reg_max_match_dist_m;
                        reg_cfg.min_rank = config_.reg_min_rank;
                        reg_cfg.min_structural_gain = config_.reg_min_structural_gain;
                        reg_cfg.prune_redundant_gain_modes = config_.reg_prune_redundant_modes;
                        reg_cfg.enable_consistency_gate = config_.reg_enable_consistency_gate;
                        reg_cfg.consistency_chi2_scale = config_.reg_consistency_chi2_scale;
                        reg_cfg.max_prior_rot_diff_deg = config_.reg_max_prior_rot_diff_deg;
                        reg_cfg.max_prior_trans_diff_m = config_.reg_max_prior_trans_diff_m;
                        reg_cfg.safety_cauchy_c =
                            (std::isfinite(config_.plane_bridge_dcs_c) && config_.plane_bridge_dcs_c > 0.0)
                                ? config_.plane_bridge_dcs_c
                                : 0.0;

                        const double max_seg_gap = 1.5 * std::max(2.0, config_.plane_max_segment_arc_m);
                        for(auto seg_it = matured_segments_.rbegin(); seg_it != matured_segments_.rend(); ++seg_it)
                        {
                            const SegmentConstellation& seg_a = *seg_it;
                            if(seg_a.anchor_kf_id == seg_b.anchor_kf_id)
                                continue;
                            if((seg_b.start_arc_len_m - seg_a.end_arc_len_m) > max_seg_gap)
                                continue;
                            const gtsam::Symbol xa_sym('x', seg_a.anchor_kf_id);
                            Eigen::Isometry3d w_T_a_est = Eigen::Isometry3d::Identity();
                            if(!isPoseAvailable(xa_sym, isam, initial_estimates, optimized_estimates) ||
                               !getCurrentPose(xa_sym, initial_estimates, optimized_estimates, w_T_a_est))
                            {
                                continue;
                            }

                            const Eigen::Isometry3d odom_rel =
                                seg_a.anchor_odom_pose.inverse() * seg_b.anchor_odom_pose;
                            const Eigen::Isometry3d graph_rel = w_T_a_est.inverse() * w_T_b_est;
                            const gtsam::Pose3 seed_odom(
                                gtsam::Rot3(odom_rel.linear()), gtsam::Point3(odom_rel.translation()));
                            const gtsam::Pose3 seed_graph(
                                gtsam::Rot3(graph_rel.linear()), gtsam::Point3(graph_rel.translation()));

                            const double arc_span = std::max(1.0, seg_b.start_arc_len_m - seg_a.start_arc_len_m);
                            Matrix6 seed_cov = Matrix6::Zero();
                            const double seed_rot_sig = std::clamp(0.015 * std::sqrt(arc_span), 0.03, 0.20);
                            const double seed_trn_sig = std::clamp(0.08 * std::sqrt(arc_span), 0.15, 0.80);
                            seed_cov.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * (seed_rot_sig * seed_rot_sig);
                            seed_cov.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity() * (seed_trn_sig * seed_trn_sig);

                            ++report.reg_attempted;
                            ++total_reg_attempted_;
                            PlaneRegistrationResult best_reg = registerPlaneConstellations(
                                seg_a, seg_b, seed_odom, seed_cov, reg_cfg);

                            const gtsam::Pose3 seed_diff = seed_odom.between(seed_graph);
                            const double diff_ang_deg =
                                Eigen::AngleAxisd(seed_diff.rotation().matrix()).angle() / kDeg2Rad;
                            const double diff_trn_m = seed_diff.translation().norm();
                            if(diff_ang_deg > 1.5 || diff_trn_m > 0.20)
                            {
                                const PlaneRegistrationResult graph_reg = registerPlaneConstellations(
                                    seg_a, seg_b, seed_graph, seed_cov, reg_cfg);
                                if(graph_reg.success &&
                                   (!best_reg.success ||
                                    graph_reg.inlier_pairs > best_reg.inlier_pairs ||
                                    (graph_reg.inlier_pairs == best_reg.inlier_pairs &&
                                     graph_reg.post_fit_chi2 / std::max(1, graph_reg.dof) <
                                     best_reg.post_fit_chi2 / std::max(1, best_reg.dof))))
                                {
                                    best_reg = graph_reg;
                                }
                            }

                            if(best_reg.success && best_reg.rank > 0)
                            {
                                if(reg_cfg.min_structural_gain > 0.0 || reg_cfg.enable_consistency_gate)
                                {
                                    const Matrix6 prior_rel_cov = estimateLocalRelativePosePriorCov(
                                        isam, graph, report.remove_factor_indices,
                                        initial_estimates, optimized_estimates,
                                        seg_a.anchor_kf_id, seg_b.anchor_kf_id,
                                        seed_cov, config_.reg_gain_window_pad_kfs);
                                    if(!applyBridgeConsistencyGate(
                                           best_reg, seed_graph, prior_rel_cov, seed_odom, reg_cfg))
                                    {
                                        ++report.reg_rejected_consistency;
                                        ++total_reg_rejected_consistency_;
                                        continue;
                                    }
                                    if(reg_cfg.min_structural_gain > 0.0)
                                    {
                                        const auto t_gain0 = std::chrono::steady_clock::now();
                                        const bool gain_ok = applyStructuralGainGate(best_reg, prior_rel_cov, reg_cfg);
                                        const double gain_dt_ms = std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - t_gain0).count();

                                        if(best_reg.reject_reason != "gain_eval_failed")
                                        {
                                            reg_gain_min_sum_ += best_reg.gain_min;
                                            reg_gain_weak_sum_ += best_reg.gain_weak_prior;
                                            ++reg_gain_eval_cnt_;
                                            report.last_reg_gain_min = best_reg.gain_min;
                                            report.last_reg_gain_weak = best_reg.gain_weak_prior;
                                            report.last_reg_gain_max = best_reg.gain_max;
                                        }
                                        if(const char* log_env = std::getenv("FASTLIO_M35_GAIN_LOG"))
                                        {
                                            if(log_env[0] == '1')
                                            {
                                                std::cerr << "[M35_GAIN] kf_a=" << seg_a.anchor_kf_id
                                                          << " kf_b=" << seg_b.anchor_kf_id
                                                          << " rank=" << best_reg.rank
                                                          << " eff_rank=" << best_reg.effective_rank
                                                          << " inliers=" << best_reg.inlier_pairs
                                                          << " gain_min=" << best_reg.gain_min
                                                          << " gain_weak=" << best_reg.gain_weak_prior
                                                          << " gain_max=" << best_reg.gain_max
                                                          << " shannon=" << best_reg.shannon_gain
                                                          << " ok=" << (gain_ok ? 1 : 0)
                                                          << " reason=" << best_reg.reject_reason
                                                          << " dt_ms=" << gain_dt_ms << '\n';
                                            }
                                        }
                                        if(!gain_ok)
                                        {
                                            if(best_reg.reject_reason == "low_rank")
                                            {
                                                ++report.reg_rejected_low_rank;
                                                ++total_reg_rejected_low_rank_;
                                            }
                                            else
                                            {
                                                ++report.reg_rejected_low_gain;
                                                ++total_reg_rejected_low_gain_;
                                            }
                                            continue;
                                        }
                                    }
                                }

                                const double br_scale = std::max(1.0, config_.bridge_cosource_sigma_scale);
                                const Eigen::VectorXd scaled_precisions =
                                    best_reg.precisions_r / (br_scale * br_scale);
                                graph.add(PlaneRegistrationFactor(
                                    xa_sym, xb_sym,
                                    best_reg.T_AB, best_reg.W_r, scaled_precisions,
                                    reg_cfg.safety_cauchy_c));
                                ++report.reg_accepted;
                                ++report.plane_bridges_added;
                                report.last_reg_rank = best_reg.rank;
                                ++total_reg_accepted_;
                                ++total_plane_bridges_;
                                const std::size_t r_bin = static_cast<std::size_t>(std::clamp(best_reg.rank, 1, 6));
                                ++reg_rank_hist_[r_bin];

                                const double chi_dof = std::sqrt(
                                    best_reg.post_fit_chi2 / static_cast<double>(std::max(1, best_reg.dof)));
                                last_median_bridge_norm_res_ = chi_dof;
                                report.median_bridge_norm_res = chi_dof;
                                bridge_res_window_.push_back(BridgeResidualEntry{kf_id, chi_dof});
                                while(bridge_res_window_.size() > 64u)
                                    bridge_res_window_.pop_front();

                                // Propagate collinear multi-segment chain span for S8 roll/pitch arbitration
                                const Eigen::Matrix3d R_root_a = seg_a.has_chain_root
                                    ? seg_a.root_R_seg
                                    : Eigen::Matrix3d::Identity();
                                const Eigen::Matrix3d R_root_b = R_root_a * best_reg.T_AB.rotation().matrix();
                                const double chain_ang_deg = Eigen::AngleAxisd(R_root_b).angle() / kDeg2Rad;
                                const bool chain_ok = (best_reg.rank >= 3) && (chi_dof <= 0.75) &&
                                    (config_.plane_bridge_max_chain_angle_deg <= 0.0 ||
                                     chain_ang_deg <= config_.plane_bridge_max_chain_angle_deg);
                                seg_b.has_chain_root = true;
                                if(chain_ok)
                                {
                                    seg_b.root_R_seg = R_root_b;
                                    seg_b.inherited_chain_span_m =
                                        seg_a.inherited_chain_span_m +
                                        std::max(0.0, seg_a.end_arc_len_m - seg_a.start_arc_len_m);
                                    for(auto& tr : active_planes_)
                                    {
                                        tr.has_parent_bridge = true;
                                        tr.inherited_chain_span_m =
                                            std::max(tr.inherited_chain_span_m, seg_b.inherited_chain_span_m);
                                    }
                                }
                                else
                                {
                                    seg_b.root_R_seg = Eigen::Matrix3d::Identity();
                                    seg_b.inherited_chain_span_m = 0.0;
                                }
                                break;
                            }
                            else
                            {
                                if(best_reg.reject_reason == "post_fit_chi2_exceeded")
                                {
                                    ++report.reg_rejected_chi2;
                                    ++total_reg_rejected_chi2_;
                                }
                                else if(best_reg.reject_reason == "zero_rank" ||
                                        best_reg.reject_reason == "low_rank" ||
                                        best_reg.reject_reason == "insufficient_matches" ||
                                        best_reg.reject_reason == "insufficient_inliers" ||
                                        best_reg.reject_reason == "zero_redundancy")
                                {
                                    ++report.reg_rejected_low_rank;
                                    ++total_reg_rejected_low_rank_;
                                }
                            }
                        }
                    }
                    matured_segments_.push_back(std::move(seg_b));
                    while(matured_segments_.size() > 4u)
                        matured_segments_.erase(matured_segments_.begin());
                }

                // Roll active segment buffer cleanly using overlap seed on last frame
                SegmentFrameObs carry = active_seg_.frames.back();
                active_seg_ = ActiveSegmentBuffer{};
                active_seg_.active = true;
                active_seg_.start_arc_len_m = carry.arc_len_m;
                active_seg_.end_arc_len_m = carry.arc_len_m;
                active_seg_.last_kf_id = carry.kf_id;
                active_seg_.frames.push_back(std::move(carry));
            }
        }
    }

    const std::size_t plane_win =
        static_cast<std::size_t>(std::max(1, config_.plane_residual_window_frames));
    while(!plane_res_window_.empty() && kf_id >= plane_res_window_.front().kf_id &&
          (kf_id - plane_res_window_.front().kf_id) > plane_win)
    {
        plane_res_window_.pop_front();
    }

    return report;
}

Matrix6 estimateLocalRelativePosePriorCov(
    const gtsam::ISAM2& isam,
    const gtsam::NonlinearFactorGraph& pending_graph,
    const std::vector<gtsam::FactorIndex>& remove_factor_indices,
    const gtsam::Values& initial_estimates,
    const gtsam::Values& optimized_estimates,
    const std::size_t kf_a,
    const std::size_t kf_b,
    const Matrix6& fallback_cov,
    const int window_pad_kfs)
{
    const gtsam::Symbol xa_sym('x', kf_a);
    const gtsam::Symbol xb_sym('x', kf_b);
    if(kf_a == kf_b)
        return fallback_cov;

    const std::size_t min_kf = std::min(kf_a, kf_b);
    const std::size_t max_kf = std::max(kf_a, kf_b);
    const std::size_t pad = static_cast<std::size_t>(std::max(4, window_pad_kfs));
    const std::size_t kf_lo = (min_kf > pad) ? (min_kf - pad) : 0u;
    const std::size_t kf_hi = max_kf + pad;

    gtsam::Values cand_values;
    for(std::size_t k = kf_lo; k <= kf_hi; ++k)
    {
        const gtsam::Symbol sym('x', k);
        Eigen::Isometry3d iso = Eigen::Isometry3d::Identity();
        if(getCurrentPose(sym, initial_estimates, optimized_estimates, iso))
        {
            cand_values.insert(sym, gtsam::Pose3(gtsam::Rot3(iso.linear()), gtsam::Point3(iso.translation())));
        }
        else if(isam.valueExists(sym))
        {
            try
            {
                const gtsam::Pose3 p = isam.calculateEstimate<gtsam::Pose3>(sym);
                if(p.matrix().allFinite())
                    cand_values.insert(sym, p);
            }
            catch(const std::exception&)
            {
            }
        }
    }
    if(!cand_values.exists(xa_sym) || !cand_values.exists(xb_sym))
        return fallback_cov;

    std::unordered_set<gtsam::FactorIndex> remove_set(
        remove_factor_indices.begin(), remove_factor_indices.end());

    std::vector<gtsam::NonlinearFactor::shared_ptr> cand_factors;
    std::unordered_map<gtsam::Key, std::vector<gtsam::Key>> adj;
    auto consider_factor = [&](const gtsam::NonlinearFactor::shared_ptr& fac) {
        if(!fac || fac->keys().empty())
            return;
        for(const gtsam::Key k : fac->keys())
        {
            if(!cand_values.exists(k))
                return;
        }
        cand_factors.push_back(fac);
        const auto& keys = fac->keys();
        for(std::size_t i = 0; i + 1u < keys.size(); ++i)
        {
            const gtsam::Key k0 = keys[0];
            const gtsam::Key ki = keys[i + 1u];
            adj[k0].push_back(ki);
            adj[ki].push_back(k0);
        }
    };

    const gtsam::NonlinearFactorGraph& isam_factors = isam.getFactorsUnsafe();
    for(std::size_t idx = 0; idx < isam_factors.size(); ++idx)
    {
        if(remove_set.count(idx) != 0u)
            continue;
        consider_factor(isam_factors[idx]);
    }
    for(const auto& fac : pending_graph)
        consider_factor(fac);

    std::unordered_set<gtsam::Key> comp_keys;
    std::queue<gtsam::Key> bfs;
    comp_keys.insert(xa_sym);
    bfs.push(xa_sym);
    while(!bfs.empty())
    {
        const gtsam::Key u = bfs.front();
        bfs.pop();
        auto it = adj.find(u);
        if(it == adj.end())
            continue;
        for(const gtsam::Key v : it->second)
        {
            if(comp_keys.insert(v).second)
                bfs.push(v);
        }
    }
    if(comp_keys.count(xb_sym) == 0u)
        return fallback_cov;

    gtsam::NonlinearFactorGraph local_graph;
    bool has_pose3_prior = false;
    for(const auto& fac : cand_factors)
    {
        bool all_in_comp = true;
        for(const gtsam::Key k : fac->keys())
        {
            if(comp_keys.count(k) == 0u)
            {
                all_in_comp = false;
                break;
            }
        }
        if(!all_in_comp)
            continue;
        local_graph.add(fac);
        if(fac->keys().size() == 1u &&
           boost::dynamic_pointer_cast<const gtsam::PriorFactor<gtsam::Pose3>>(fac) != nullptr)
        {
            has_pose3_prior = true;
        }
    }

    gtsam::Values comp_values;
    gtsam::Key min_comp_key = xa_sym;
    std::size_t min_comp_idx = std::numeric_limits<std::size_t>::max();
    for(const gtsam::Key k : comp_keys)
    {
        comp_values.insert(k, cand_values.at(k));
        const std::size_t idx = gtsam::Symbol(k).index();
        if(idx < min_comp_idx)
        {
            min_comp_idx = idx;
            min_comp_key = k;
        }
    }
    if(!has_pose3_prior)
    {
        local_graph.addPrior<gtsam::Pose3>(
            min_comp_key,
            comp_values.at<gtsam::Pose3>(min_comp_key),
            gtsam::noiseModel::Isotropic::Sigma(6, 1e-8));
    }

    try
    {
        gtsam::Marginals marginals;
        try
        {
            marginals = gtsam::Marginals(local_graph, comp_values, gtsam::Marginals::CHOLESKY);
        }
        catch(const std::exception&)
        {
            marginals = gtsam::Marginals(local_graph, comp_values, gtsam::Marginals::QR);
        }
        const gtsam::JointMarginal jm =
            marginals.jointMarginalCovariance(gtsam::KeyVector{xa_sym, xb_sym});
        Eigen::Matrix<double, 12, 12> Sigma_AB = Eigen::Matrix<double, 12, 12>::Zero();
        Sigma_AB.topLeftCorner<6, 6>() = jm(xa_sym, xa_sym);
        Sigma_AB.topRightCorner<6, 6>() = jm(xa_sym, xb_sym);
        Sigma_AB.bottomLeftCorner<6, 6>() = jm(xb_sym, xa_sym);
        Sigma_AB.bottomRightCorner<6, 6>() = jm(xb_sym, xb_sym);
        if(!Sigma_AB.allFinite())
            return fallback_cov;

        const gtsam::Pose3 pose_a = comp_values.at<gtsam::Pose3>(xa_sym);
        const gtsam::Pose3 pose_b = comp_values.at<gtsam::Pose3>(xb_sym);
        gtsam::Matrix66 J_A = gtsam::Matrix66::Zero();
        gtsam::Matrix66 J_B = gtsam::Matrix66::Zero();
        (void)pose_a.between(pose_b, &J_A, &J_B);
        Eigen::Matrix<double, 6, 12> J_rel;
        J_rel.leftCols<6>() = J_A;
        J_rel.rightCols<6>() = J_B;
        Matrix6 prior_rel_cov = J_rel * Sigma_AB * J_rel.transpose();
        prior_rel_cov = 0.5 * (prior_rel_cov + prior_rel_cov.transpose());
        if(prior_rel_cov.allFinite() && prior_rel_cov.diagonal().minCoeff() > 0.0)
            return prior_rel_cov;
    }
    catch(const std::exception&)
    {
    }
    return fallback_cov;
}

} // namespace pgo
