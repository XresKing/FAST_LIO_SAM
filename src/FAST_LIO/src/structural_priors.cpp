#include "structural_priors.hpp"

#include <gtsam/linear/LossFunctions.h>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <unordered_map>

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

void StructuralPriorManager::resetSession()
{
    active_planes_.clear();
    cylinder_track_ = CylinderSegmentTrack{};
    last_median_plane_norm_res_ = 0.0;
    last_median_bridge_norm_res_ = 0.0;
    last_grav_inconsistent_ratio_ = 0.0;
    last_has_residual_stats_ = false;
    plane_res_window_.clear();
    bridge_res_window_.clear();
    recent_bridges_.clear();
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
    const double plane_arb_sigma_scale)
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

    // 1. Piecewise Local Plane Landmarks (OrientedPlane3Factor)
    if(config_.enable_plane_priors)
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
                last_grav_inconsistent_ratio_ = step_grav_inc_ratio;
                last_has_residual_stats_ = true;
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
        const bool mu_admits_cyl = !geometry.mu_valid || config_.cylinder_mu_hard_cutoff <= 0.0 ||
            min_mu <= config_.cylinder_mu_hard_cutoff;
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

} // namespace pgo
