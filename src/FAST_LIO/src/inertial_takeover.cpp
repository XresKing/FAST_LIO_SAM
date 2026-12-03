#include "inertial_takeover.hpp"
#include <so3_math.h>
#include <small_gicp/ann/kdtree.hpp>
#include <small_gicp/points/point_cloud.hpp>
#include <small_gicp/util/normal_estimation.hpp>
#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>

namespace pgo
{

void RawSensorWindow::clear()
{
    std::lock_guard<std::mutex> lock(mutex_);
    imu_buf_.clear();
    scan_buf_.clear();
}

void RawSensorWindow::pushImu(const RawImuSample& sample)
{
    if(!std::isfinite(sample.stamp) || !sample.acc.allFinite() || !sample.gyr.allFinite())
        return;
    std::lock_guard<std::mutex> lock(mutex_);
    if(!imu_buf_.empty() && sample.stamp <= imu_buf_.back().stamp)
        return;
    imu_buf_.push_back(sample);
    const double cutoff = sample.stamp - max_imu_window_sec_;
    while(!imu_buf_.empty() && imu_buf_.front().stamp < cutoff)
    {
        imu_buf_.pop_front();
    }
}

void RawSensorWindow::pushScan(const RawScanEntry& scan)
{
    if(!scan.raw_cloud || !std::isfinite(scan.beg_stamp) || !std::isfinite(scan.end_stamp))
        return;
    std::lock_guard<std::mutex> lock(mutex_);
    scan_buf_.push_back(scan);
    const double cutoff = scan.end_stamp - max_scan_window_sec_;
    while(!scan_buf_.empty() && scan_buf_.front().end_stamp < cutoff)
    {
        scan_buf_.pop_front();
    }
}

std::vector<RawImuSample> RawSensorWindow::extractImu(double t_start, double t_end) const
{
    std::vector<RawImuSample> out;
    if(!(t_end >= t_start))
        return out;
    std::lock_guard<std::mutex> lock(mutex_);
    for(std::size_t i = 0; i < imu_buf_.size(); ++i)
    {
        const double ts = imu_buf_[i].stamp;
        const bool before_bracket =
            (ts < t_start) && (i + 1 < imu_buf_.size()) && (imu_buf_[i + 1].stamp >= t_start);
        const bool inside = (ts >= t_start) && (ts <= t_end);
        const bool after_bracket =
            (ts > t_end) && (i > 0) && (imu_buf_[i - 1].stamp <= t_end);
        if(before_bracket || inside || after_bracket)
        {
            out.push_back(imu_buf_[i]);
        }
    }
    if(out.empty() && !imu_buf_.empty())
    {
        out.push_back(imu_buf_.back());
    }
    return out;
}

bool RawSensorWindow::findScan(std::uint64_t frame_id, RawScanEntry& out) const
{
    std::lock_guard<std::mutex> lock(mutex_);
    for(auto it = scan_buf_.rbegin(); it != scan_buf_.rend(); ++it)
    {
        if(it->frame_id == frame_id)
        {
            out = *it;
            return true;
        }
    }
    return false;
}

std::size_t RawSensorWindow::imuSize() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return imu_buf_.size();
}

std::size_t RawSensorWindow::scanSize() const
{
    std::lock_guard<std::mutex> lock(mutex_);
    return scan_buf_.size();
}

double chiSquare99Threshold(int dof)
{
    static constexpr double kTable[7] = {
        0.0, 6.6349, 9.2103, 11.3449, 13.2767, 15.0863, 16.8119
    };
    const int clamped = std::clamp(dof, 1, 6);
    return kTable[clamped];
}

boost::shared_ptr<gtsam::PreintegrationCombinedParams> makeLidarPreintegrationParams(
    const Eigen::Vector3d& gravity_world,
    const Eigen::Isometry3d& imu_T_lidar,
    const TakeoverConfig& config)
{
    auto params = boost::make_shared<gtsam::PreintegrationCombinedParams>(gravity_world);
    params->accelerometerCovariance = Eigen::Matrix3d::Identity() * std::max(1e-8, config.acc_cov);
    params->gyroscopeCovariance = Eigen::Matrix3d::Identity() * std::max(1e-8, config.gyr_cov);
    params->integrationCovariance =
        Eigen::Matrix3d::Identity() * std::max(1e-8, config.integration_cov);
    params->biasAccCovariance = Eigen::Matrix3d::Identity() * std::max(1e-10, config.b_acc_cov);
    params->biasOmegaCovariance = Eigen::Matrix3d::Identity() * std::max(1e-10, config.b_gyr_cov);
    params->biasAccOmegaInt = gtsam::Matrix6::Identity() * 1e-5;

    const Eigen::Isometry3d lidar_T_imu = imu_T_lidar.inverse();
    params->setBodyPSensor(
        gtsam::Pose3(gtsam::Rot3(lidar_T_imu.linear()), lidar_T_imu.translation()));
    return params;
}

gtsam::PreintegratedCombinedMeasurements integrateImuInterval(
    const std::vector<RawImuSample>& samples,
    double t0,
    double t1,
    const boost::shared_ptr<gtsam::PreintegrationCombinedParams>& params,
    const gtsam::imuBias::ConstantBias& safe_bias)
{
    gtsam::PreintegratedCombinedMeasurements pim(params, safe_bias);
    if(!(t1 > t0) || samples.empty())
        return pim;

    if(samples.size() == 1)
    {
        pim.integrateMeasurement(samples[0].acc, samples[0].gyr, t1 - t0);
        return pim;
    }

    double cursor = t0;
    for(std::size_t i = 0; i + 1 < samples.size() && cursor < t1; ++i)
    {
        const double seg_start = std::max(cursor, samples[i].stamp);
        const double seg_end = std::min(t1, samples[i + 1].stamp);
        if(seg_end > seg_start + 1e-7)
        {
            const Eigen::Vector3d acc_mid = 0.5 * (samples[i].acc + samples[i + 1].acc);
            const Eigen::Vector3d gyr_mid = 0.5 * (samples[i].gyr + samples[i + 1].gyr);
            pim.integrateMeasurement(acc_mid, gyr_mid, seg_end - seg_start);
            cursor = seg_end;
        }
    }
    if(cursor < t1 - 1e-7)
    {
        pim.integrateMeasurement(samples.back().acc, samples.back().gyr, t1 - cursor);
    }
    return pim;
}

bool hasCompleteImuInterval(const std::vector<RawImuSample>& samples,
                            double t0,
                            double t1)
{
    if(!std::isfinite(t0) || !std::isfinite(t1) || t1 < t0 || samples.size() < 2)
        return false;
    for(std::size_t i = 0; i < samples.size(); ++i)
    {
        if(!std::isfinite(samples[i].stamp) || !samples[i].acc.allFinite() ||
           !samples[i].gyr.allFinite() ||
           (i > 0 && samples[i].stamp <= samples[i - 1].stamp))
            return false;
    }
    return samples.front().stamp <= t0 + 1e-6 && samples.back().stamp >= t1 - 1e-6;
}

SubspaceNisResult evaluateSubspaceNis(
    const Eigen::Isometry3d& delta_imu_lidar,
    const Matrix6& sigma_imu_lidar,
    const Eigen::Isometry3d& delta_frontend_lidar,
    const GeometrySnapshot& geometry,
    int effective_matches,
    const TakeoverConfig& config)
{
    SubspaceNisResult result;
    if(!delta_frontend_lidar.matrix().allFinite() || !isRotation(delta_frontend_lidar.linear()))
    {
        result.triggered = true;
        result.match_collapsed = true;
        return result;
    }

    if(effective_matches < config.min_healthy_matches)
    {
        result.match_collapsed = true;
    }
    if(config.enable_mu_starvation_guard && geometry.mu_valid && geometry.mu.allFinite())
    {
        result.mu_min = std::max(0.0, geometry.mu(0));
        if(result.mu_min < config.mu_starvation_thresh &&
           effective_matches <= config.mu_starvation_max_matches)
        {
            result.mu_starved = true;
        }
    }

    const Eigen::Isometry3d diff = delta_imu_lidar.inverse() * delta_frontend_lidar;
    const Eigen::Matrix<double, 6, 1> e = se3Log(diff);

    Matrix6 cov = 0.5 * (sigma_imu_lidar + sigma_imu_lidar.transpose());
    cov.topLeftCorner<3, 3>().diagonal().array() += std::max(1e-8, config.pose_nis_floor_rot);
    cov.bottomRightCorner<3, 3>().diagonal().array() += std::max(1e-8, config.pose_nis_floor_trans);

    Eigen::LLT<Matrix6> full_llt(cov);
    if(full_llt.info() == Eigen::Success)
    {
        result.gamma_full6 = e.dot(full_llt.solve(e));
    }

    std::vector<Eigen::Matrix<double, 6, 1>> basis_cols;
    bool used_mu_basis = false;
    if(config.use_mu_subspace && geometry.valid && geometry.mu_valid &&
       geometry.mu.allFinite() && geometry.V_mu.allFinite() &&
       isRotation(geometry.imu_T_lidar.linear()) && geometry.imu_T_lidar.translation().allFinite())
    {
        used_mu_basis = true;
        const Matrix6 J_il = imuToLidarJacobian(geometry.imu_T_lidar);
        for(int k = 0; k < 6; ++k)
        {
            if(geometry.mu(k) < config.mu_thresh)
            {
                const Eigen::Matrix<double, 6, 1> col = J_il * geometry.V_mu.col(k);
                if(col.allFinite() && col.norm() > 1e-9)
                {
                    basis_cols.push_back(col.normalized());
                }
            }
        }
    }
    else if(geometry.valid && isRotation(geometry.imu_T_lidar.linear()))
    {
        const Eigen::Matrix3d R_li = geometry.imu_T_lidar.linear().transpose();
        const Eigen::Matrix3d V_r_lidar = R_li * geometry.V_r_imu;
        const Eigen::Matrix3d V_t_lidar = R_li * geometry.V_t_imu;
        for(int k = 0; k < 3; ++k)
        {
            if(geometry.lambda_r(k) < config.lambda_thresh_rot)
            {
                Eigen::Matrix<double, 6, 1> col = Eigen::Matrix<double, 6, 1>::Zero();
                col.head<3>() = V_r_lidar.col(k);
                basis_cols.push_back(col);
            }
        }
        for(int k = 0; k < 3; ++k)
        {
            if(geometry.lambda_t(k) < config.lambda_thresh_trans)
            {
                Eigen::Matrix<double, 6, 1> col = Eigen::Matrix<double, 6, 1>::Zero();
                col.tail<3>() = V_t_lidar.col(k);
                basis_cols.push_back(col);
            }
        }
    }

    if(!basis_cols.empty())
    {
        const int raw_m = static_cast<int>(basis_cols.size());
        Eigen::MatrixXd V_raw(6, raw_m);
        for(int j = 0; j < raw_m; ++j)
        {
            V_raw.col(j) = basis_cols[j];
        }
        Eigen::MatrixXd V_d = V_raw;
        if(used_mu_basis)
        {
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(V_raw);
            V_d = qr.householderQ() * Eigen::MatrixXd::Identity(6, raw_m);
        }
        const int m = static_cast<int>(V_d.cols());
        const Eigen::VectorXd e_sub = V_d.transpose() * e;
        Eigen::MatrixXd cov_sub = V_d.transpose() * cov * V_d;
        cov_sub = 0.5 * (cov_sub + cov_sub.transpose());
        cov_sub.diagonal().array() += 1e-9;
        Eigen::LLT<Eigen::MatrixXd> sub_llt(cov_sub);
        if(sub_llt.info() == Eigen::Success)
        {
            result.dof = m;
            result.gamma_subspace = e_sub.dot(sub_llt.solve(e_sub));
            result.chi2_threshold = chiSquare99Threshold(m);
            if(result.gamma_subspace > result.chi2_threshold)
            {
                result.triggered = true;
            }
        }
    }

    // Full-6D burst jump, match collapse, or sustained mu starvation guard
    if(result.match_collapsed || result.mu_starved || result.gamma_full6 > chiSquare99Threshold(6))
    {
        if(result.dof == 0)
        {
            result.dof = 6;
            result.gamma_subspace = result.gamma_full6;
            result.chi2_threshold = chiSquare99Threshold(6);
        }
        result.triggered = true;
    }

    return result;
}
namespace
{
struct ImuKnot
{
    double stamp = 0.0;
    Eigen::Matrix3d R_wi = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_wi = Eigen::Vector3d::Zero();
    Eigen::Vector3d v_w = Eigen::Vector3d::Zero();
    Eigen::Vector3d omega_b = Eigen::Vector3d::Zero();
    Eigen::Vector3d acc_w = Eigen::Vector3d::Zero();
};
} // namespace

pcl::PointCloud<PointType>::Ptr deskewScanWithSafeBias(
    const RawScanEntry& raw_scan,
    const std::vector<RawImuSample>& imu_samples,
    const Eigen::Isometry3d& world_T_lidar_end,
    const Eigen::Vector3d& vel_world_end,
    const Eigen::Vector3d& gravity_world,
    const Eigen::Isometry3d& imu_T_lidar,
    const Eigen::Vector3d& safe_bg,
    const Eigen::Vector3d& safe_ba)
{
    pcl::PointCloud<PointType>::Ptr clean_cloud(new pcl::PointCloud<PointType>());
    if(!raw_scan.raw_cloud || raw_scan.raw_cloud->empty())
    {
        return clean_cloud;
    }

    const std::size_t n_pts = raw_scan.raw_cloud->size();
    clean_cloud->reserve(n_pts);

    const Eigen::Isometry3d lidar_T_imu = imu_T_lidar.inverse();
    const Eigen::Isometry3d world_T_imu_end = world_T_lidar_end * lidar_T_imu;
    const Eigen::Isometry3d lidar_end_inv = world_T_lidar_end.inverse();

    // Build dense time grid backward from end_stamp to beg_stamp
    std::vector<double> grid;
    grid.push_back(raw_scan.beg_stamp);
    for(const auto& s : imu_samples)
    {
        if(s.stamp > raw_scan.beg_stamp + 1e-7 && s.stamp < raw_scan.end_stamp - 1e-7)
        {
            grid.push_back(s.stamp);
        }
    }
    if(raw_scan.end_stamp > raw_scan.beg_stamp + 1e-7)
    {
        grid.push_back(raw_scan.end_stamp);
    }

    auto sampleAt = [&](double ts) -> std::pair<Eigen::Vector3d, Eigen::Vector3d>
    {
        if(imu_samples.empty())
        {
            return {-gravity_world, Eigen::Vector3d::Zero()};
        }
        if(ts <= imu_samples.front().stamp || imu_samples.size() == 1)
        {
            return {imu_samples.front().acc - safe_ba, imu_samples.front().gyr - safe_bg};
        }
        if(ts >= imu_samples.back().stamp)
        {
            return {imu_samples.back().acc - safe_ba, imu_samples.back().gyr - safe_bg};
        }
        auto it = std::upper_bound(imu_samples.begin(), imu_samples.end(), ts,
            [](double t, const RawImuSample& s) { return t < s.stamp; });
        const RawImuSample& s1 = *it;
        const RawImuSample& s0 = *(it - 1);
        const double denom = std::max(1e-9, s1.stamp - s0.stamp);
        const double alpha = std::clamp((ts - s0.stamp) / denom, 0.0, 1.0);
        const Eigen::Vector3d acc = (1.0 - alpha) * s0.acc + alpha * s1.acc - safe_ba;
        const Eigen::Vector3d gyr = (1.0 - alpha) * s0.gyr + alpha * s1.gyr - safe_bg;
        return {acc, gyr};
    };

    std::vector<ImuKnot> knots(grid.size());
    ImuKnot end_knot;
    end_knot.stamp = grid.back();
    end_knot.R_wi = world_T_imu_end.linear();
    end_knot.p_wi = world_T_imu_end.translation();
    end_knot.v_w = vel_world_end;
    const auto [acc_end_b, gyr_end_b] = sampleAt(end_knot.stamp);
    end_knot.omega_b = gyr_end_b;
    end_knot.acc_w = end_knot.R_wi * acc_end_b + gravity_world;
    knots.back() = end_knot;

    for(int idx = static_cast<int>(grid.size()) - 2; idx >= 0; --idx)
    {
        const ImuKnot& next_k = knots[idx + 1];
        const double t_a = grid[idx];
        const double dt = next_k.stamp - t_a;
        const auto [acc_mid_b, gyr_mid_b] = sampleAt(t_a + 0.5 * dt);

        ImuKnot prev_k;
        prev_k.stamp = t_a;
        prev_k.omega_b = gyr_mid_b;
        prev_k.R_wi = next_k.R_wi * Exp(gyr_mid_b, -dt);
        prev_k.acc_w = 0.5 * (next_k.R_wi + prev_k.R_wi) * acc_mid_b + gravity_world;
        prev_k.v_w = next_k.v_w - prev_k.acc_w * dt;
        prev_k.p_wi = next_k.p_wi - next_k.v_w * dt + 0.5 * prev_k.acc_w * dt * dt;
        knots[idx] = prev_k;
    }

    for(const PointType& raw_pt : raw_scan.raw_cloud->points)
    {
        if(!std::isfinite(raw_pt.x) || !std::isfinite(raw_pt.y) || !std::isfinite(raw_pt.z))
            continue;
        const double pt_time =
            std::clamp(raw_scan.beg_stamp + static_cast<double>(raw_pt.curvature) * 1e-3,
                       grid.front(), grid.back());

        auto it = std::upper_bound(knots.begin(), knots.end(), pt_time,
            [](double t, const ImuKnot& k) { return t < k.stamp; });
        std::size_t k_idx = 0;
        if(it == knots.begin())
        {
            k_idx = 0;
        }
        else
        {
            k_idx = static_cast<std::size_t>(std::distance(knots.begin(), it) - 1);
        }
        const ImuKnot& k0 = knots[k_idx];
        const double dt = pt_time - k0.stamp;

        Eigen::Isometry3d world_T_imu_pt = Eigen::Isometry3d::Identity();
        world_T_imu_pt.linear() = k0.R_wi * Exp(k0.omega_b, dt);
        world_T_imu_pt.translation() = k0.p_wi + k0.v_w * dt + 0.5 * k0.acc_w * dt * dt;

        const Eigen::Isometry3d end_T_pt = lidar_end_inv * (world_T_imu_pt * imu_T_lidar);
        const Eigen::Vector3d p_clean =
            end_T_pt * Eigen::Vector3d(raw_pt.x, raw_pt.y, raw_pt.z);

        PointType out_pt = raw_pt;
        out_pt.x = static_cast<float>(p_clean.x());
        out_pt.y = static_cast<float>(p_clean.y());
        out_pt.z = static_cast<float>(p_clean.z());
        clean_cloud->push_back(out_pt);
    }

    clean_cloud->width = static_cast<std::uint32_t>(clean_cloud->size());
    clean_cloud->height = 1;
    clean_cloud->is_dense = true;
    return clean_cloud;
}

bool checkCleanCloudGeometryHealthy(const pcl::PointCloud<PointType>& cloud,
                                    double lambda_thresh,
                                    int min_points,
                                    double& out_lambda_min)
{
    out_lambda_min = 0.0;
    if(static_cast<int>(cloud.size()) < std::max(10, min_points))
    {
        return false;
    }

    auto sg = std::make_shared<small_gicp::PointCloud>();
    sg->points.reserve(cloud.size());
    for(const auto& p : cloud.points)
    {
        if(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z))
        {
            sg->points.emplace_back(p.x, p.y, p.z, 1.0);
        }
    }
    if(static_cast<int>(sg->size()) < std::max(10, min_points))
    {
        return false;
    }

    small_gicp::KdTree<small_gicp::PointCloud> tree(sg);
    small_gicp::estimate_covariances(*sg, tree, 10);

    Eigen::Matrix3d info = Eigen::Matrix3d::Zero();
    int valid_normals = 0;
    for(std::size_t i = 0; i < sg->size(); ++i)
    {
        const Eigen::Matrix3d cov = sg->cov(i).topLeftCorner<3, 3>();
        if(!cov.allFinite())
            continue;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov);
        if(es.info() != Eigen::Success)
            continue;
        const Eigen::Vector3d n = es.eigenvectors().col(0);
        info += n * n.transpose();
        ++valid_normals;
    }
    if(valid_normals < std::max(10, min_points))
    {
        return false;
    }

    info /= static_cast<double>(valid_normals);
    info = 0.5 * (info + info.transpose());
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> spec(info, Eigen::EigenvaluesOnly);
    if(spec.info() != Eigen::Success || !spec.eigenvalues().allFinite())
    {
        return false;
    }
    out_lambda_min = std::max(0.0, spec.eigenvalues()(0));
    return out_lambda_min >= lambda_thresh;
}

double computeWeakAxisSigma(const Eigen::Matrix3d& pos_cov_map,
                            const Eigen::Vector3d& weak_axis_map,
                            bool has_weak_axis)
{
    if(!pos_cov_map.allFinite())
    {
        return std::numeric_limits<double>::infinity();
    }
    const Eigen::Matrix3d sym = 0.5 * (pos_cov_map + pos_cov_map.transpose());
    if(has_weak_axis && weak_axis_map.allFinite() && weak_axis_map.norm() > 1e-6)
    {
        const Eigen::Vector3d u = weak_axis_map.normalized();
        return std::sqrt(std::max(0.0, u.dot(sym * u)));
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(sym, Eigen::EigenvaluesOnly);
    if(es.info() != Eigen::Success || !es.eigenvalues().allFinite())
    {
        return std::numeric_limits<double>::infinity();
    }
    return std::sqrt(std::max(0.0, es.eigenvalues().maxCoeff()));
}
} // namespace pgo
