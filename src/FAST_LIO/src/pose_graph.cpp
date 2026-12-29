/*
This file is an extension of FAST-LIO2.
Developer: XresKing Howard <XresKing1109935337@outlook.com>


This file implements loop detection and pose graph optimization.
*/
#include "pose_graph.hpp"
#include "console_log.hpp"
#include "diagnostic_io.hpp"
#include "common_lib.h"
#include "degenerate_aware_module.hpp"
#include "relative_odom_propagator.hpp"
#include "spatial_corr_info.hpp"
#include "ros/console.h"

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <boost/make_shared.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <iomanip>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/navigation/AttitudeFactor.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <limits>
#include <list>
#include <mutex>
#include <memory>
#include <omp.h>
#include <pcl/point_cloud.h>
#include <small_gicp/registration/registration_result.hpp>
#include <tbb/global_control.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/gicp.h>

#include <small_gicp/registration/registration_helper.hpp>
#include <small_gicp/ann/kdtree_omp.hpp>
#include <small_gicp/factors/gicp_factor.hpp>
#include <small_gicp/factors/robust_kernel.hpp>
#include <small_gicp/registration/reduction_omp.hpp>
#include <small_gicp/registration/registration.hpp>
#include <small_gicp/util/normal_estimation_omp.hpp>
#include <vector>

namespace
{
/****
 * [PGO MODIFICATION BEGIN: ABI-safe PGO cloud downsampling]
 * Intent: select the first finite PointXYZINormal in each voxel without using
 *         pcl::VoxelGrid. Tests xposed heap corruption when temporary
 *         VoxelGrid output clouds were released in both candidate-submap and
 *         global-map paths with the installed PCL/Eigen build combination.
 * Coordinate convention: this helper is frame-agnostic; it preserves input
 *         coordinates and every point field, changing only point density.
 * Ownership: the returned cloud is independent and owns copied points only.
 ****/
 // 这一部分是ai的黑箱，我不知道也不想知道里面在干什么，有兴趣可以研究一下
struct VoxelKey
{
  std::int64_t x;
  std::int64_t y;
  std::int64_t z;

  bool operator==(const VoxelKey &other) const
  {
    return x == other.x && y == other.y && z == other.z;
  }
};

struct VoxelKeyHash
{
  std::size_t operator()(const VoxelKey &key) const
  {
    std::size_t seed = std::hash<std::int64_t>{}(key.x);
    seed ^= std::hash<std::int64_t>{}(key.y) + 0x9e3779b9U +
            (seed << 6U) + (seed >> 2U);
    seed ^= std::hash<std::int64_t>{}(key.z) + 0x9e3779b9U +
            (seed << 6U) + (seed >> 2U);
    return seed;
  }
};

pcl::PointCloud<PointType>::Ptr voxelSelect(
    const pcl::PointCloud<PointType>::ConstPtr &input, const double leaf_size)
{
  pcl::PointCloud<PointType>::Ptr output(new pcl::PointCloud<PointType>());
  if (!input || input->empty()) return output;
  if (leaf_size <= 0.0)
  {
    *output = *input;
    return output;
  }

  output->reserve(input->size());
  std::unordered_set<VoxelKey, VoxelKeyHash> occupied_voxels;
  occupied_voxels.reserve(input->size());
  const double inverse_leaf = 1.0 / leaf_size;
  for (const PointType &point : input->points)
  {
    if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
        !std::isfinite(point.z))
      continue;

    const VoxelKey key{
        static_cast<std::int64_t>(std::floor(point.x * inverse_leaf)),
        static_cast<std::int64_t>(std::floor(point.y * inverse_leaf)),
        static_cast<std::int64_t>(std::floor(point.z * inverse_leaf))};
    if (occupied_voxels.emplace(key).second) output->push_back(point);
  }
  output->width = static_cast<std::uint32_t>(output->size());
  output->height = 1;
  output->is_dense = true;
  return output;
}

// Use native small_gicp clouds: its PCL adapter requires PCL >= 1.11.
small_gicp::PointCloud::Ptr toSmallGicpCloud(const pcl::PointCloud<PointType>& input)
{
    auto output = std::make_shared<small_gicp::PointCloud>();
    output->resize(input.size());
    for(std::size_t i = 0; i < input.size(); ++i)
        output->point(i) << input[i].x, input[i].y, input[i].z, 1.0;
    return output;
}

gtsam::Pose3 toPose3(const Eigen::Isometry3d &transform)
{
  return gtsam::Pose3(gtsam::Rot3(transform.rotation()),
                      gtsam::Point3(transform.translation()));
}

Eigen::Isometry3d toIsometry(const gtsam::Pose3 &pose)
{
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.matrix() = pose.matrix();
  return transform;
}

gtsam::ISAM2Params makeIsamParams()
{
  gtsam::ISAM2Params params;
  params.relinearizeThreshold = 0.01;
  params.relinearizeSkip = 1;
  return params;
}

gtsam::PreintegratedCombinedMeasurements clonePimWithRotatedGravity(
    const gtsam::PreintegratedCombinedMeasurements& src,
    const Eigen::Matrix3d& R_A_B)
{
  struct PimCloner : public gtsam::PreintegratedCombinedMeasurements
  {
    PimCloner(const gtsam::PreintegratedCombinedMeasurements& base,
              const Eigen::Matrix3d& R)
        : gtsam::PreintegratedCombinedMeasurements(base)
    {
      auto new_params =
          boost::make_shared<gtsam::PreintegratedCombinedMeasurements::Params>(this->p());
      new_params->n_gravity = R * new_params->n_gravity;
      this->p_ = new_params;
    }
  };
  return PimCloner(src, R_A_B);
}
}  // namespace

// 超绝构建函数
PgoBackend::PgoBackend(const PgoConfig& config)
    : config_(config), isam_(makeIsamParams()), structural_priors_(config.structural)
{
    initializeDiagnostics();
}

PgoBackend::~PgoBackend()
{
    stop();
}

void PgoBackend::start()
{
    // 开线程
    if(!config_.enabled) return;
    //const Eigen::Isometry3d &transform;
    bool expected = false;
    if(!running_.compare_exchange_strong(expected, true)) return;
    {
        std::lock_guard<std::mutex> graph_lock(graph_mutex_);
        finalized_ = false;
    }
    {
        std::lock_guard<std::mutex> loop_lock(loop_mutex_);
        loop_running_.store(true);
        pending_loop_jobs_.clear();
        completed_loop_batches_.clear();
    }
    loop_worker_thread_ = std::thread(&PgoBackend::loopWorkerLoop, this);
    worker_thread_ = std::thread(&PgoBackend::workerLoop, this);
}

void PgoBackend::stop()
{
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        running_.store(false);
    }
    queue_cv_.notify_all();
    if(worker_thread_.joinable())
        worker_thread_.join();
    {
        std::lock_guard<std::mutex> loop_lock(loop_mutex_);
        loop_running_.store(false);
    }
    loop_cv_.notify_all();
    if(loop_worker_thread_.joinable())
        loop_worker_thread_.join();
    loop_log_enabled_.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lock(graph_mutex_);
    if(finalized_)
        return;
    finalized_ = true;
    const auto t_stop0 = std::chrono::steady_clock::now();
    if(drainCompletedLoopBatches(nullptr))
    {
        try
        {
            updateIsam();
            updateMapToOdomCorrection();
            ++graph_version_;
            publishReadState();
            writeOptimizationDiagnostics(0);
        }
        catch(const std::exception& error)
        {
            FL_ERROR("PGO", "stop_update_failed", "reason=" << error.what());
        }
        catch(...)
        {
            FL_ERROR("PGO", "stop_update_failed", "reason=unknown");
        }
    }
    writePoseHistory();
    if(!config_.diagnostics_directory.empty())
    {
        std::size_t total_keyframes = keyframes_.size();
        std::size_t total_estimates = 0;
        for(const auto& kf : keyframes_)
        {
            if(optimized_estimates_.exists(gtsam::Symbol('x', kf.id)))
                ++total_estimates;
        }
        for(const auto& session : archived_sessions_)
        {
            total_keyframes += session.keyframes.size();
            for(const auto& kf : session.keyframes)
            {
                if(session.estimates.exists(gtsam::Symbol('x', kf.id)))
                    ++total_estimates;
            }
        }
        std::size_t p_landmark_count = 0;
        for(const auto kv : optimized_estimates_)
        {
            if(gtsam::Symbol(kv.key).chr() == 'p')
                ++p_landmark_count;
        }
        const OdomNisSummary odom_nis = computeOdomNisSummaryLocked(0);
        std::size_t empty_cloud_kfs = 0;
        std::size_t consec_empty = 0;
        std::size_t max_consec_empty = 0;
        double total_kf_dur = 0.0;
        double valid_lidar_dur = 0.0;
        for(std::size_t ki = 0; ki < keyframes_.size(); ++ki)
        {
            const bool is_empty = (!keyframes_[ki].cloud_lidar || keyframes_[ki].cloud_lidar->empty());
            if(is_empty)
            {
                ++empty_cloud_kfs;
                ++consec_empty;
                if(consec_empty > max_consec_empty) max_consec_empty = consec_empty;
            }
            else
            {
                consec_empty = 0;
            }
            if(ki > 0)
            {
                const double dt_kf = std::max(0.0, keyframes_[ki].stamp - keyframes_[ki - 1].stamp);
                total_kf_dur += dt_kf;
                if(!is_empty && !keyframes_[ki].starvation_imu_fallback && !keyframes_[ki].quarantined)
                    valid_lidar_dur += dt_kf;
            }
        }
        const double valid_lidar_cov_ratio = (total_kf_dur > 1e-6) ? (valid_lidar_dur / total_kf_dur) : 0.0;
        // stop() is idempotent. Replace only this run's completion marker.
        std::ofstream final;
        if(diagnostic::open(final, config_.diagnostics_directory + "/pgo_final.csv"))
        {
            final << "last_successful_batch,keyframes,estimates,verified_loops,grav_inv_checks,grav_inv_inflated,plane_bridges,plane_bridge_median_norm_res,plane_bridge_dcs_downweighted_ratio,p_landmarks,reg_attempted,reg_accepted,reg_rejected_chi2,reg_rejected_low_rank,reg_rank_mean,marg_info_loss_mean,max_active_tracks,reg_rejected_low_gain,reg_gain_min_mean,reg_gain_weak_mean,odom_nis_count,odom_nis_mean,odom_nis_p90,odom_nis_in99_ratio,reg_rejected_consistency,deterministic_loop_mode,ikdtree_sync_rebuild_en,empty_cloud_keyframes,max_consec_empty_kfs,valid_lidar_update_cov_ratio,fidelity_mode,fidelity_enter_count,fidelity_exit_count,loop_rejected_risk,loop_rolled_back,plane_rejected_risk\n"
                  << graph_version_.load() << ',' << total_keyframes << ','
                  << total_estimates << ',' << loop_constraints_.size() << ','
                  << structural_priors_.totalPlaneGravInvChecks() << ','
                  << structural_priors_.totalPlaneGravInvInflated() << ','
                  << structural_priors_.totalPlaneBridgesAdded() << ','
                  << structural_priors_.lastBridgeMedianNormRes() << ','
                  << structural_priors_.bridgeDcsDownweightedRatio() << ','
                  << p_landmark_count << ','
                  << structural_priors_.totalRegAttempted() << ','
                  << structural_priors_.totalRegAccepted() << ','
                  << structural_priors_.totalRegRejectedChi2() << ','
                  << structural_priors_.totalRegRejectedLowRank() << ','
                  << structural_priors_.meanRegRank() << ','
                  << structural_priors_.meanMargInfoLossRatio() << ','
                  << structural_priors_.maxActiveTracksObserved() << ','
                  << structural_priors_.totalRegRejectedLowGain() << ','
                  << structural_priors_.meanRegGainMin() << ','
                  << structural_priors_.meanRegGainWeak() << ','
                  << odom_nis.count << ','
                  << odom_nis.mean << ','
                  << odom_nis.p90 << ','
                  << odom_nis.in99_ratio << ','
                  << structural_priors_.totalRegRejectedConsistency() << ','
                  << (config_.deterministic_loop_mode ? 1 : 0) << ','
                  << (config_.ikdtree_sync_rebuild_en ? 1 : 0) << ','
                  << empty_cloud_kfs << ','
                  << max_consec_empty << ','
                  << valid_lidar_cov_ratio << ','
                  << static_cast<int>(fidelity_mode_) << ','
                  << fidelity_enter_count_ << ','
                  << fidelity_exit_count_ << ','
                  << loop_rejected_risk_ << ','
                  << loop_rolled_back_count_ << ','
                  << structural_priors_.totalPlaneRejectedRisk() << '\n';
            diagnostic::check(final, "pgo_final.csv", true);
        }
        std::ofstream pos_cov_out;
        const auto t_cov0 = std::chrono::steady_clock::now();
        if(diagnostic::open(pos_cov_out, config_.diagnostics_directory + "/pgo_final_pos_cov.csv"))
        {
            const std::size_t cov_stride =
                static_cast<std::size_t>(std::max(1, config_.final_cov_export_stride));
            pos_cov_out << "id,t,c_xx,c_xy,c_xz,c_yy,c_yz,c_zz\n";
            for(std::size_t ki = 0; ki < keyframes_.size(); ++ki)
            {
                if(cov_stride > 1 && ki != 0 && ki + 1 != keyframes_.size() && (ki % cov_stride) != 0)
                    continue;
                const auto& kf = keyframes_[ki];
                const gtsam::Symbol sym('x', kf.id);
                if(!optimized_estimates_.exists(sym))
                    continue;
                try
                {
                    const gtsam::Matrix marginal = isam_.marginalCovariance(sym);
                    if(marginal.rows() == 6 && marginal.cols() == 6 && marginal.allFinite())
                    {
                        const pgo::Matrix6 cov6 = 0.5 * (marginal + marginal.transpose());
                        const Eigen::Matrix3d R_ml =
                            optimized_estimates_.at<gtsam::Pose3>(sym).rotation().matrix();
                        Eigen::Matrix3d cov_pos =
                            R_ml * cov6.bottomRightCorner<3, 3>() * R_ml.transpose();
                        cov_pos = 0.5 * (cov_pos + cov_pos.transpose());
                        pos_cov_out << kf.id << ',' << std::setprecision(15) << kf.stamp << ','
                                    << cov_pos(0, 0) << ',' << cov_pos(0, 1) << ',' << cov_pos(0, 2) << ','
                                    << cov_pos(1, 1) << ',' << cov_pos(1, 2) << ',' << cov_pos(2, 2) << '\n';
                    }
                }
                catch(const std::exception&)
                {
                }
            }
            diagnostic::check(pos_cov_out, "pgo_final_pos_cov.csv", true);
        }
        std::ofstream pose_cov6_out;
        if(diagnostic::open(pose_cov6_out, config_.diagnostics_directory + "/pgo_final_pose_cov6.csv"))
        {
            pose_cov6_out << "id,t,qx,qy,qz,qw,"
                          << "p00,p01,p02,p03,p04,p05,"
                          << "p11,p12,p13,p14,p15,"
                          << "p22,p23,p24,p25,"
                          << "p33,p34,p35,"
                          << "p44,p45,p55,"
                          << "vt0_wx,vt0_wy,vt0_wz,lam_t0\n";
            const std::size_t cov_stride = static_cast<std::size_t>(std::max(1, config_.final_cov_export_stride));
            for(std::size_t ki = 0; ki < keyframes_.size(); ++ki)
            {
                if(cov_stride > 1 && ki != 0 && ki + 1 != keyframes_.size() && (ki % cov_stride) != 0)
                    continue;
                const auto& kf = keyframes_[ki];
                const gtsam::Symbol sym('x', kf.id);
                if(!optimized_estimates_.exists(sym))
                    continue;
                try
                {
                    const gtsam::Matrix marginal = isam_.marginalCovariance(sym);
                    if(marginal.rows() == 6 && marginal.cols() == 6 && marginal.allFinite())
                    {
                        const pgo::Matrix6 cov6 = 0.5 * (marginal + marginal.transpose());
                        const Eigen::Matrix3d R_ml =
                            optimized_estimates_.at<gtsam::Pose3>(sym).rotation().matrix();
                        const Eigen::Quaterniond q_ml(R_ml);
                        pose_cov6_out << kf.id << ',' << std::setprecision(15) << kf.stamp << ','
                                      << q_ml.x() << ',' << q_ml.y() << ',' << q_ml.z() << ',' << q_ml.w();
                        for(int r = 0; r < 6; ++r)
                            for(int c = r; c < 6; ++c)
                                pose_cov6_out << ',' << cov6(r, c);
                        if(kf.degen_valid && kf.V_t_lidar.allFinite() && kf.lambda_t.allFinite())
                        {
                            Eigen::Vector3d vt0_w = R_ml * kf.V_t_lidar.col(0);
                            if(vt0_w.norm() > 1e-6) vt0_w.normalize();
                            pose_cov6_out << ',' << vt0_w.x() << ',' << vt0_w.y() << ',' << vt0_w.z()
                                          << ',' << kf.lambda_t(0) << '\n';
                        }
                        else
                        {
                            pose_cov6_out << ",nan,nan,nan,nan\n";
                        }
                    }
                }
                catch(const std::exception&)
                {
                }
            }
            diagnostic::check(pose_cov6_out, "pgo_final_pose_cov6.csv", true);
        }
        stop_cov_export_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_cov0).count();
        stop_total_ms_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_stop0).count();

        auto percentileMs = [](std::vector<double> vals, double q) -> double {
            if(vals.empty()) return 0.0;
            std::sort(vals.begin(), vals.end());
            const double idx = q * static_cast<double>(vals.size() - 1);
            const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
            const std::size_t hi = std::min(vals.size() - 1, lo + 1);
            const double frac = idx - static_cast<double>(lo);
            return vals[lo] * (1.0 - frac) + vals[hi] * frac;
        };
        std::vector<double> loop_ms_copy;
        {
            std::lock_guard<std::mutex> loop_lock(loop_mutex_);
            loop_ms_copy = loop_job_ms_;
        }
        auto summarizeNis = [](const std::vector<PreUpdateNisSample>& samples,
                               bool normalize_by_dof,
                               double& mean_out,
                               double& p90_out,
                               double& in99_out) -> std::size_t {
            mean_out = std::numeric_limits<double>::quiet_NaN();
            p90_out = std::numeric_limits<double>::quiet_NaN();
            in99_out = std::numeric_limits<double>::quiet_NaN();
            if(samples.empty()) return 0;
            std::vector<double> vals;
            vals.reserve(samples.size());
            double sum = 0.0;
            std::size_t in99 = 0;
            for(const auto& s : samples)
            {
                if(!std::isfinite(s.nis) || s.dof <= 0) continue;
                const double v = normalize_by_dof ? (s.nis / static_cast<double>(s.dof)) : s.nis;
                vals.push_back(v);
                sum += v;
                const double thr = pgo::chi2Threshold99(s.dof);
                if(std::isfinite(thr) && s.nis <= thr) ++in99;
            }
            if(vals.empty()) return 0;
            std::sort(vals.begin(), vals.end());
            mean_out = sum / static_cast<double>(vals.size());
            const double idx = 0.90 * static_cast<double>(vals.size() - 1);
            const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
            const std::size_t hi = std::min(vals.size() - 1, lo + 1);
            const double frac = idx - static_cast<double>(lo);
            p90_out = vals[lo] * (1.0 - frac) + vals[hi] * frac;
            in99_out = static_cast<double>(in99) / static_cast<double>(vals.size());
            return vals.size();
        };
        std::vector<PreUpdateNisSample> pre_nis_all;
        pre_nis_all.reserve(pre_nis_loop_all_.size() + pre_nis_grav_.size());
        pre_nis_all.insert(pre_nis_all.end(), pre_nis_loop_all_.begin(), pre_nis_loop_all_.end());
        pre_nis_all.insert(pre_nis_all.end(), pre_nis_grav_.begin(), pre_nis_grav_.end());
        double pre_mean = 0.0, pre_p90 = 0.0, pre_in99 = 0.0;
        double loop_mean = 0.0, loop_p90 = 0.0, loop_in99 = 0.0;
        double loop_all_mean = 0.0, loop_all_p90 = 0.0, loop_all_in99 = 0.0;
        double loop_rej_mean = 0.0, loop_rej_p90 = 0.0, loop_rej_in99 = 0.0;
        double grav_mean = 0.0, grav_p90 = 0.0, grav_in99 = 0.0;
        const std::size_t pre_cnt = summarizeNis(pre_nis_all, true, pre_mean, pre_p90, pre_in99);
        const std::size_t loop_cnt = summarizeNis(pre_nis_loop_, false, loop_mean, loop_p90, loop_in99);
        const std::size_t loop_all_cnt = summarizeNis(pre_nis_loop_all_, false, loop_all_mean, loop_all_p90, loop_all_in99);
        const std::size_t loop_rej_cnt = summarizeNis(pre_nis_loop_rejected_, false, loop_rej_mean, loop_rej_p90, loop_rej_in99);
        const std::size_t grav_cnt = summarizeNis(pre_nis_grav_, false, grav_mean, grav_p90, grav_in99);

        std::ofstream timing_out;
        if(diagnostic::open(timing_out, config_.diagnostics_directory + "/pgo_timing_summary.csv"))
        {
            timing_out << "kf_count,kf_total_p50_ms,kf_total_p90_ms,kf_total_p99_ms,"
                       << "structural_p50_ms,structural_p90_ms,isam_p50_ms,isam_p90_ms,"
                       << "loop_jobs,loop_p50_ms,loop_p90_ms,final_factors,"
                       << "stop_cov_export_ms,stop_total_ms,gicp_calls,dropped_loop_jobs,non_odom_interventions,"
                       << "loop_rejected_low_mu,loop_rejected_consistency,loop_rejected_degenerate,"
                       << "pre_nis_count,pre_nis_norm_mean,pre_nis_norm_p90,pre_nis_in99_ratio,"
                       << "loop_nis_count,loop_nis_mean,loop_nis_in99_ratio,"
                       << "grav_nis_count,grav_nis_mean,grav_nis_in99_ratio,"
                       << "loop_nis_all_count,loop_nis_all_mean,loop_nis_all_in99_ratio,"
                       << "loop_nis_rej_count,loop_nis_rej_mean,"
                       << "loop_rejected_risk,loop_rolled_back,plane_rejected_risk,"
                       << "fidelity_mode,fidelity_enter_count,fidelity_exit_count\n"
                       << pgo_kf_total_ms_.size() << ','
                       << percentileMs(pgo_kf_total_ms_, 0.50) << ','
                       << percentileMs(pgo_kf_total_ms_, 0.90) << ','
                       << percentileMs(pgo_kf_total_ms_, 0.99) << ','
                       << percentileMs(pgo_structural_ms_, 0.50) << ','
                       << percentileMs(pgo_structural_ms_, 0.90) << ','
                       << percentileMs(pgo_isam_ms_, 0.50) << ','
                       << percentileMs(pgo_isam_ms_, 0.90) << ','
                       << loop_ms_copy.size() << ','
                       << percentileMs(loop_ms_copy, 0.50) << ','
                       << percentileMs(loop_ms_copy, 0.90) << ','
                       << isam_.getFactorsUnsafe().size() << ','
                       << stop_cov_export_ms_ << ','
                       << stop_total_ms_ << ','
                       << gicp_call_count_.load(std::memory_order_relaxed) << ','
                       << dropped_loop_jobs_.load(std::memory_order_relaxed) << ','
                       << non_odom_interventions_ << ','
                       << loop_rejected_low_mu_ << ','
                       << loop_rejected_consistency_ << ','
                       << loop_rejected_degenerate_ << ','
                       << pre_cnt << ',' << pre_mean << ',' << pre_p90 << ',' << pre_in99 << ','
                       << loop_cnt << ',' << loop_mean << ',' << loop_in99 << ','
                       << grav_cnt << ',' << grav_mean << ',' << grav_in99 << ','
                       << loop_all_cnt << ',' << loop_all_mean << ',' << loop_all_in99 << ','
                       << loop_rej_cnt << ',' << loop_rej_mean << ','
                       << loop_rejected_risk_ << ',' << loop_rolled_back_count_ << ','
                       << structural_priors_.totalPlaneRejectedRisk() << ','
                       << static_cast<int>(fidelity_mode_) << ','
                       << fidelity_enter_count_ << ',' << fidelity_exit_count_ << '\n';
            diagnostic::check(timing_out, "pgo_timing_summary.csv", true);
        }
        for(auto* out : {&keyframe_log_, &pose_history_log_, &batch_log_, &factor_log_,
                        &loop_log_, &gravity_log_, &residual_log_})
            diagnostic::check(*out, "PGO logs", true);
    }
}

bool PgoBackend::enqueueKeyframe(KeyFrameData keyframe)
{
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if(!config_.enabled || !running_.load() || frontend_reset_pending_.load(std::memory_order_acquire)) return false;
        keyframe.id = 0;
        keyframe.session_generation = session_generation_.load(std::memory_order_acquire);
        keyframe_queue_.push(std::move(keyframe));
    }
    queue_cv_.notify_one();
    return true;
}

void PgoBackend::workerLoop()
{
    // Serialize GTSAM's internal TBB execution against concurrent OpenMP workers to
    // prevent tbbmalloc / BayesTree thread contention under high loop-closure rates.
    static const tbb::global_control tbb_serial(
        tbb::global_control::max_allowed_parallelism, 1);
    // 每处理一帧就弹掉一帧
    while(true)
    {
        KeyFrameData current_keyframe;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this]{ return !keyframe_queue_.empty() || !running_.load(); });
            if(!running_.load() && keyframe_queue_.empty()) break;
            current_keyframe = std::move(keyframe_queue_.front());
            keyframe_queue_.pop();
        }

        bool accepted = false;
        try
        {
            accepted = processKeyframe(current_keyframe);
        }
        catch (const std::exception &error)
        {
            FL_ERROR("KEYFRAME", "failed", "frame=" << current_keyframe.frontend_frame_id << " reason=" << error.what());
            if(!config_.diagnostics_directory.empty())
            {
                std::ofstream errors(config_.diagnostics_directory + "/pgo_errors.txt", std::ios::app);
                errors << "keyframe=" << current_keyframe.id << " next_batch="
                       << graph_version_.load() + 1 << ' ' << error.what() << '\n';
                diagnostic::check(errors, "pgo_errors.txt", true);
            }
        }
        {
            std::lock_guard<std::mutex> result_lock(result_mutex_);
            completed_frame_id_ = current_keyframe.frontend_frame_id;
            completed_frame_accepted_ = accepted;
            has_frame_result_ = true;
        }
    }
}

bool PgoBackend::getFrameResult(std::uint64_t frame_id, bool& accepted) const
{
    std::lock_guard<std::mutex> lock(result_mutex_);
    if(!has_frame_result_ || completed_frame_id_ != frame_id)
    {
        return false;
    }
    accepted = completed_frame_accepted_;
    return true;
}

bool PgoBackend::processKeyframe(KeyFrameData keyframe)
{
    std::lock_guard<std::mutex> lock(graph_mutex_);
    const auto t_kf0 = std::chrono::steady_clock::now();

    if(keyframe.session_generation != session_generation_.load(std::memory_order_acquire))
    {
        FL_WARN("KEYFRAME", "rejected", "frame=" << keyframe.frontend_frame_id << " reason=stale_generation");
        return false;
    }

    // Reject missing/corrupt IMU intervals on normal steps; only fall back after a
    // multi-second quarantine gap (>5 s) so ring-buffer eviction cannot deadlock recovery.
    const bool complete_imu = !keyframes_.empty() &&
        pgo::hasCompleteImuInterval(keyframe.raw_imu_interval, keyframes_.back().stamp, keyframe.stamp);
    const bool allow_gap_fallback = !keyframes_.empty() &&
        keyframe.raw_imu_interval.size() >= 2 &&
        (keyframe.stamp - keyframes_.back().stamp) > 5.0;
    if(keyframe.quarantined && !complete_imu && !allow_gap_fallback)
    {
        FL_ERROR("KEYFRAME", "rejected", "frame=" << keyframe.frontend_frame_id << " reason=missing_anchor_or_incomplete_imu");
        return false;
    }

    if(keyframe.merge_into_latest)
    {
        if(!keyframes_.empty() && keyframe.cloud_lidar && !keyframe.cloud_lidar->empty())
        {
            KeyFrameData& latest = keyframes_.back();
            pcl::PointCloud<PointType>::Ptr merged_cloud(new pcl::PointCloud<PointType>());
            if(latest.cloud_lidar)
                *merged_cloud = *latest.cloud_lidar;
            const Eigen::Isometry3d latest_T_curr =
                latest.odom_pose_lidar.inverse() * keyframe.odom_pose_lidar;
            merged_cloud->reserve(merged_cloud->size() + keyframe.cloud_lidar->size());
            for(const PointType& pt : keyframe.cloud_lidar->points)
            {
                if(!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
                    continue;
                const Eigen::Vector3d p_latest =
                    latest_T_curr * Eigen::Vector3d(pt.x, pt.y, pt.z);
                PointType merged_pt = pt;
                merged_pt.x = static_cast<float>(p_latest.x());
                merged_pt.y = static_cast<float>(p_latest.y());
                merged_pt.z = static_cast<float>(p_latest.z());
                merged_cloud->push_back(merged_pt);
            }
            if(config_.keyframe_voxel_leaf > 0.0 && !merged_cloud->empty())
            {
                merged_cloud = voxelSelect(merged_cloud, config_.keyframe_voxel_leaf);
            }
            latest.cloud_lidar = std::move(merged_cloud);
            if((config_.enable_scan_context_loop || config_.takeover.enabled) &&
               latest.cloud_lidar && !latest.cloud_lidar->empty())
            {
                const gtsam::Symbol latest_sym('x', latest.id);
                const Eigen::Isometry3d pose_map = optimized_estimates_.exists(latest_sym)
                    ? toIsometry(optimized_estimates_.at<gtsam::Pose3>(latest_sym))
                    : (map_to_odom_ * latest.odom_pose_lidar);
                const double yaw = std::atan2(pose_map.linear()(1, 0), pose_map.linear()(0, 0));
                const Eigen::Matrix3d R_rp =
                    Eigen::AngleAxisd(-yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
                    pose_map.linear();
                latest.scan_context =
                    pgo::extractScanContext<PointType>(latest.cloud_lidar, R_rp);
            }
            publishReadState();
            if(fastlio_log::keyframe_enabled.load())
            {
                FL_INFO("KEYFRAME", "merged", "session=" << current_session_id_ << " kf=" << latest.id << " frame=" << keyframe.frontend_frame_id << " nodes=" << keyframes_.size() << " points=" << latest.cloud_lidar -> size());
            }
        }
        return true;
    }

    const std::size_t saved_next_kf_id = next_keyframe_id_.load(std::memory_order_acquire);
    const std::size_t saved_next_export_id = next_export_id_.load(std::memory_order_acquire);
    const double saved_arc_len_m = arc_len_m_;
    const std::set<std::size_t> saved_nav_augmented_ids = nav_augmented_ids_;
    const bool saved_grav_init = gravity_reference_initialized_;
    const gtsam::Unit3 saved_grav_ref = gravity_reference_map_;
    const std::vector<Eigen::Vector3d> saved_grav_buf = gravity_consensus_buffer_;
    const bool saved_grav_bias_inserted = gravity_bias_node_inserted_;
    const Eigen::Vector3d saved_grav_nom_lidar = gravity_nominal_down_lidar_;
    const Eigen::Matrix<double, 3, 2> saved_grav_body_basis = gravity_body_basis_;
    const Eigen::Matrix<double, 3, 2> saved_grav_world_basis = gravity_world_basis_;
    const Eigen::Matrix3d saved_grav_init_R_wl = gravity_init_R_wl_;
    const double saved_grav_init_arc_len_m = gravity_init_arc_len_m_;
    const std::vector<Eigen::Vector3d> saved_grav_body_buf = gravity_body_consensus_buffer_;
    const int saved_grav_drift_streak = gravity_drift_streak_;
    const bool saved_grav_drift_active = gravity_drift_active_;
    const int saved_grav_drift_latch_kfs = gravity_drift_latch_kfs_;
    const double saved_last_valid_grav_stamp = last_valid_gravity_stamp_;
    const double saved_grav_latch_start_stamp = gravity_drift_latch_start_stamp_;
    const std::size_t saved_non_odom_interventions = non_odom_interventions_;
    const std::size_t saved_active_gravity_count = active_gravity_count_;
    const std::size_t saved_loop_rejected_risk = loop_rejected_risk_;
    const std::size_t saved_loop_rolled_back = loop_rolled_back_count_;
    const std::vector<PendingLoopFactorSlot> saved_pending_loop_slots = pending_loop_factor_slots_;
    const int saved_struct_consistent_streak = struct_consistent_streak_;
    const bool saved_has_last_loop_kf = has_last_loop_kf_;
    const std::size_t saved_last_loop_kf_id = last_loop_kf_id_;
    const bool saved_has_last_gravity_kf = has_last_gravity_kf_;
    const std::size_t saved_last_gravity_kf_id = last_gravity_kf_id_;
    const double saved_last_gravity_arc_len_m = last_gravity_arc_len_m_;
    const double saved_grav_att_res_ema = gravity_att_res_ema_deg_;
    const double saved_grav_drift_score = gravity_drift_score_;
    const pgo::StructuralPriorManager saved_structural_priors = structural_priors_;
    const gtsam::FactorIndices saved_pending_remove_indices = pending_remove_factor_indices_;
    const std::vector<pgo::StructuralStepReport::PendingSmartFactorSlot> saved_pending_smart_slots =
        pending_smart_factor_slots_;
    const std::size_t saved_loop_count = loop_constraints_.size();
    const std::size_t saved_odom_edges_size = odom_edges_.size();
    const bool saved_has_entry_anchor = has_active_entry_anchor_;
    const std::size_t saved_entry_anchor_id = active_entry_anchor_id_;
    const double saved_covis_stamp = last_covisibility_stamp_;

    KeyFrameData stored_kf;
    try
    {
    keyframe.id = next_keyframe_id_.fetch_add(1, std::memory_order_acq_rel);
    keyframe.session_id = current_session_id_;
    keyframe.export_id = next_export_id_.fetch_add(1, std::memory_order_acq_rel);

    const gtsam::Symbol current_symbol('x', keyframe.id);
    const gtsam::Pose3 current_pose = toPose3(keyframe.odom_pose_lidar);
    gtsam::Pose3 current_initial_pose = current_pose;

    if(keyframes_.empty())
    {
        // 这里就是接入那些特侦值的地方
        gtsam::Vector6 sigmas;
        sigmas << 1e-8, 1e-8, 1e-8, 1e-8, 1e-8, 1e-8;
        graph_.add(gtsam::PriorFactor<gtsam::Pose3>(
            current_symbol, current_pose, gtsam::noiseModel::Diagonal::Sigmas(sigmas)
        ));
        writeFactorDiagnostic("prior", keyframe.id, keyframe.id, keyframe.odom_pose_lidar,
                              pgo::Matrix6::Identity() * 1e-16);
    }
    else if(keyframe.quarantined)
    {
        const KeyFrameData& previous = keyframes_.back();
        const gtsam::Symbol prev_x('x', previous.id);
        const gtsam::Symbol prev_v('v', previous.id);
        const gtsam::Symbol prev_b('b', previous.id);
        const gtsam::Symbol curr_v('v', keyframe.id);
        const gtsam::Symbol curr_b('b', keyframe.id);

        const gtsam::Pose3 prev_pose = optimized_estimates_.exists(prev_x)
            ? optimized_estimates_.at<gtsam::Pose3>(prev_x)
            : toPose3(previous.odom_pose_lidar);
        const gtsam::imuBias::ConstantBias safe_bias(keyframe.safe_ba, keyframe.safe_bg);

        Eigen::Vector3d v_prev = map_to_odom_.linear() * previous.vel_odom;
        if(optimized_estimates_.exists(prev_v))
        {
            v_prev = optimized_estimates_.at<gtsam::Vector3>(prev_v);
        }

        if(nav_augmented_ids_.find(previous.id) == nav_augmented_ids_.end())
        {
            const double v_sigma = std::max(1e-3, config_.takeover.vel_prior_sigma);
            graph_.add(gtsam::PriorFactor<gtsam::Vector3>(
                prev_v, v_prev, gtsam::noiseModel::Isotropic::Sigma(3, v_sigma)));
            graph_.add(gtsam::PriorFactor<gtsam::imuBias::ConstantBias>(
                prev_b, safe_bias, gtsam::noiseModel::Isotropic::Sigma(6, 1e-3)));
            initial_estimates_.insert(prev_v, v_prev);
            initial_estimates_.insert(prev_b, safe_bias);
            nav_augmented_ids_.insert(previous.id);
        }

        const Eigen::Vector3d grav_map = gravity_reference_initialized_
            ? Eigen::Vector3d(G_m_s2 * gravity_reference_map_.unitVector())
            : Eigen::Vector3d(map_to_odom_.linear() * keyframe.gravity_odom);
        const bool have_full_imu = pgo::hasCompleteImuInterval(
            keyframe.raw_imu_interval, previous.stamp, keyframe.stamp);
        const auto pim_params = pgo::makeLidarPreintegrationParams(
            grav_map, keyframe.imu_T_lidar, config_.takeover);
        const double integrate_t0 = have_full_imu
            ? previous.stamp
            : std::max(previous.stamp, keyframe.raw_imu_interval.front().stamp);
        const auto pim = pgo::integrateImuInterval(
            keyframe.raw_imu_interval, integrate_t0, keyframe.stamp, pim_params, safe_bias);

        const gtsam::NavState pred_nav =
            pim.predict(gtsam::NavState(prev_pose, v_prev), safe_bias);
        current_initial_pose = pred_nav.pose();

        if(have_full_imu)
        {
            graph_.add(gtsam::CombinedImuFactor(
                prev_x, prev_v, current_symbol, curr_v, prev_b, curr_b, pim));
        }
        else
        {
            const double dt_total = std::max(0.1, keyframe.stamp - previous.stamp);
            const Eigen::Isometry3d rel_pred = toIsometry(prev_pose.between(pred_nav.pose()));
            gtsam::Vector6 fallback_sigmas;
            fallback_sigmas.head<3>().setConstant(std::max(0.2, 0.05 * dt_total));
            fallback_sigmas.tail<3>().setConstant(std::max(1.0, 0.5 * dt_total));
            graph_.add(gtsam::BetweenFactor<gtsam::Pose3>(
                prev_x, current_symbol, toPose3(rel_pred),
                gtsam::noiseModel::Diagonal::Sigmas(fallback_sigmas)));
            graph_.add(gtsam::PriorFactor<gtsam::Vector3>(
                curr_v, pred_nav.v(),
                gtsam::noiseModel::Isotropic::Sigma(3, std::max(0.5, 0.2 * dt_total))));
            graph_.add(gtsam::PriorFactor<gtsam::imuBias::ConstantBias>(
                curr_b, safe_bias, gtsam::noiseModel::Isotropic::Sigma(6, 1e-2)));
        }
        initial_estimates_.insert(curr_v, pred_nav.v());
        initial_estimates_.insert(curr_b, safe_bias);
        nav_augmented_ids_.insert(keyframe.id);
    }
    else
    {
        const KeyFrameData& previous = keyframes_.back();
        addOdomFactor(previous, keyframe);
        const gtsam::Symbol previous_symbol('x', previous.id);
        if(optimized_estimates_.exists(previous_symbol))
        {
            const gtsam::Pose3 odom_delta = toPose3(previous.odom_pose_lidar).between(current_pose);
            current_initial_pose = optimized_estimates_.at<gtsam::Pose3>(previous_symbol).compose(odom_delta);
        }
    }
    const auto& gravity = keyframe.gravity;
    pgo::GravityModelConfig grav_cfg;
    grav_cfg.mode = config_.enable_gravity_factors
                        ? pgo::parseGravityModelMode(config_.gravity_model_mode)
                        : pgo::GravityModelMode::Off;
    grav_cfg.g_norm = G_m_s2;
    grav_cfg.base_sigma_deg = config_.gravity_factor_sigma_deg;
    grav_cfg.max_imu_age = config_.gravity_max_imu_age;
    grav_cfg.legacy_max_acc_err = config_.gravity_max_acc_norm_error;
    grav_cfg.legacy_max_acc_std = config_.gravity_max_acc_std;
    grav_cfg.legacy_max_gyr_norm = config_.gravity_max_gyr_norm;
    grav_cfg.static_max_acc_err = config_.gravity_static_max_acc_err;
    grav_cfg.static_max_acc_std = config_.gravity_static_max_acc_std;
    grav_cfg.static_max_gyr_norm = config_.gravity_static_max_gyr_norm;
    grav_cfg.static_max_speed_mps = config_.gravity_static_max_speed_mps;
    grav_cfg.static_max_lin_acc_mps2 = config_.gravity_static_max_lin_acc_mps2;
    grav_cfg.dynamic_max_comp_norm_err = config_.gravity_dynamic_max_comp_norm_err;
    grav_cfg.dynamic_max_acc_std = config_.gravity_dynamic_max_acc_std;
    grav_cfg.dynamic_max_gyr_norm = config_.gravity_dynamic_max_gyr_norm;
    grav_cfg.dynamic_max_lin_acc_mps2 = config_.gravity_dynamic_max_lin_acc_mps2;
    grav_cfg.dynamic_cosource_scale = config_.gravity_dynamic_cosource_scale;
    grav_cfg.dynamic_min_sigma_deg = config_.gravity_dynamic_min_sigma_deg;
    pgo::GravityObservation gravity_eval_obs = gravity;
    if(config_.gravity_bias_decouple_en && gravity.raw_acc_valid)
    {
        gravity_eval_obs.acceleration_lidar = gravity.raw_acceleration_lidar;
        gravity_eval_obs.acc_norm_mean = gravity.raw_acceleration_lidar.norm();
    }
    const pgo::GravityEvaluation grav_eval =
        pgo::evaluateGravityObservation(gravity_eval_obs, keyframe.stamp, keyframe.frontend_frame_id, grav_cfg);
    const bool valid_gravity = grav_eval.valid_for_factor;
    bool inserted_gravity = false;
    double gravity_sigma_used = config_.gravity_factor_sigma_deg / degen::kRad2Deg;
    double gravity_mu_att = std::numeric_limits<double>::quiet_NaN();
    double gravity_arb_u_used = 0.0;
    int gravity_struct_tracks_log = 0;
    double gravity_struct_norm_res_log = std::numeric_limits<double>::quiet_NaN();
    bool gravity_arb_capped_log = false;
    double plane_arb_sigma_scale = 1.0;
    double gravity_r_g_log = std::numeric_limits<double>::quiet_NaN();
    double gravity_r_p_log = std::numeric_limits<double>::quiet_NaN();
    double gravity_bridge_norm_res_log = std::numeric_limits<double>::quiet_NaN();
    double gravity_chain_span_log = 0.0;
    bool gravity_just_initialized = false;
    if(!gravity_reference_initialized_ && grav_eval.valid_for_init)
    {
        const Eigen::Vector3d meas_down_map = (current_initial_pose.rotation().rotate(
            gtsam::Unit3(grav_eval.meas_down_lidar))).unitVector();
        const Eigen::Vector3d meas_down_body = grav_eval.meas_down_lidar.normalized();
        const int consensus_n = std::max(1, config_.gravity_consensus_frames);
        if(consensus_n <= 1)
        {
            gravity_init_R_wl_ = current_initial_pose.rotation().matrix();
            gravity_init_arc_len_m_ = arc_len_m_;
            gravity_nominal_down_lidar_ = meas_down_body;
            gravity_body_basis_ = pgo::buildPerpBasis(gravity_nominal_down_lidar_);
            gravity_world_basis_ = gravity_init_R_wl_ * gravity_body_basis_;
            if(config_.gravity_bias_decouple_en)
            {
                gravity_reference_map_ =
                    gtsam::Unit3((gravity_init_R_wl_ * gravity_nominal_down_lidar_).normalized());
            }
            else
            {
                gravity_reference_map_ = gtsam::Unit3(meas_down_map);
            }
            gravity_reference_initialized_ = true;
            gravity_just_initialized = true;
        }
        else
        {
            gravity_consensus_buffer_.push_back(meas_down_map);
            gravity_body_consensus_buffer_.push_back(meas_down_body);
            if(static_cast<int>(gravity_consensus_buffer_.size()) > consensus_n)
            {
                gravity_consensus_buffer_.erase(gravity_consensus_buffer_.begin());
                gravity_body_consensus_buffer_.erase(gravity_body_consensus_buffer_.begin());
            }
            if(static_cast<int>(gravity_consensus_buffer_.size()) == consensus_n)
            {
                double max_spread_deg = 0.0;
                Eigen::Vector3d sum = Eigen::Vector3d::Zero();
                Eigen::Vector3d sum_body = Eigen::Vector3d::Zero();
                for(std::size_t a = 0; a < gravity_consensus_buffer_.size(); ++a)
                {
                    sum += gravity_consensus_buffer_[a];
                    sum_body += gravity_body_consensus_buffer_[a];
                    for(std::size_t b = a + 1; b < gravity_consensus_buffer_.size(); ++b)
                    {
                        const double dot = std::clamp(gravity_consensus_buffer_[a].dot(gravity_consensus_buffer_[b]), -1.0, 1.0);
                        max_spread_deg = std::max(max_spread_deg, std::acos(dot) * degen::kRad2Deg);
                    }
                }
                if(max_spread_deg <= config_.gravity_consensus_max_spread_deg &&
                   sum.norm() > 1e-6 && sum_body.norm() > 1e-6)
                {
                    gravity_init_R_wl_ = current_initial_pose.rotation().matrix();
                    gravity_init_arc_len_m_ = arc_len_m_;
                    gravity_nominal_down_lidar_ = sum_body.normalized();
                    gravity_body_basis_ = pgo::buildPerpBasis(gravity_nominal_down_lidar_);
                    gravity_world_basis_ = gravity_init_R_wl_ * gravity_body_basis_;
                    if(config_.gravity_bias_decouple_en)
                    {
                        gravity_reference_map_ =
                            gtsam::Unit3((gravity_init_R_wl_ * gravity_nominal_down_lidar_).normalized());
                    }
                    else
                    {
                        gravity_reference_map_ = gtsam::Unit3(sum.normalized());
                    }
                    gravity_reference_initialized_ = true;
                    gravity_just_initialized = true;
                    gravity_consensus_buffer_.clear();
                    gravity_body_consensus_buffer_.clear();
                    gravity_drift_streak_ = 0;
                    gravity_drift_active_ = false;
                    gravity_drift_latch_kfs_ = 0;
                    last_valid_gravity_stamp_ = -1.0;
                    gravity_drift_latch_start_stamp_ = -1.0;
                    struct_consistent_streak_ = 0;
                    gravity_att_res_ema_deg_ = 0.0;
                    gravity_drift_score_ = 0.0;
                }
            }
        }
    }
    if(gravity_reference_initialized_ && last_valid_gravity_stamp_ > 0.0)
    {
        const double dt_since_valid = std::max(0.0, keyframe.stamp - last_valid_gravity_stamp_);
        if(!valid_gravity)
        {
            const double tau = std::max(0.1, config_.gravity_arb_ema_tau_sec);
            gravity_att_res_ema_deg_ *= std::exp(-dt_since_valid / tau);
            if(dt_since_valid > config_.gravity_arb_max_gap_sec)
            {
                gravity_drift_streak_ = 0;
            }
            if(gravity_drift_active_ && gravity_drift_latch_start_stamp_ > 0.0 &&
               (keyframe.stamp - gravity_drift_latch_start_stamp_) > config_.gravity_arb_max_latch_sec)
            {
                gravity_drift_active_ = false;
                gravity_drift_latch_kfs_ = 0;
                gravity_drift_latch_start_stamp_ = -1.0;
                gravity_drift_score_ = 0.0;
            }
        }
    }
    if(valid_gravity && gravity_reference_initialized_)
    {
        const double dt_since_valid = (last_valid_gravity_stamp_ > 0.0)
            ? std::max(0.0, keyframe.stamp - last_valid_gravity_stamp_)
            : 0.0;
        const double ema_tau = std::max(0.1, config_.gravity_arb_ema_tau_sec);
        const Eigen::Vector3d meas_down_lidar = grav_eval.meas_down_lidar;
        const Eigen::Vector3d meas_down_map = (current_initial_pose.rotation().rotate(
            gtsam::Unit3(meas_down_lidar))).unitVector();
        const double att_res_deg = std::acos(
            std::clamp(meas_down_map.dot(gravity_reference_map_.unitVector()), -1.0, 1.0)) * degen::kRad2Deg;
        const bool att_consistent =
            !std::isfinite(config_.gravity_max_att_res_deg) ||
            config_.gravity_max_att_res_deg <= 0.0 ||
            att_res_deg <= config_.gravity_max_att_res_deg;
        if(config_.gravity_bias_decouple_en && att_consistent)
        {
            bool skip_decoupled = gravity_just_initialized;
            double mu_att_dec = -1.0;
            if(config_.enable_mu_gravity_gating && keyframe.geometry.mu_valid &&
               pgo::isRotation(keyframe.imu_T_lidar.linear()))
            {
                const Eigen::Vector3d acc_dir_imu =
                    keyframe.imu_T_lidar.linear() * meas_down_lidar;
                const double mu_rp =
                    pgo::computeAttitudeSubspaceMinMu(keyframe.geometry, acc_dir_imu);
                const Eigen::Matrix3d world_R_imu =
                    current_initial_pose.rotation().matrix() *
                    keyframe.imu_T_lidar.linear().transpose();
                const Eigen::Vector3d g_pred_imu =
                    world_R_imu.transpose() * gravity_reference_map_.unitVector();
                const Eigen::Vector3d axis_imu = g_pred_imu.cross(acc_dir_imu);
                double mu_dir = -1.0;
                if(axis_imu.norm() > 1e-4)
                {
                    Eigen::Matrix<double, 6, 1> dir_vec = Eigen::Matrix<double, 6, 1>::Zero();
                    dir_vec.tail<3>() = axis_imu.normalized();
                    mu_dir = pgo::computeDirectionalMu(keyframe.geometry, dir_vec);
                }
                mu_att_dec = (mu_rp >= 0.0 && mu_dir >= 0.0)
                    ? std::min(mu_rp, mu_dir)
                    : std::max(mu_rp, mu_dir);
                if(mu_att_dec >= 0.0)
                {
                    gravity_mu_att = mu_att_dec;
                    if(config_.gravity_mu_hard_cutoff > 0.0 &&
                       mu_att_dec > config_.gravity_mu_hard_cutoff)
                    {
                        skip_decoupled = true;
                    }
                }
            }
            if(!skip_decoupled && !has_last_gravity_kf_ && config_.gravity_min_arc_gap_m > 0.0 &&
               (arc_len_m_ - gravity_init_arc_len_m_) < config_.gravity_min_arc_gap_m)
            {
                skip_decoupled = true;
            }
            if(!skip_decoupled && has_last_gravity_kf_)
            {
                const bool kf_gap_ok = config_.gravity_min_keyframe_gap <= 0 ||
                    (keyframe.id >= last_gravity_kf_id_ &&
                     static_cast<int>(keyframe.id - last_gravity_kf_id_) >= config_.gravity_min_keyframe_gap);
                const bool arc_gap_ok = config_.gravity_min_arc_gap_m <= 0.0 ||
                    (arc_len_m_ - last_gravity_arc_len_m_) >= config_.gravity_min_arc_gap_m;
                if(!kf_gap_ok || !arc_gap_ok)
                {
                    skip_decoupled = true;
                }
            }
            if(!skip_decoupled)
            {
                const double kDeg2RadLocal = M_PI / 180.0;
                const double dt_win = std::max(0.02, gravity.last_imu_stamp - gravity.first_imu_stamp);
                const double lin_acc_term = (gravity.kinematics_valid && gravity.lin_acc_world.allFinite())
                    ? (0.5 * gravity.lin_acc_world.norm() / G_m_s2)
                    : 0.0;
                const double sigma = std::clamp(
                    std::max(std::max(0.1, config_.gravity_decoupled_min_sigma_deg) * kDeg2RadLocal,
                             std::sqrt(std::pow(gravity.acc_norm_std / G_m_s2, 2.0) +
                                       std::pow(0.5 * gravity.gyr_norm_max * dt_win, 2.0) +
                                       lin_acc_term * lin_acc_term)),
                    0.1 * kDeg2RadLocal, 45.0 * kDeg2RadLocal);
                const double sigma_b0 = std::max(0.1, config_.gravity_bias_prior_sigma_deg) * kDeg2RadLocal;

                const Eigen::Vector3d g_ref_w = gravity_reference_map_.unitVector().normalized();
                const Eigen::Matrix<double, 3, 2> B_body =
                    gravity_body_basis_.isZero(1e-12) ? pgo::buildPerpBasis(gravity_nominal_down_lidar_) : gravity_body_basis_;
                const Eigen::Matrix<double, 3, 2> M_w =
                    gravity_world_basis_.isZero(1e-12) ? (gravity_init_R_wl_ * B_body) : gravity_world_basis_;

                const gtsam::Symbol g_sym('g', current_session_id_);
                gtsam::Vector2 b_hat = gtsam::Vector2::Zero();
                if(gravity_bias_node_inserted_ && optimized_estimates_.exists(g_sym))
                {
                    b_hat = optimized_estimates_.at<gtsam::Vector2>(g_sym);
                }
                const Eigen::Vector3d u_w = g_ref_w - M_w * b_hat;
                const double u_n = u_w.norm();
                const Eigen::Vector3d g_w_hat = (u_n > 1e-6) ? Eigen::Vector3d(u_w / u_n) : g_ref_w;
                const Eigen::Matrix3d R_wl_hat = current_initial_pose.rotation().matrix();
                const Eigen::Vector3d g_pred_l = R_wl_hat.transpose() * g_w_hat;

                if(u_n > 1e-6 && g_pred_l.dot(gravity_nominal_down_lidar_.normalized()) > 0.3)
                {
                    bool accept_decoupled = true;
                    const Eigen::Vector2d nu_g =
                        B_body.transpose() * (g_pred_l - meas_down_lidar) + b_hat;

                    Eigen::Matrix3d P_theta = Eigen::Matrix3d::Zero();
                    if(has_latest_marginal_cov_ && !odom_edges_.empty())
                    {
                        const auto& last_edge = odom_edges_.back();
                        const pgo::Matrix6 Ad_inv = pgo::se3AdjointRight(toIsometry(last_edge.meas_rel).inverse());
                        const pgo::Matrix6 P_prior =
                            Ad_inv * latest_marginal_cov_ * Ad_inv.transpose() + last_edge.cov;
                        P_theta = 0.5 * (P_prior.topLeftCorner<3, 3>() + P_prior.topLeftCorner<3, 3>().transpose());
                    }

                    Eigen::Matrix2d P_bb = (sigma_b0 * sigma_b0) * Eigen::Matrix2d::Identity();
                    if(gravity_bias_node_inserted_ && isam_.valueExists(g_sym))
                    {
                        try
                        {
                            const gtsam::Matrix m_bb = isam_.marginalCovariance(g_sym);
                            if(m_bb.rows() == 2 && m_bb.cols() == 2 && m_bb.allFinite())
                            {
                                P_bb = 0.5 * (m_bb + m_bb.transpose());
                            }
                        }
                        catch(const std::exception&)
                        {
                        }
                    }

                    const Eigen::Matrix<double, 2, 3> H1_rot =
                        B_body.transpose() * pgo::skew(g_pred_l);
                    const Eigen::Matrix<double, 3, 2> J_gw =
                        -((Eigen::Matrix3d::Identity() - g_w_hat * g_w_hat.transpose()) * M_w) / u_n;
                    const Eigen::Matrix2d H2 =
                        B_body.transpose() * R_wl_hat.transpose() * J_gw + Eigen::Matrix2d::Identity();

                    const Eigen::Matrix2d S_g =
                        H1_rot * P_theta * H1_rot.transpose() +
                        H2 * P_bb * H2.transpose() +
                        (sigma * sigma) * Eigen::Matrix2d::Identity();
                    const double gamma_g = pgo::computeInnovationNis<2>(nu_g, S_g);
                    if(std::isfinite(gamma_g))
                    {
                        pre_nis_grav_.push_back({gamma_g, 2});
                        if(config_.gravity_decoupled_chi2_gate > 0.0 &&
                           gamma_g > config_.gravity_decoupled_chi2_gate)
                        {
                            accept_decoupled = false;
                        }
                    }

                    if(accept_decoupled)
                    {
                        if(!gravity_bias_node_inserted_)
                        {
                            if(!initial_estimates_.exists(g_sym) && !optimized_estimates_.exists(g_sym))
                            {
                                initial_estimates_.insert<gtsam::Vector2>(g_sym, gtsam::Vector2::Zero());
                            }
                            graph_.add(gtsam::PriorFactor<gtsam::Vector2>(
                                g_sym, gtsam::Vector2(gtsam::Vector2::Zero()),
                                gtsam::noiseModel::Isotropic::Sigma(2, sigma_b0)));
                            gravity_bias_node_inserted_ = true;
                        }
                        gravity_sigma_used = sigma;
                        gtsam::SharedNoiseModel grav_noise =
                            gtsam::noiseModel::Isotropic::Sigma(2, sigma);
                        grav_noise = gtsam::noiseModel::Robust::Create(
                            gtsam::noiseModel::mEstimator::Huber::Create(1.345), grav_noise);
                        graph_.add(pgo::BiasDecoupledGravityFactor(
                            current_symbol, g_sym, g_ref_w, M_w, meas_down_lidar, B_body, grav_noise));
                        inserted_gravity = true;
                        has_last_gravity_kf_ = true;
                        last_gravity_kf_id_ = keyframe.id;
                        last_gravity_arc_len_m_ = arc_len_m_;
                        last_valid_gravity_stamp_ = keyframe.stamp;
                        ++active_gravity_count_;
                        ++non_odom_interventions_;
                    }
                }
            }
        }
        else if(att_consistent)
        {
            const double sigma_0 = grav_eval.obs_sigma_rad;
            double sigma = sigma_0;
            bool skip_by_mu = false;
            if(config_.enable_mu_gravity_gating && keyframe.geometry.mu_valid &&
               pgo::isRotation(keyframe.imu_T_lidar.linear()))
            {
                const Eigen::Vector3d acc_dir_imu =
                    keyframe.imu_T_lidar.linear() * meas_down_lidar;
                const double mu_rp =
                    pgo::computeAttitudeSubspaceMinMu(keyframe.geometry, acc_dir_imu);
                const Eigen::Matrix3d world_R_imu =
                    current_initial_pose.rotation().matrix() *
                    keyframe.imu_T_lidar.linear().transpose();
                const Eigen::Vector3d g_pred_imu =
                    world_R_imu.transpose() * gravity_reference_map_.unitVector();
                const Eigen::Vector3d axis_imu = g_pred_imu.cross(acc_dir_imu);
                double mu_dir = -1.0;
                if(axis_imu.norm() > 1e-4)
                {
                    Eigen::Matrix<double, 6, 1> dir_vec = Eigen::Matrix<double, 6, 1>::Zero();
                    dir_vec.tail<3>() = axis_imu.normalized();
                    mu_dir = pgo::computeDirectionalMu(keyframe.geometry, dir_vec);
                }
                double mu_att = -1.0;
                if(mu_rp >= 0.0 && mu_dir >= 0.0)
                    mu_att = std::min(mu_rp, mu_dir);
                else
                    mu_att = std::max(mu_rp, mu_dir);
                if(mu_att >= 0.0)
                {
                    gravity_mu_att = mu_att;
                    const double scale = std::sqrt(
                        1.0 + mu_att / std::max(1e-6, config_.gravity_mu_thresh));
                    const double mu_sigma = std::min(45.0 / degen::kRad2Deg, sigma_0 * scale);
                    const bool over_cutoff = (config_.gravity_mu_hard_cutoff > 0.0 &&
                                              mu_att > config_.gravity_mu_hard_cutoff);
                    // F02: True hard cutoff — never allow drift/arbitration override when LiDAR
                    // attitude observability already exceeds gravity_mu_hard_cutoff.
                    if(over_cutoff)
                    {
                        skip_by_mu = true;
                        gravity_arb_u_used = 0.0;
                        gravity_drift_score_ = 0.0;
                        if(last_valid_gravity_stamp_ > 0.0)
                        {
                            gravity_att_res_ema_deg_ *= std::exp(-dt_since_valid / ema_tau);
                            if(dt_since_valid > config_.gravity_arb_max_gap_sec)
                            {
                                gravity_drift_streak_ = 0;
                            }
                        }
                        if(gravity_drift_active_ && gravity_drift_latch_start_stamp_ > 0.0 &&
                           (keyframe.stamp - gravity_drift_latch_start_stamp_) > config_.gravity_arb_max_latch_sec)
                        {
                            gravity_drift_active_ = false;
                            gravity_drift_latch_kfs_ = 0;
                            gravity_drift_latch_start_stamp_ = -1.0;
                        }
                    }
                    else if(config_.enable_prior_arbitration)
                    {
                        if(last_valid_gravity_stamp_ > 0.0 && dt_since_valid > config_.gravity_arb_max_gap_sec)
                        {
                            gravity_drift_streak_ = 0;
                            gravity_att_res_ema_deg_ *= std::exp(-dt_since_valid / ema_tau);
                        }
                        const double alpha = (last_valid_gravity_stamp_ > 0.0)
                            ? std::clamp(1.0 - std::exp(-dt_since_valid / ema_tau), 0.05, 1.0)
                            : std::clamp(config_.gravity_arb_ema_alpha, 0.05, 1.0);
                        gravity_att_res_ema_deg_ =
                            alpha * att_res_deg + (1.0 - alpha) * gravity_att_res_ema_deg_;
                        last_valid_gravity_stamp_ = keyframe.stamp;
                        const double lo = std::max(0.0, config_.gravity_arb_deadzone_lo_deg);
                        const double hi = std::max(lo + 0.1, config_.gravity_arb_deadzone_hi_deg);
                        const int confirm_n = std::max(2, config_.gravity_drift_confirm_frames);

                        if(gravity_att_res_ema_deg_ > lo)
                        {
                            ++gravity_drift_streak_;
                        }
                        else
                        {
                            gravity_drift_streak_ = 0;
                            if(gravity_att_res_ema_deg_ <= 0.5 * lo)
                            {
                                gravity_drift_active_ = false;
                                gravity_drift_latch_kfs_ = 0;
                                gravity_drift_latch_start_stamp_ = -1.0;
                            }
                        }

                        const auto struct_sup = structural_priors_.currentRollPitchSupport(keyframe.id);
                        gravity_struct_tracks_log = struct_sup.initialized_tracks;
                        gravity_chain_span_log = struct_sup.mean_chain_span_m;
                        if(struct_sup.has_residual_stats)
                            gravity_struct_norm_res_log = struct_sup.median_plane_norm_res;
                        if(struct_sup.has_bridge_stats)
                            gravity_bridge_norm_res_log = struct_sup.median_bridge_norm_res;

                        const double eff_res = gravity_att_res_ema_deg_;
                        const double strong_ratio = std::max(1.0, config_.gravity_arbitration_strong_drift_ratio);
                        const double strong_drift_deg = strong_ratio * lo;

                        const bool bridge_ok = !struct_sup.has_bridge_stats ||
                            (struct_sup.median_bridge_norm_res <= config_.gravity_arb_max_bridge_norm_res);
                        const bool frame_struct_consistent =
                            struct_sup.has_residual_stats &&
                            (struct_sup.initialized_tracks >= std::max(1, config_.gravity_arbitration_min_plane_tracks)) &&
                            (struct_sup.mean_chain_span_m >= std::max(0.0, config_.gravity_arb_min_chain_span_m)) &&
                            (struct_sup.median_plane_norm_res <= config_.gravity_arb_max_struct_norm_res) &&
                            bridge_ok &&
                            (struct_sup.grav_inconsistent_ratio <= 0.25);
                        struct_consistent_streak_ = frame_struct_consistent ? (struct_consistent_streak_ + 1) : 0;
                        const bool strong_consistent_struct =
                            (struct_consistent_streak_ >= std::max(1, config_.gravity_arb_min_consistent_frames));

                        const bool recent_loop_active =
                            config_.enable_loop_factors && has_last_loop_kf_ &&
                            keyframe.id >= last_loop_kf_id_ &&
                            static_cast<int>(keyframe.id - last_loop_kf_id_) <= std::max(1, config_.gravity_arb_loop_window_kfs);

                        const bool allow_full_override =
                            !strong_consistent_struct ||
                            (eff_res >= strong_drift_deg) ||
                            recent_loop_active;
                        const double s_scale = std::max(1.0, config_.gravity_arbitration_struct_sigma_scale);
                        const double u_struct_cap = 1.0 / (s_scale * s_scale);

                        if(gravity_drift_active_)
                        {
                            ++gravity_drift_latch_kfs_;
                            const bool latch_time_expired =
                                (gravity_drift_latch_start_stamp_ > 0.0) &&
                                ((keyframe.stamp - gravity_drift_latch_start_stamp_) > config_.gravity_arb_max_latch_sec);
                            if(latch_time_expired ||
                               (config_.gravity_arb_max_latch_kfs > 0 &&
                                gravity_drift_latch_kfs_ > config_.gravity_arb_max_latch_kfs &&
                                eff_res <= hi))
                            {
                                gravity_drift_active_ = false;
                                gravity_drift_latch_kfs_ = 0;
                                gravity_drift_latch_start_stamp_ = -1.0;
                            }
                        }

                        double arb_u = 0.0;
                        if(gravity_drift_active_)
                        {
                            arb_u = 1.0;
                        }
                        else if(gravity_drift_streak_ >= 2)
                        {
                            const double streak_ramp = std::min(
                                1.0, static_cast<double>(gravity_drift_streak_ - 1) /
                                         static_cast<double>(confirm_n - 1));
                            const double t = std::clamp((eff_res - lo) / (hi - lo), 0.0, 1.0);
                            const double u_res = t * t * (3.0 - 2.0 * t);
                            arb_u = streak_ramp * u_res;
                            if(config_.enable_legacy_u_struct_cap && !allow_full_override && arb_u > u_struct_cap)
                            {
                                arb_u = u_struct_cap;
                                gravity_arb_capped_log = true;
                            }
                            else if(allow_full_override &&
                                    (gravity_drift_streak_ >= confirm_n || arb_u >= 0.5))
                            {
                                gravity_drift_active_ = true;
                                gravity_drift_latch_kfs_ = 1;
                                gravity_drift_latch_start_stamp_ = keyframe.stamp;
                            }
                        }
                        gravity_arb_u_used = arb_u;
                        gravity_drift_score_ = arb_u;

                        // Symmetric Direction 2: clean gravity downweights inconsistent/overridden planes
                        const double r_g = eff_res / std::max(0.5, sigma_0 * degen::kRad2Deg);
                        gravity_r_g_log = r_g;
                        if(struct_sup.has_residual_stats || struct_sup.has_bridge_stats)
                        {
                            gravity_r_p_log = struct_sup.combined_struct_norm_res;
                        }
                        if(config_.enable_bidirectional_plane_downweight)
                        {
                            double ratio_excess = 0.0;
                            if((struct_sup.has_residual_stats || struct_sup.has_bridge_stats) &&
                               struct_sup.combined_struct_norm_res > config_.gravity_arb_max_struct_norm_res)
                            {
                                const double ratio = struct_sup.combined_struct_norm_res / std::max(0.25, r_g);
                                ratio_excess = std::max(0.0, ratio - 1.0);
                            }
                            const double drift_excess = (allow_full_override && arb_u > 0.0) ? arb_u : 0.0;
                            const double gain = std::max(0.0, config_.plane_arb_gain);
                            const double max_s = std::max(1.0, config_.plane_arb_max_sigma_scale);
                            plane_arb_sigma_scale = std::min(
                                max_s,
                                std::sqrt(1.0 + gain * (ratio_excess * ratio_excess + drift_excess * drift_excess)));
                        }

                        const double info_mu = 1.0 / (mu_sigma * mu_sigma);
                        const double info_0 = 1.0 / (sigma_0 * sigma_0);
                        const double info_arb = (1.0 - arb_u) * info_mu + arb_u * info_0;
                        if(info_arb <= 0.0)
                        {
                            skip_by_mu = true;
                        }
                        else
                        {
                            sigma = std::min(45.0 / degen::kRad2Deg, 1.0 / std::sqrt(info_arb));
                        }
                    }
                    else
                    {
                        if(last_valid_gravity_stamp_ > 0.0 && dt_since_valid > config_.gravity_arb_max_gap_sec)
                        {
                            gravity_drift_streak_ = 0;
                        }
                        last_valid_gravity_stamp_ = keyframe.stamp;
                        const double deadzone =
                            (std::isfinite(config_.gravity_att_deadzone_deg) && config_.gravity_att_deadzone_deg > 0.0)
                                ? config_.gravity_att_deadzone_deg
                                : 0.0;
                        const int confirm_n = std::max(1, config_.gravity_drift_confirm_frames);
                        if(deadzone > 0.0)
                        {
                            if(att_res_deg > deadzone)
                            {
                                ++gravity_drift_streak_;
                                if(gravity_drift_streak_ >= confirm_n)
                                {
                                    gravity_drift_active_ = true;
                                    gravity_drift_latch_start_stamp_ = keyframe.stamp;
                                }
                            }
                            else
                            {
                                gravity_drift_streak_ = 0;
                                if(att_res_deg <= 0.5 * deadzone)
                                {
                                    gravity_drift_active_ = false;
                                    gravity_drift_latch_start_stamp_ = -1.0;
                                }
                            }
                        }
                        if(deadzone > 0.0 && gravity_drift_active_)
                        {
                            sigma = sigma_0;
                            gravity_arb_u_used = 1.0;
                        }
                        else
                        {
                            sigma = mu_sigma;
                        }
                        gravity_drift_score_ = gravity_drift_active_ ? 1.0 : 0.0;
                    }
                }
            }
            if(!skip_by_mu && has_last_gravity_kf_)
            {
                const bool kf_gap_ok = config_.gravity_min_keyframe_gap <= 0 ||
                    (keyframe.id >= last_gravity_kf_id_ &&
                     static_cast<int>(keyframe.id - last_gravity_kf_id_) >= config_.gravity_min_keyframe_gap);
                const bool arc_gap_ok = config_.gravity_min_arc_gap_m <= 0.0 ||
                    (arc_len_m_ - last_gravity_arc_len_m_) >= config_.gravity_min_arc_gap_m;
                if(!kf_gap_ok || !arc_gap_ok)
                {
                    skip_by_mu = true;
                }
            }
            if(!skip_by_mu)
            {
                gravity_sigma_used = sigma;
                const gtsam::Vector2 sigmas = gtsam::Vector2::Constant(sigma);
                gtsam::SharedNoiseModel grav_noise = gtsam::noiseModel::Diagonal::Sigmas(sigmas);
                if(config_.enable_prior_arbitration)
                {
                    const double k_base = std::max(0.5, config_.gravity_huber_k_base);
                    const double k_drift = std::max(k_base, config_.gravity_huber_k_drift);
                    const double huber_k = k_base + (k_drift - k_base) * std::clamp(gravity_arb_u_used, 0.0, 1.0);
                    grav_noise = gtsam::noiseModel::Robust::Create(
                        gtsam::noiseModel::mEstimator::Huber::Create(huber_k), grav_noise);
                }
                if(has_latest_marginal_cov_ && !odom_edges_.empty())
                {
                    const auto& last_edge = odom_edges_.back();
                    const pgo::Matrix6 Ad_inv = pgo::se3AdjointRight(toIsometry(last_edge.meas_rel).inverse());
                    const pgo::Matrix6 P_prior = Ad_inv * latest_marginal_cov_ * Ad_inv.transpose() + last_edge.cov;
                    const Eigen::Matrix3d P_theta = 0.5 * (P_prior.topLeftCorner<3, 3>() + P_prior.topLeftCorner<3, 3>().transpose());
                    const Eigen::Vector3d g_hat_L =
                        (current_initial_pose.rotation().matrix().transpose() * gravity_reference_map_.unitVector()).normalized();
                    const Eigen::Vector3d seed = std::abs(g_hat_L.x()) < 0.9 ? Eigen::Vector3d::UnitX() : Eigen::Vector3d::UnitY();
                    const Eigen::Vector3d b1 = g_hat_L.cross(seed).normalized();
                    const Eigen::Vector3d b2 = g_hat_L.cross(b1).normalized();
                    Eigen::Matrix<double, 3, 2> B;
                    B.col(0) = b1;
                    B.col(1) = b2;
                    const Eigen::Vector3d axis = g_hat_L.cross(meas_down_lidar);
                    const double theta = std::acos(std::clamp(g_hat_L.dot(meas_down_lidar), -1.0, 1.0));
                    const Eigen::Vector3d delta_rot_L =
                        (axis.norm() > 1e-9) ? Eigen::Vector3d(theta * axis.normalized()) : Eigen::Vector3d::Zero();
                    const Eigen::Vector2d nu_g = B.transpose() * delta_rot_L;
                    const Eigen::Matrix2d S_g =
                        B.transpose() * P_theta * B + (sigma * sigma) * Eigen::Matrix2d::Identity();
                    const double gamma_g = pgo::computeInnovationNis<2>(nu_g, S_g);
                    if(std::isfinite(gamma_g))
                        pre_nis_grav_.push_back({gamma_g, 2});
                }
                graph_.add(gtsam::Pose3AttitudeFactor(
                    current_symbol, gravity_reference_map_,
                    grav_noise,
                    gtsam::Unit3(meas_down_lidar)));
                inserted_gravity = true;
                has_last_gravity_kf_ = true;
                last_gravity_kf_id_ = keyframe.id;
                last_gravity_arc_len_m_ = arc_len_m_;
                ++active_gravity_count_;
                ++non_odom_interventions_;
            }
        }
    }
    if(gravity_log_.is_open())
    {
        const Eigen::Vector3d measured = grav_eval.valid_for_factor
            ? grav_eval.meas_down_lidar
            : (gravity.acceleration_lidar.norm() > 1e-6 && gravity.acceleration_lidar.allFinite()
                   ? Eigen::Vector3d(-gravity.acceleration_lidar.normalized())
                   : Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN()));
        const Eigen::Vector3d reference = gravity_reference_initialized_
            ? Eigen::Vector3d(gravity_reference_map_.unitVector())
            : Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
        gravity_log_ << graph_version_.load() + 1 << ',' << keyframe.id << ','
                     << keyframe.frontend_frame_id << ',' << keyframe.stamp << ','
                     << inserted_gravity << ',' << config_.enable_gravity_factors << ','
                     << gravity.valid << ',' << gravity.frame_id << ',' << gravity.stamp << ','
                     << gravity.samples << ',' << gravity.first_imu_stamp << ',' << gravity.last_imu_stamp
                     << ',' << gravity.acc_norm_mean << ',' << gravity.acc_norm_std << ',' << gravity.gyr_norm_max;
        for(int i = 0; i < 3; ++i) gravity_log_ << ',' << gravity.acceleration_lidar(i);
        for(int i = 0; i < 3; ++i) gravity_log_ << ',' << measured(i);
        for(int i = 0; i < 3; ++i) gravity_log_ << ',' << reference(i);
        const double speed_log = gravity.kinematics_valid
            ? gravity.speed_mps
            : std::numeric_limits<double>::quiet_NaN();
        const double lin_acc_norm_log = (gravity.kinematics_valid && gravity.lin_acc_world.allFinite())
            ? gravity.lin_acc_world.norm()
            : std::numeric_limits<double>::quiet_NaN();
        gravity_log_ << ',' << gravity_sigma_used << ','
                     << gravity_reference_initialized_ << ',' << gravity_mu_att << ','
                     << gravity_att_res_ema_deg_ << ',' << gravity_arb_u_used << ','
                     << gravity_struct_tracks_log << ',' << gravity_struct_norm_res_log << ','
                     << (gravity_arb_capped_log ? 1 : 0) << ','
                     << plane_arb_sigma_scale << ',' << gravity_r_g_log << ','
                     << gravity_r_p_log << ',' << gravity_bridge_norm_res_log << ','
                     << gravity_chain_span_log << ','
                     << static_cast<int>(grav_cfg.mode) << ','
                     << ((inserted_gravity && grav_eval.used_motion_compensation) ? 1 : 0) << ','
                     << speed_log << ',' << lin_acc_norm_log << '\n';
        diagnostic::check(gravity_log_, "gravity.csv");
    }
    initial_estimates_.insert(current_symbol, current_initial_pose);

    if(!keyframes_.empty())
    {
        arc_len_m_ += (keyframes_.back().odom_pose_lidar.translation() - keyframe.odom_pose_lidar.translation()).norm();
    }
    const Eigen::Isometry3d curr_world_T_lidar = toIsometry(current_initial_pose);
    Eigen::Vector3d gravity_down_lidar = Eigen::Vector3d::Zero();
    const Eigen::Vector3d* gravity_down_ptr = nullptr;
    if(gravity_reference_initialized_)
    {
        gravity_down_lidar =
            (curr_world_T_lidar.linear().transpose() * gravity_reference_map_.unitVector()).normalized();
        gravity_down_ptr = &gravity_down_lidar;
    }
    else if(valid_gravity)
    {
        gravity_down_lidar = grav_eval.meas_down_lidar;
        gravity_down_ptr = &gravity_down_lidar;
    }
    pgo::MeasuredGravityHint med_grav_hint;
    if(grav_cfg.mode != pgo::GravityModelMode::Off &&
       gravity.valid &&
       gravity.frame_id == keyframe.frontend_frame_id && gravity.samples >= 2 &&
       std::isfinite(config_.gravity_max_imu_age) && config_.gravity_max_imu_age > 0.0 &&
       std::isfinite(keyframe.stamp) && std::isfinite(gravity.stamp) &&
       std::abs(gravity.stamp - keyframe.stamp) < 1e-6 &&
       std::isfinite(gravity.first_imu_stamp) && std::isfinite(gravity.last_imu_stamp) &&
       gravity.first_imu_stamp <= gravity.last_imu_stamp &&
       gravity.last_imu_stamp - gravity.first_imu_stamp <= 0.5 &&
       gravity.last_imu_stamp <= keyframe.stamp + 1e-6 &&
       keyframe.stamp - gravity.last_imu_stamp <= config_.gravity_max_imu_age &&
       gravity.acceleration_lidar.allFinite() && gravity.acceleration_lidar.norm() > 1e-6 &&
       std::isfinite(gravity.acc_norm_mean) && std::isfinite(gravity.acc_norm_std) &&
       std::isfinite(gravity.gyr_norm_max) && gravity.acc_norm_std >= 0.0 && gravity.gyr_norm_max >= 0.0 &&
       std::isfinite(config_.plane_gravity_max_acc_err) && config_.plane_gravity_max_acc_err > 0.0 &&
       std::isfinite(config_.plane_gravity_max_acc_std) && config_.plane_gravity_max_acc_std > 0.0 &&
       std::isfinite(config_.plane_gravity_max_gyr_norm) && config_.plane_gravity_max_gyr_norm > 0.0)
    {
        const double acc_err_mean = std::abs(gravity.acc_norm_mean - G_m_s2);
        const double acc_err_vec = std::abs(gravity.acceleration_lidar.norm() - G_m_s2);
        const double acc_err = std::max(acc_err_mean, acc_err_vec);
        if(acc_err <= config_.plane_gravity_max_acc_err &&
           gravity.acc_norm_std <= config_.plane_gravity_max_acc_std &&
           gravity.gyr_norm_max <= config_.plane_gravity_max_gyr_norm)
        {
            med_grav_hint.valid = true;
            med_grav_hint.down_lidar = -gravity.acceleration_lidar.normalized();
            med_grav_hint.sigma_rad = std::asin(std::clamp(
                (acc_err + gravity.acc_norm_std + 0.5 * gravity.gyr_norm_max) / G_m_s2, 0.0, 0.5));
        }
    }
    const auto t_struct0 = std::chrono::steady_clock::now();
    const pgo::Matrix6* prior_pose_cov_ptr =
        has_latest_marginal_cov_ ? &latest_marginal_cov_ : nullptr;
    const pgo::StructuralStepReport struct_report = structural_priors_.processKeyframe(
        keyframe.id,
        arc_len_m_,
        curr_world_T_lidar,
        keyframe.cloud_lidar,
        keyframe.geometry,
        gravity_down_ptr,
        keyframe.quarantined,
        isam_,
        graph_,
        initial_estimates_,
        optimized_estimates_,
        &med_grav_hint,
        plane_arb_sigma_scale,
        &keyframe.odom_pose_lidar,
        prior_pose_cov_ptr);
    pgo_structural_ms_.push_back(std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_struct0).count());
    if(struct_report.plane_factors_added > 0 || struct_report.plane_bridges_added > 0 ||
       struct_report.cylinder_factors_added > 0)
    {
        ++non_odom_interventions_;
    }
    pending_remove_factor_indices_.insert(
        pending_remove_factor_indices_.end(),
        struct_report.remove_factor_indices.begin(),
        struct_report.remove_factor_indices.end());
    pending_smart_factor_slots_.insert(
        pending_smart_factor_slots_.end(),
        struct_report.pending_smart_factor_slots.begin(),
        struct_report.pending_smart_factor_slots.end());

    drainCompletedLoopBatches(nullptr);

    if(keyframe.action == pgo::KeyframeAction::InsertEntryAnchor)
    {
        has_active_entry_anchor_ = true;
        active_entry_anchor_id_ = keyframe.id;
    }

    if(config_.enable_entry_exit_bridge && config_.enable_loop_factors &&
       keyframe.action == pgo::KeyframeAction::InsertExitAnchor &&
       has_active_entry_anchor_ && !keyframe.quarantined)
    {
        for(std::size_t idx = 0; idx < keyframes_.size(); ++idx)
        {
            if(keyframes_[idx].id != active_entry_anchor_id_)
                continue;
            const gtsam::Symbol entry_sym('x', active_entry_anchor_id_);
            const Eigen::Isometry3d entry_pose_map = optimized_estimates_.exists(entry_sym)
                ? toIsometry(optimized_estimates_.at<gtsam::Pose3>(entry_sym))
                : (map_to_odom_ * keyframes_[idx].odom_pose_lidar);
            const Eigen::Isometry3d init_entry_from_exit =
                entry_pose_map.inverse() * (map_to_odom_ * keyframe.odom_pose_lidar);
            Eigen::Isometry3d measured_entry_from_exit = Eigen::Isometry3d::Identity();
            double bridge_fitness = 0.0;
            if(verifyRobustSubmapRegistration(
                   keyframe.cloud_lidar, keyframes_[idx].cloud_lidar,
                   init_entry_from_exit, measured_entry_from_exit, bridge_fitness))
            {
                const double sigma = std::max(0.05, std::sqrt(bridge_fitness));
                const gtsam::SharedNoiseModel gauss =
                    gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(sigma));
                const gtsam::SharedNoiseModel robust = gtsam::noiseModel::Robust::Create(
                    gtsam::noiseModel::mEstimator::Cauchy::Create(config_.takeover.cauchy_kernel_c),
                    gauss);
                graph_.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    entry_sym, current_symbol, toPose3(measured_entry_from_exit), robust));
                ++non_odom_interventions_;
                writeFactorDiagnostic("entry_exit_bridge", active_entry_anchor_id_, keyframe.id,
                                      measured_entry_from_exit, pgo::Matrix6::Identity() * sigma * sigma);
            }
            break;
        }
        has_active_entry_anchor_ = false;
    }

    if(config_.enable_covisibility_factors && !keyframe.quarantined &&
       keyframe.request_multi_frame_links && keyframes_.size() >= 2 &&
       keyframe.stamp - last_covisibility_stamp_ >= config_.covisibility_min_interval)
    {
        last_covisibility_stamp_ = keyframe.stamp;
        int attempts = 0;
        for(const std::size_t back_offset : {std::size_t{2}, std::size_t{3}})
        {
            if(attempts >= std::max(0, config_.covisibility_max_registrations))
            {
                break;
            }
            if(keyframes_.size() < back_offset)
                continue;
            const std::size_t target_idx = keyframes_.size() - back_offset;
            ++attempts;
            FL_DETAIL("GICP", "covisibility", "target=" << keyframes_[target_idx].id << " source=" << keyframe.id);
            LoopConstraint skip_constraint;
            if(verifyLoopByRegistration(keyframe, target_idx, skip_constraint))
            {
                const double sigma = std::max(0.05, std::sqrt(skip_constraint.fitness_score));
                gtsam::Vector6 sigmas = gtsam::Vector6::Constant(sigma);
                graph_.add(gtsam::BetweenFactor<gtsam::Pose3>(
                    gtsam::Symbol('x', skip_constraint.target_id),
                    current_symbol,
                    toPose3(skip_constraint.relative_pose),
                    gtsam::noiseModel::Diagonal::Sigmas(sigmas)));
                ++non_odom_interventions_;
                writeFactorDiagnostic("covis_skip", skip_constraint.target_id, keyframe.id,
                                      skip_constraint.relative_pose,
                                      pgo::Matrix6::Identity() * sigma * sigma);
            }
        }
    }

    stored_kf = keyframe;
    updateIsam();
    }
    catch(...)
    {
        next_keyframe_id_.store(saved_next_kf_id, std::memory_order_release);
        next_export_id_.store(saved_next_export_id, std::memory_order_release);
        arc_len_m_ = saved_arc_len_m;
        nav_augmented_ids_ = saved_nav_augmented_ids;
        gravity_reference_initialized_ = saved_grav_init;
        gravity_reference_map_ = saved_grav_ref;
        gravity_consensus_buffer_ = saved_grav_buf;
        gravity_bias_node_inserted_ = saved_grav_bias_inserted;
        gravity_nominal_down_lidar_ = saved_grav_nom_lidar;
        gravity_body_basis_ = saved_grav_body_basis;
        gravity_world_basis_ = saved_grav_world_basis;
        gravity_init_R_wl_ = saved_grav_init_R_wl;
        gravity_init_arc_len_m_ = saved_grav_init_arc_len_m;
        gravity_body_consensus_buffer_ = saved_grav_body_buf;
        gravity_drift_streak_ = saved_grav_drift_streak;
        gravity_drift_active_ = saved_grav_drift_active;
        gravity_drift_latch_kfs_ = saved_grav_drift_latch_kfs;
        last_valid_gravity_stamp_ = saved_last_valid_grav_stamp;
        gravity_drift_latch_start_stamp_ = saved_grav_latch_start_stamp;
        non_odom_interventions_ = saved_non_odom_interventions;
        active_gravity_count_ = saved_active_gravity_count;
        loop_rejected_risk_ = saved_loop_rejected_risk;
        loop_rolled_back_count_ = saved_loop_rolled_back;
        pending_loop_factor_slots_ = saved_pending_loop_slots;
        struct_consistent_streak_ = saved_struct_consistent_streak;
        has_last_loop_kf_ = saved_has_last_loop_kf;
        last_loop_kf_id_ = saved_last_loop_kf_id;
        has_last_gravity_kf_ = saved_has_last_gravity_kf;
        last_gravity_kf_id_ = saved_last_gravity_kf_id;
        last_gravity_arc_len_m_ = saved_last_gravity_arc_len_m;
        gravity_att_res_ema_deg_ = saved_grav_att_res_ema;
        gravity_drift_score_ = saved_grav_drift_score;
        structural_priors_ = saved_structural_priors;
        pending_remove_factor_indices_ = saved_pending_remove_indices;
        pending_smart_factor_slots_ = saved_pending_smart_slots;
        if(loop_constraints_.size() > saved_loop_count)
            loop_constraints_.resize(saved_loop_count);
        if(odom_edges_.size() > saved_odom_edges_size)
            odom_edges_.resize(saved_odom_edges_size);
        has_active_entry_anchor_ = saved_has_entry_anchor;
        active_entry_anchor_id_ = saved_entry_anchor_id;
        last_covisibility_stamp_ = saved_covis_stamp;
        graph_.resize(0);
        initial_estimates_.clear();
        throw;
    }
    const gtsam::Symbol current_symbol('x', stored_kf.id);
    if(keyframe_log_.is_open())
    {
        keyframe_log_ << graph_version_.load() + 1 << ',' << stored_kf.export_id << ','
                      << stored_kf.frontend_frame_id << ',' << stored_kf.stamp << ','
                      << (stored_kf.cloud_lidar ? stored_kf.cloud_lidar->size() : 0);
        diagnostic::pose(keyframe_log_, stored_kf.odom_pose_lidar);
        diagnostic::pose(keyframe_log_, stored_kf.imu_T_lidar);
        keyframe_log_ << ',' << stored_kf.interval.samples << ',' << stored_kf.interval.invalid_samples
                      << ',' << stored_kf.interval.start_stamp << ',' << stored_kf.interval.end_stamp
                      << ',' << stored_kf.interval.last_frame_id << ',' << stored_kf.session_id
                      << ',' << (stored_kf.starvation_imu_fallback ? 1 : 0)
                      << ',' << stored_kf.geometry.effective_points << '\n';
        diagnostic::check(keyframe_log_, "keyframes.csv");
    }
    if(stored_kf.quarantined && optimized_estimates_.exists(current_symbol))
    {
        const Eigen::Isometry3d opt_pose_map =
            toIsometry(optimized_estimates_.at<gtsam::Pose3>(current_symbol));
        const gtsam::Symbol curr_v('v', stored_kf.id);
        const Eigen::Vector3d opt_vel_map = optimized_estimates_.exists(curr_v)
            ? Eigen::Vector3d(optimized_estimates_.at<gtsam::Vector3>(curr_v))
            : Eigen::Vector3d(map_to_odom_.linear() * stored_kf.vel_odom);
        const Eigen::Vector3d grav_map = gravity_reference_initialized_
            ? Eigen::Vector3d(G_m_s2 * gravity_reference_map_.unitVector())
            : Eigen::Vector3d(map_to_odom_.linear() * stored_kf.gravity_odom);
        if(stored_kf.raw_scan.raw_cloud && !stored_kf.raw_scan.raw_cloud->empty())
        {
            Eigen::Vector3d imu_vel_map = opt_vel_map;
            if(!stored_kf.raw_imu_interval.empty())
            {
                const Eigen::Vector3d gyr_corr =
                    stored_kf.raw_imu_interval.back().gyr - stored_kf.safe_bg;
                const Eigen::Matrix3d R_wi_end =
                    opt_pose_map.linear() * stored_kf.imu_T_lidar.linear().transpose();
                imu_vel_map -= R_wi_end * gyr_corr.cross(stored_kf.imu_T_lidar.translation());
            }
            auto clean_cloud = pgo::deskewScanWithSafeBias(
                stored_kf.raw_scan, stored_kf.raw_imu_interval,
                opt_pose_map, imu_vel_map, grav_map, stored_kf.imu_T_lidar,
                stored_kf.safe_bg, stored_kf.safe_ba);
            if(config_.keyframe_voxel_leaf > 0.0 && !clean_cloud->empty())
            {
                clean_cloud = voxelSelect(clean_cloud, config_.keyframe_voxel_leaf);
            }
            stored_kf.cloud_lidar = clean_cloud;
        }
        stored_kf.raw_scan = pgo::RawScanEntry();
        stored_kf.raw_imu_interval.clear();
        in_blind_flight_ = true;
        latest_blind_pose_map_ = opt_pose_map;
        latest_blind_vel_map_ = opt_vel_map;
    }
    else
    {
        in_blind_flight_ = false;
        stored_kf.raw_scan = pgo::RawScanEntry();
        stored_kf.raw_imu_interval.clear();
        if((config_.enable_scan_context_loop || config_.takeover.enabled) &&
           !stored_kf.scan_context.valid && stored_kf.cloud_lidar && !stored_kf.cloud_lidar->empty())
        {
            const Eigen::Isometry3d pose_map = optimized_estimates_.exists(current_symbol)
                ? toIsometry(optimized_estimates_.at<gtsam::Pose3>(current_symbol))
                : (map_to_odom_ * stored_kf.odom_pose_lidar);
            const double yaw = std::atan2(pose_map.linear()(1, 0), pose_map.linear()(0, 0));
            const Eigen::Matrix3d R_rp =
                Eigen::AngleAxisd(-yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
                pose_map.linear();
            stored_kf.scan_context =
                pgo::extractScanContext<PointType>(stored_kf.cloud_lidar, R_rp);
        }
    }
    stored_kf.cumulative_arc_len_m = arc_len_m_;
    keyframes_.push_back(std::move(stored_kf));
    try
    {
        const gtsam::Matrix marginal = isam_.marginalCovariance(current_symbol);
        if(marginal.rows() == 6 && marginal.cols() == 6 && marginal.allFinite())
        {
            latest_marginal_cov_ = 0.5 * (marginal + marginal.transpose());
            has_latest_marginal_cov_ = true;
            if(in_blind_flight_)
            {
                const Eigen::Matrix3d R_ml = latest_blind_pose_map_.linear();
                blind_pos_cov_map_ =
                    R_ml * latest_marginal_cov_.bottomRightCorner<3, 3>() * R_ml.transpose();
                blind_pos_cov_map_ = (0.5 * (blind_pos_cov_map_ + blind_pos_cov_map_.transpose())).eval();
            }
        }
    }
    catch(const std::exception&)
    {
        has_latest_marginal_cov_ = false;
    }
    if(in_blind_flight_ && !keyframes_.empty())
    {
        attemptQuarantineExitRecovery(keyframes_.back(), current_symbol);
    }
    if(!in_blind_flight_ && !frontend_reset_pending_.load(std::memory_order_acquire) &&
       !archived_sessions_.empty() && !keyframes_.empty())
    {
        tryAutoCrossSessionLoop(keyframes_.size() - 1);
    }
    std::vector<std::size_t> candidate_indices;
    const bool loop_in_cooldown = config_.loop_cooldown_kfs > 0 && has_last_loop_kf_ &&
        !keyframes_.empty() && keyframes_.back().id >= last_loop_kf_id_ &&
        static_cast<int>(keyframes_.back().id - last_loop_kf_id_) < config_.loop_cooldown_kfs;
    if((config_.enable_loop_factors ||
        (config_.log_loop_candidates_when_disabled && loop_log_.is_open())) &&
       !loop_in_cooldown &&
       !in_blind_flight_ &&
       !frontend_reset_pending_.load(std::memory_order_acquire) &&
       !keyframes_.empty() && !keyframes_.back().quarantined &&
       keyframes_.size() > 1 &&
       config_.loop_candidate_num > 0 && config_.loop_search_radius > 0.0)
    {
        candidate_indices = detectLoopCandidates(keyframes_.back());
        if(!candidate_indices.empty())
        {
            enqueueLoopSearchJob(keyframes_.back(), candidate_indices);
        }
    }
    updateFidelityBypassState(non_odom_interventions_ > saved_non_odom_interventions);
    updateMapToOdomCorrection();
    ++graph_version_;
    publishReadState();
    writeOptimizationDiagnostics(candidate_indices.size());
    if(fastlio_log::keyframe_enabled.load() && !keyframes_.empty())
    {
        const auto& accepted = keyframes_.back();
        const char* action = "normal";
        switch(accepted.action)
        {
            case pgo::KeyframeAction::InsertHighLeverage: action = "high_leverage"; break;
            case pgo::KeyframeAction::InsertEntryAnchor: action = "entry_anchor"; break;
            case pgo::KeyframeAction::InsertExitAnchor: action = "exit_anchor"; break;
            default: break;
        }
        const double dt = keyframes_.size() > 1 ? accepted.stamp - keyframes_[keyframes_.size() - 2].stamp : 0.0;
        FL_INFO("KEYFRAME", "accepted", "session=" << current_session_id_ << " kf=" << accepted.id << " frame=" << accepted.frontend_frame_id << " action=" << (accepted.quarantined ? "quarantine" : action) << " nodes=" << keyframes_.size() << " points=" << (accepted.cloud_lidar ? accepted.cloud_lidar -> size() : 0) << " dt_s=" << dt << " stamp=" << accepted.stamp);
    }
    pgo_kf_total_ms_.push_back(std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_kf0).count());
    return true;
}

void PgoBackend::addOdomFactor(const KeyFrameData& previous,const KeyFrameData& current)
{
    const gtsam::Pose3 relative_pose = toPose3(previous.odom_pose_lidar).between(toPose3(current.odom_pose_lidar));
    const Eigen::Matrix3d world_R_imu = current.odom_pose_lidar.linear() *
                                      current.imu_T_lidar.linear().transpose();
    const char* noise_status = "unknown";
    const pgo::Matrix6 covariance = pgo::odomCovariance(
        current.interval, current.stamp, current.frontend_frame_id,
        world_R_imu, current.imu_T_lidar, config_.odom_covariance, &noise_status);
    const gtsam::SharedNoiseModel gauss_noise =
        gtsam::noiseModel::Gaussian::Covariance(covariance);
    const bool use_robust = config_.enable_robust_odom && (
        current.in_degenerate_regime || previous.in_degenerate_regime ||
        current.action == pgo::KeyframeAction::InsertExitAnchor ||
        previous.action == pgo::KeyframeAction::InsertEntryAnchor);
    const gtsam::SharedNoiseModel noise = use_robust
        ? gtsam::noiseModel::Robust::Create(
              gtsam::noiseModel::mEstimator::Cauchy::Create(config_.takeover.cauchy_kernel_c),
              gauss_noise)
        : gauss_noise;

    graph_.add(gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', previous.id), gtsam::Symbol('x', current.id), relative_pose, noise
    ));
    odom_edges_.push_back(OdomEdgeRecord{previous.id, current.id, relative_pose, covariance});
    writeFactorDiagnostic("odom", previous.id, current.id, toIsometry(relative_pose), covariance, noise_status);
}

PgoBackend::OdomNisSummary PgoBackend::computeOdomNisSummary(std::size_t window_size) const
{
    std::lock_guard<std::mutex> lock(graph_mutex_);
    return computeOdomNisSummaryLocked(window_size);
}

PgoBackend::OdomNisSummary PgoBackend::computeOdomNisSummaryLocked(std::size_t window_size) const
{
    OdomNisSummary out;
    if(odom_edges_.empty())
        return out;

    const std::size_t start_idx =
        (window_size > 0 && odom_edges_.size() > window_size)
            ? (odom_edges_.size() - window_size)
            : 0;
    std::vector<double> nis_vals;
    nis_vals.reserve(odom_edges_.size() - start_idx);
    constexpr double kChi2_6_99 = 16.811894;
    std::size_t in99_cnt = 0;
    double sum = 0.0;

    for(std::size_t idx = start_idx; idx < odom_edges_.size(); ++idx)
    {
        const auto& edge = odom_edges_[idx];
        const gtsam::Symbol s1('x', edge.prev_id);
        const gtsam::Symbol s2('x', edge.curr_id);
        if(!optimized_estimates_.exists(s1) || !optimized_estimates_.exists(s2))
            continue;
        const gtsam::Pose3 p1 = optimized_estimates_.at<gtsam::Pose3>(s1);
        const gtsam::Pose3 p2 = optimized_estimates_.at<gtsam::Pose3>(s2);
        const gtsam::Pose3 hx = p1.between(p2);
        const gtsam::Vector6 err = edge.meas_rel.localCoordinates(hx);
        pgo::Matrix6 cov = 0.5 * (edge.cov + edge.cov.transpose());
        cov.diagonal().array() += 1e-12;
        const Eigen::LDLT<pgo::Matrix6> ldlt(cov);
        if(ldlt.info() != Eigen::Success)
            continue;
        const double nis = err.dot(ldlt.solve(err));
        if(!std::isfinite(nis) || nis < 0.0)
            continue;
        nis_vals.push_back(nis);
        sum += nis;
        if(nis <= kChi2_6_99)
            ++in99_cnt;
    }

    if(nis_vals.empty())
        return out;
    std::sort(nis_vals.begin(), nis_vals.end());
    out.count = nis_vals.size();
    out.mean = sum / static_cast<double>(out.count);
    const double pos = 0.90 * static_cast<double>(out.count - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(out.count - 1, lo + 1);
    const double frac = pos - static_cast<double>(lo);
    out.p90 = nis_vals[lo] * (1.0 - frac) + nis_vals[hi] * frac;
    out.in99_ratio = static_cast<double>(in99_cnt) / static_cast<double>(out.count);
    return out;
}

struct PgoBackend::SourceRegCache
{
    double voxel_leaf = 0.0;
    pcl::PointCloud<PointType>::Ptr cloud_gicp;
    std::shared_ptr<small_gicp::PointCloud> native;
    std::shared_ptr<small_gicp::KdTree<small_gicp::PointCloud>> tree;
};

struct PgoBackend::TargetSubmapCache
{
    struct Key
    {
        std::size_t target_id = 0;
        std::uint64_t pose_hash = 0;
        std::int64_t leaf_um = 0;
        bool operator==(const Key& other) const
        {
            return target_id == other.target_id &&
                   pose_hash == other.pose_hash &&
                   leaf_um == other.leaf_um;
        }
    };
    struct KeyHash
    {
        std::size_t operator()(const Key& k) const noexcept
        {
            std::size_t h = std::hash<std::size_t>{}(k.target_id);
            h ^= std::hash<std::uint64_t>{}(k.pose_hash) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= std::hash<std::int64_t>{}(k.leaf_um) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    struct Entry
    {
        std::shared_ptr<small_gicp::PointCloud> native;
        std::shared_ptr<small_gicp::KdTree<small_gicp::PointCloud>> tree;
        std::size_t submap_points = 0;
        std::size_t target_points = 0;
        std::size_t approx_bytes = 0;
    };

    static constexpr std::size_t kMaxEntries = 32u;
    static constexpr std::size_t kMaxBytes = 128u * 1024u * 1024u; // 128 MiB cap
    static constexpr std::size_t kBytesPerPoint = 288u; // Vector4d points + normals + Matrix4d covs + KdTree
    std::size_t session_generation = 0;
    std::size_t total_bytes = 0u;
    std::list<std::pair<Key, Entry>> lru;
    std::unordered_map<Key, std::list<std::pair<Key, Entry>>::iterator, KeyHash> index;

    void resetForSession(std::size_t gen)
    {
        if(session_generation != gen)
        {
            lru.clear();
            index.clear();
            total_bytes = 0u;
            session_generation = gen;
        }
    }

    const Entry* find(const Key& key)
    {
        auto it = index.find(key);
        if(it == index.end())
            return nullptr;
        lru.splice(lru.begin(), lru, it->second);
        return &(it->second->second);
    }

    void put(const Key& key, Entry entry)
    {
        entry.approx_bytes = std::max<std::size_t>(4096u, entry.target_points * kBytesPerPoint);
        auto it = index.find(key);
        if(it != index.end())
        {
            total_bytes = (total_bytes >= it->second->second.approx_bytes)
                ? (total_bytes - it->second->second.approx_bytes) : 0u;
            it->second->second = std::move(entry);
            total_bytes += it->second->second.approx_bytes;
            lru.splice(lru.begin(), lru, it->second);
            return;
        }
        while(!lru.empty() && (lru.size() >= kMaxEntries || total_bytes + entry.approx_bytes > kMaxBytes))
        {
            const std::size_t evict_bytes = lru.back().second.approx_bytes;
            total_bytes = (total_bytes >= evict_bytes) ? (total_bytes - evict_bytes) : 0u;
            index.erase(lru.back().first);
            lru.pop_back();
        }
        total_bytes += entry.approx_bytes;
        lru.emplace_front(key, std::move(entry));
        index[key] = lru.begin();
    }
};

void PgoBackend::enqueueLoopSearchJob(const KeyFrameData& current_kf, std::vector<std::size_t> candidate_indices)
{
    LoopSearchJob job;
    job.session_generation = session_generation_.load(std::memory_order_acquire);
    job.map_to_odom = map_to_odom_;
    job.current.id = current_kf.id;
    job.current.session_id = current_kf.session_id;
    job.current.export_id = current_kf.export_id;
    job.current.stamp = current_kf.stamp;
    job.current.cumulative_arc_len_m = current_kf.cumulative_arc_len_m;
    job.current.frontend_frame_id = current_kf.frontend_frame_id;
    job.current.odom_pose_lidar = current_kf.odom_pose_lidar;
    job.current.imu_T_lidar = current_kf.imu_T_lidar;
    job.current.cloud_lidar = current_kf.cloud_lidar;

    // Sparse O(K * W) window packing: copy only the deduplicated submap slices needed by candidates.
    const std::size_t half_width = static_cast<std::size_t>(std::max(0, config_.loop_submap_half_width));
    const std::size_t total_kfs = keyframes_.size();
    std::vector<std::size_t> valid_candidates;
    valid_candidates.reserve(candidate_indices.size());
    std::vector<std::size_t> needed;
    needed.reserve(candidate_indices.size() * (2u * half_width + 1u));
    for(const std::size_t cand_idx : candidate_indices)
    {
        if(cand_idx >= total_kfs)
            continue;
        valid_candidates.push_back(cand_idx);
        const std::size_t begin = cand_idx > half_width ? (cand_idx - half_width) : 0u;
        const std::size_t end = std::min(total_kfs, cand_idx + half_width + 1u);
        for(std::size_t i = begin; i < end; ++i)
            needed.push_back(i);
    }
    std::sort(needed.begin(), needed.end());
    needed.erase(std::unique(needed.begin(), needed.end()), needed.end());

    job.frames.reserve(needed.size());
    for(const std::size_t kf_idx : needed)
    {
        const auto& kf = keyframes_[kf_idx];
        LoopFrameSnapshot snap;
        snap.id = kf.id;
        snap.stamp = kf.stamp;
        snap.cumulative_arc_len_m = kf.cumulative_arc_len_m;
        snap.odom_pose_lidar = kf.odom_pose_lidar;
        const gtsam::Symbol sym('x', kf.id);
        snap.map_pose_lidar = optimized_estimates_.exists(sym)
            ? toIsometry(optimized_estimates_.at<gtsam::Pose3>(sym))
            : (map_to_odom_ * kf.odom_pose_lidar);
        snap.cloud_lidar = kf.cloud_lidar;
        job.frames.push_back(std::move(snap));
    }

    job.candidate_windows.reserve(valid_candidates.size());
    job.candidate_indices.reserve(valid_candidates.size());
    for(const std::size_t cand_idx : valid_candidates)
    {
        const std::size_t orig_begin = cand_idx > half_width ? (cand_idx - half_width) : 0u;
        const std::size_t orig_end = std::min(total_kfs, cand_idx + half_width + 1u);
        const auto it_begin = std::lower_bound(needed.begin(), needed.end(), orig_begin);
        const std::size_t begin_local = static_cast<std::size_t>(std::distance(needed.begin(), it_begin));
        const std::size_t end_local = begin_local + (orig_end - orig_begin);
        const std::size_t target_local = begin_local + (cand_idx - orig_begin);
        job.candidate_windows.push_back(SparseCandidateWindow{target_local, begin_local, end_local});
        job.candidate_indices.push_back(target_local);
    }

    {
        std::lock_guard<std::mutex> lock(loop_mutex_);
        if(!config_.deterministic_loop_mode && !pending_loop_jobs_.empty())
        {
            pending_loop_jobs_.pop_front();
            dropped_loop_jobs_.fetch_add(1, std::memory_order_relaxed);
        }
        pending_loop_jobs_.push_back(std::move(job));
    }
    loop_cv_.notify_one();
}

void PgoBackend::loopWorkerLoop()
{
    TargetSubmapCache target_cache;
    while(true)
    {
        LoopSearchJob job;
        {
            std::unique_lock<std::mutex> lock(loop_mutex_);
            loop_cv_.wait(lock, [this]{ return !pending_loop_jobs_.empty() || !loop_running_.load(); });
            if(!loop_running_.load() && pending_loop_jobs_.empty())
                break;
            job = std::move(pending_loop_jobs_.front());
            pending_loop_jobs_.pop_front();
        }
        executeLoopSearchJob(std::move(job), &target_cache);
    }
}

void PgoBackend::executeLoopSearchJob(LoopSearchJob job, TargetSubmapCache* target_cache)
{
    {
        CompletedLoopBatch result;
        result.session_generation = job.session_generation;
        result.current = job.current;
        const auto t_loop0 = std::chrono::steady_clock::now();

        try
        {
            if(target_cache)
            {
                target_cache->resetForSession(job.session_generation);
            }
            const bool have_windows = !job.candidate_windows.empty();
            const std::size_t num_cands = have_windows ? job.candidate_windows.size() : job.candidate_indices.size();
            std::shared_ptr<SourceRegCache> source_cache;
            if(num_cands > 0u && job.current.cloud_lidar && !job.current.cloud_lidar->empty())
            {
                const double gicp_leaf = std::max(config_.gicp_voxel_leaf, config_.keyframe_voxel_leaf);
                auto cache = std::make_shared<SourceRegCache>();
                cache->voxel_leaf = gicp_leaf;
                cache->cloud_gicp = voxelSelect(job.current.cloud_lidar, gicp_leaf);
                if(cache->cloud_gicp && !cache->cloud_gicp->empty())
                {
                    cache->native = toSmallGicpCloud(*cache->cloud_gicp);
                    cache->tree = std::make_shared<small_gicp::KdTree<small_gicp::PointCloud>>(
                        cache->native, small_gicp::KdTreeBuilderOMP(2));
                    small_gicp::estimate_covariances_omp(*cache->native, *cache->tree, 20, 2);
                    source_cache = std::move(cache);
                }
            }

            for(std::size_t ci = 0; ci < num_cands; ++ci)
            {
                const std::size_t candidate_index = have_windows
                    ? job.candidate_windows[ci].target_local_idx
                    : job.candidate_indices[ci];
                const std::size_t w_begin = have_windows ? job.candidate_windows[ci].begin_local : 0u;
                const std::size_t w_end = have_windows ? job.candidate_windows[ci].end_local : 0u;
                LoopConstraint candidate_constraint;
                const bool verified = verifyLoopInFrames(
                    job.current, job.frames, job.map_to_odom,
                    candidate_index, candidate_constraint, source_cache.get(),
                    w_begin, w_end, target_cache);
                if(loop_log_enabled_.load(std::memory_order_acquire))
                {
                    result.attempted_loops.push_back(candidate_constraint);
                }
                if(!verified)
                    continue;
                if(!result.has_verified_loop ||
                   candidate_constraint.fitness_score < result.best_constraint.fitness_score)
                {
                    result.best_constraint = candidate_constraint;
                    result.has_verified_loop = true;
                }
            }
        }
        catch(const std::exception& error)
        {
            FL_WARN("LOOP", "async_error", "frame=" << job.current.frontend_frame_id << " reason=" << error.what());
        }

        const double loop_dt_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_loop0).count();
        {
            std::lock_guard<std::mutex> lock(loop_mutex_);
            loop_job_ms_.push_back(loop_dt_ms);
            if((!result.attempted_loops.empty() || result.has_verified_loop) &&
               result.session_generation == session_generation_.load(std::memory_order_acquire))
            {
                completed_loop_batches_.push_back(std::move(result));
            }
        }
    }
}

void PgoBackend::applyLoopConstraintForTest(const KeyFrameData& current_kf, const LoopConstraint& loop_constraint)
{
    std::lock_guard<std::mutex> lock(graph_mutex_);
    const std::size_t prev_interventions = non_odom_interventions_;
    applyVerifiedLoopConstraint(current_kf, loop_constraint);
    updateIsam();
    updateFidelityBypassState(non_odom_interventions_ > prev_interventions);
    updateMapToOdomCorrection();
    ++graph_version_;
    publishReadState();
}

void PgoBackend::applyVerifiedLoopConstraint(const KeyFrameData& current_kf, const LoopConstraint& verified_loop)
{
    LoopConstraint best_constraint = verified_loop;
    const gtsam::Symbol source_symbol('x', best_constraint.source_id);
    const gtsam::Symbol target_symbol('x', best_constraint.target_id);
    const bool source_exists =
        optimized_estimates_.exists(source_symbol) || initial_estimates_.exists(source_symbol);
    const bool target_exists =
        optimized_estimates_.exists(target_symbol) || initial_estimates_.exists(target_symbol);
    if(!source_exists || !target_exists)
        return;

    bool accept_loop = true;
    bool has_valid_loop_nis = false;
    pgo::Matrix6 loop_cov = pgo::Matrix6::Identity();
    const double iso_sigma = std::max(0.1, std::sqrt(best_constraint.fitness_score));
    loop_cov.diagonal().setConstant(iso_sigma * iso_sigma);

    if(config_.enable_mu_loop_covariance && best_constraint.hessian_valid)
    {
        if(config_.enable_adjoint_loop_covariance)
        {
            std::vector<Eigen::Isometry3d> step_deltas;
            std::vector<pgo::Matrix6> step_covs;
            std::vector<pgo::CorrelatedOdomSummary> step_summaries;
            bool found_target = false;
            Eigen::Isometry3d prev_odom = Eigen::Isometry3d::Identity();
            for(const auto& kf : keyframes_)
            {
                if(kf.id == best_constraint.target_id)
                {
                    found_target = true;
                    prev_odom = kf.odom_pose_lidar;
                    continue;
                }
                if(!found_target)
                    continue;
                if(kf.id > best_constraint.source_id)
                    break;
                const Eigen::Isometry3d delta_T = prev_odom.inverse() * kf.odom_pose_lidar;
                prev_odom = kf.odom_pose_lidar;
                const Eigen::Matrix3d w_R_i =
                    kf.odom_pose_lidar.linear() * kf.imu_T_lidar.linear().transpose();
                step_deltas.push_back(delta_T);
                step_covs.push_back(pgo::odomCovariance(
                    kf.interval, kf.stamp, kf.frontend_frame_id,
                    w_R_i, kf.imu_T_lidar, config_.odom_covariance));
                step_summaries.push_back(kf.interval.corr_summary);
            }
            pgo::Matrix6 path_cov = config_.use_correlated_chain_cov
                ? pgo::propagateCorrelatedChainCovariance(step_deltas, step_covs, step_summaries)
                : pgo::propagateChainCovariance(step_deltas, step_covs);
            path_cov = (0.5 * (path_cov + path_cov.transpose())).eval();
            path_cov.diagonal().array() += 1e-9;

            pgo::LoopCovarianceConfig lcfg;
            lcfg.sigma_min = config_.loop_sigma_min;
            lcfg.sigma_max = config_.loop_sigma_max;
            lcfg.rot_sigma_max = config_.loop_rot_sigma_max;
            lcfg.cosource_sigma_scale = config_.loop_cosource_sigma_scale;
            lcfg.fitness_var_divisor =
                (config_.loop_use_macro_patch_divisor && best_constraint.macro_patch_count > 0)
                    ? static_cast<double>(best_constraint.macro_patch_count)
                    : config_.loop_fitness_var_divisor;
            best_constraint.macro_patch_divisor_used = lcfg.fitness_var_divisor;
            const pgo::LoopCovarianceResult loop_res = pgo::computeNormalizedLoopCovariance(
                best_constraint.hessian, best_constraint.char_length_m,
                best_constraint.fitness_score, lcfg);
            best_constraint.norm_eig_ratio = loop_res.min_eig_ratio;

            if(!loop_res.valid)
            {
                accept_loop = false;
                ++loop_rejected_degenerate_;
                FL_WARN("LOOP", "rejected", "target=" << best_constraint.target_id
                                << " source=" << best_constraint.source_id
                                << " reason=invalid_loop_covariance");
            }
            else if(config_.loop_min_norm_eig_ratio > 0.0 &&
                    loop_res.min_eig_ratio < config_.loop_min_norm_eig_ratio)
            {
                accept_loop = false;
                ++loop_rejected_degenerate_;
                FL_WARN("LOOP", "rejected", "target=" << best_constraint.target_id
                                << " source=" << best_constraint.source_id
                                << " reason=degenerate_loop_hessian ratio=" << loop_res.min_eig_ratio);
            }
            else
            {
                loop_cov = loop_res.covariance;
                const gtsam::Pose3 T_target = optimized_estimates_.exists(target_symbol)
                    ? optimized_estimates_.at<gtsam::Pose3>(target_symbol)
                    : initial_estimates_.at<gtsam::Pose3>(target_symbol);
                const gtsam::Pose3 T_source = optimized_estimates_.exists(source_symbol)
                    ? optimized_estimates_.at<gtsam::Pose3>(source_symbol)
                    : initial_estimates_.at<gtsam::Pose3>(source_symbol);
                const gtsam::Pose3 T_graph = T_target.between(T_source);
                const gtsam::Vector6 nu = T_graph.localCoordinates(toPose3(best_constraint.relative_pose));
                const pgo::LoopAdmissionMetrics adm = pgo::evaluateLoopAdmission(path_cov, loop_cov, nu);
                if(adm.valid)
                {
                    best_constraint.mu_loop_min = adm.mu_loop_min;
                    best_constraint.loop_info_gain = adm.info_gain;
                    best_constraint.loop_nis = adm.loop_nis;
                    if(std::isfinite(best_constraint.loop_nis) && best_constraint.loop_nis >= 0.0)
                    {
                        has_valid_loop_nis = true;
                        pre_nis_loop_all_.push_back({best_constraint.loop_nis, 6});
                    }
                    if(best_constraint.mu_loop_min < config_.loop_mu_min_thresh ||
                       (config_.loop_min_info_gain > 0.0 && best_constraint.loop_info_gain < config_.loop_min_info_gain))
                    {
                        accept_loop = false;
                        ++loop_rejected_low_mu_;
                        FL_WARN("LOOP", "rejected", "target=" << best_constraint.target_id
                                        << " source=" << best_constraint.source_id
                                        << " reason=low_mu_loop mu_loop_min=" << best_constraint.mu_loop_min
                                        << " info_gain=" << best_constraint.loop_info_gain);
                    }
                    else if(config_.loop_enable_consistency_gate &&
                            (!std::isfinite(best_constraint.loop_nis) || best_constraint.loop_nis > config_.loop_max_chi2))
                    {
                        accept_loop = false;
                        ++loop_rejected_consistency_;
                        FL_WARN("LOOP", "rejected", "target=" << best_constraint.target_id
                                        << " source=" << best_constraint.source_id
                                        << " reason=loop_nis_inconsistent nis=" << best_constraint.loop_nis);
                    }
                    else if(config_.risk_limited.enabled)
                    {
                        const pgo::Matrix6 B_loop = pgo::buildLoopBiasEllipsoid(
                            best_constraint.hessian,
                            best_constraint.char_length_m,
                            best_constraint.fitness_score,
                            best_constraint.inlier_ratio,
                            config_.gicp_voxel_leaf,
                            config_.risk_limited);
                        const pgo::RiskEvaluationResult risk_res = pgo::evaluateLoopRiskLimited(
                            path_cov, loop_cov, B_loop,
                            best_constraint.char_length_m, nullptr, config_.risk_limited);
                        if(!risk_res.valid || !risk_res.admitted)
                        {
                            accept_loop = false;
                            ++loop_rejected_risk_;
                            best_constraint.rejection_reason = risk_res.rejection_reason;
                            FL_WARN("LOOP", "rejected", "target=" << best_constraint.target_id
                                            << " source=" << best_constraint.source_id
                                            << " reason=risk_limited_mse detail=" << risk_res.rejection_reason
                                            << " min_margin=" << risk_res.min_active_mse_margin
                                            << " trace_gain=" << risk_res.normalized_trace_gain
                                            << " bias_pen=" << risk_res.max_bias_penalty);
                        }
                    }
                }
                else
                {
                    accept_loop = false;
                    ++loop_rejected_degenerate_;
                    FL_WARN("LOOP", "rejected", "target=" << best_constraint.target_id
                                    << " source=" << best_constraint.source_id
                                    << " reason=loop_admission_eval_failed");
                }
            }
        }
        else
        {
            pgo::Matrix6 path_cov = pgo::Matrix6::Zero();
            bool found_target = false;
            for(const auto& kf : keyframes_)
            {
                if(kf.id == best_constraint.target_id)
                {
                    found_target = true;
                    continue;
                }
                if(!found_target)
                    continue;
                if(kf.id > best_constraint.source_id)
                    break;
                const Eigen::Matrix3d w_R_i =
                    kf.odom_pose_lidar.linear() * kf.imu_T_lidar.linear().transpose();
                path_cov += pgo::odomCovariance(
                    kf.interval, kf.stamp, kf.frontend_frame_id,
                    w_R_i, kf.imu_T_lidar, config_.odom_covariance);
            }
            path_cov = (0.5 * (path_cov + path_cov.transpose())).eval();
            path_cov.diagonal().array() += 1e-9;

            const pgo::Matrix6 I_odom_path = path_cov.inverse();
            const double resid_scale = 2e-3 / std::max(2e-3, best_constraint.fitness_score);
            pgo::Matrix6 I_loop = resid_scale * best_constraint.hessian;
            I_loop = (0.5 * (I_loop + I_loop.transpose())).eval();
            I_loop.diagonal().array() += 1e-9;

            Eigen::GeneralizedSelfAdjointEigenSolver<pgo::Matrix6> gsae_loop(I_loop, I_odom_path);
            if(gsae_loop.info() == Eigen::Success && gsae_loop.eigenvalues().allFinite())
            {
                best_constraint.mu_loop_min = std::max(0.0, gsae_loop.eigenvalues()(0));
                if(best_constraint.mu_loop_min < config_.loop_mu_min_thresh)
                {
                    accept_loop = false;
                    ++loop_rejected_low_mu_;
                    FL_WARN("LOOP", "rejected", "target=" << best_constraint.target_id
                                    << " source=" << best_constraint.source_id
                                    << " reason=low_mu_loop mu_loop_min=" << best_constraint.mu_loop_min);
                }
            }

            if(accept_loop)
            {
                pgo::Matrix6 H_reg = best_constraint.hessian;
                H_reg.diagonal().array() += 1e-9;
                // Legacy path kept strictly for controlled P1.4 ablation.
                Eigen::SelfAdjointEigenSolver<pgo::Matrix6> es_h(H_reg);
                if(es_h.info() == Eigen::Success && es_h.eigenvalues().allFinite() &&
                   es_h.eigenvalues()(5) > 1e-9)
                {
                    const double s_min2 = std::max(1e-6, config_.loop_sigma_min * config_.loop_sigma_min);
                    const double s_max2 = std::max(s_min2, config_.loop_sigma_max * config_.loop_sigma_max);
                    const double strong_var = std::clamp(
                        std::max(s_min2, best_constraint.fitness_score), s_min2, s_max2);
                    const double lam_max = es_h.eigenvalues()(5);
                    Eigen::Matrix<double, 6, 1> eig_vars;
                    for(int k = 0; k < 6; ++k)
                    {
                        const double lam_k = std::max(1e-9, es_h.eigenvalues()(k));
                        const double var_k = strong_var * (lam_max / lam_k);
                        eig_vars(k) = std::clamp(var_k, s_min2, s_max2);
                    }
                    loop_cov = es_h.eigenvectors() * eig_vars.asDiagonal() *
                               es_h.eigenvectors().transpose();
                    loop_cov = (0.5 * (loop_cov + loop_cov.transpose())).eval();
                }
            }
        }
    }

    if(accept_loop && config_.loop_cooldown_kfs > 0 && has_last_loop_kf_ &&
       best_constraint.source_id >= last_loop_kf_id_ &&
       static_cast<int>(best_constraint.source_id - last_loop_kf_id_) < config_.loop_cooldown_kfs)
    {
        accept_loop = false;
    }
    if(accept_loop && config_.enable_loop_factors)
    {
        if(config_.enable_mu_loop_covariance && config_.enable_adjoint_loop_covariance &&
           best_constraint.hessian_valid && std::isfinite(best_constraint.loop_nis) &&
           best_constraint.loop_nis >= 0.0)
        {
            pre_nis_loop_.push_back({best_constraint.loop_nis, 6});
        }
        loop_constraints_.push_back(best_constraint);
        has_last_loop_kf_ = true;
        last_loop_kf_id_ = std::max(last_loop_kf_id_, best_constraint.source_id);
        ++non_odom_interventions_;
        FL_INFO("LOOP", "verified", "target="
                        << best_constraint.target_id
                        << " source=" << best_constraint.source_id
                        << " fitness=" << best_constraint.fitness_score
                        << " inliers=" << best_constraint.inlier_count
                        << " mu_loop=" << best_constraint.mu_loop_min);
        {
            gtsam::SharedNoiseModel noise;
            if(config_.enable_mu_loop_covariance && best_constraint.hessian_valid)
            {
                const gtsam::SharedNoiseModel gauss =
                    gtsam::noiseModel::Gaussian::Covariance(loop_cov);
                if(config_.loop_cauchy_kernel_c > 0.0)
                {
                    // F10: Robust kernel is decoupled from gravity_drift_score_.
                    noise = gtsam::noiseModel::Robust::Create(
                        gtsam::noiseModel::mEstimator::Cauchy::Create(config_.loop_cauchy_kernel_c),
                        gauss);
                }
                else
                {
                    noise = gauss;
                }
            }
            else
            {
                gtsam::Vector6 sigmas;
                sigmas << iso_sigma, iso_sigma, iso_sigma, iso_sigma, iso_sigma, iso_sigma;
                noise = gtsam::noiseModel::Diagonal::Sigmas(sigmas);
            }
            graph_.add(gtsam::BetweenFactor<gtsam::Pose3>(
                target_symbol, source_symbol,
                toPose3(best_constraint.relative_pose), noise));
            pending_loop_factor_slots_.push_back(PendingLoopFactorSlot{
                loop_constraints_.size() - 1u,
                graph_.size() - 1u,
                best_constraint.source_id,
                best_constraint.target_id});
            writeFactorDiagnostic("loop", best_constraint.target_id, current_kf.id,
                                  best_constraint.relative_pose, loop_cov,
                                  (config_.enable_mu_loop_covariance && best_constraint.hessian_valid)
                                      ? "mu_hessian" : "isotropic");
            FL_DETAIL("LOOP", "inserted", "from=" << best_constraint.target_id << " to=" << best_constraint.source_id);
        }
    }
    else if(has_valid_loop_nis)
    {
        pre_nis_loop_rejected_.push_back({best_constraint.loop_nis, 6});
    }
}

bool PgoBackend::drainCompletedLoopBatches(std::size_t* candidate_attempts_out)
{
    std::vector<CompletedLoopBatch> batches;
    {
        std::lock_guard<std::mutex> lock(loop_mutex_);
        if(completed_loop_batches_.empty())
            return false;
        batches.swap(completed_loop_batches_);
    }

    const std::size_t current_gen = session_generation_.load(std::memory_order_acquire);
    bool added_factor = false;
    std::size_t attempts = 0;
    for(const auto& batch : batches)
    {
        if(batch.session_generation != current_gen)
            continue;
        attempts += batch.attempted_loops.size();
        for(const auto& loop : batch.attempted_loops)
        {
            LoopConstraint loop_diag = loop;
            if(config_.enable_mu_loop_covariance && config_.enable_adjoint_loop_covariance &&
               loop_diag.hessian_valid)
            {
                loop_diag.macro_patch_divisor_used =
                    (config_.loop_use_macro_patch_divisor && loop_diag.macro_patch_count > 0)
                        ? static_cast<double>(loop_diag.macro_patch_count)
                        : config_.loop_fitness_var_divisor;
            }
            writeLoopDiagnostic(batch.current, loop_diag,
                                batch.has_verified_loop && loop_diag.target_id == batch.best_constraint.target_id);
        }
        if(batch.has_verified_loop)
        {
            const std::size_t prev_loops = loop_constraints_.size();
            applyVerifiedLoopConstraint(batch.current, batch.best_constraint);
            if(loop_constraints_.size() > prev_loops)
            {
                added_factor = true;
            }
        }
    }
    if(candidate_attempts_out)
        *candidate_attempts_out += attempts;
    return added_factor;
}

std::vector<std::size_t> PgoBackend::detectLoopCandidatesInFrames(
    const KeyFrameData& current,
    const std::vector<LoopFrameSnapshot>& frames,
    const Eigen::Isometry3d& map_to_odom) const
{
    std::vector<std::pair<double, std::size_t>> matches;
    if(config_.loop_candidate_num <= 0 || config_.loop_search_radius <= 0.0) return {};

    const double radius_squared = config_.loop_search_radius * config_.loop_search_radius;
    const Eigen::Vector3d current_map_position = (map_to_odom * current.odom_pose_lidar).translation();
    for(std::size_t index = 0; index < frames.size(); ++index)
    {
        const LoopFrameSnapshot& candidate = frames[index];
        if(current.id <= candidate.id ||
           current.id - candidate.id < static_cast<std::size_t>(std::max(0, config_.loop_min_index_gap)) ||
           current.stamp - candidate.stamp < config_.loop_min_time_gap)
        {
            continue;
        }
        const double squared_distance = (current_map_position - candidate.map_pose_lidar.translation()).squaredNorm();
        if(squared_distance > radius_squared)
            continue;
        if(config_.loop_min_travel_m > 0.0 || config_.loop_min_detour_ratio > 0.0)
        {
            const double d_arc = current.cumulative_arc_len_m - candidate.cumulative_arc_len_m;
            if(config_.loop_min_travel_m > 0.0 && d_arc < config_.loop_min_travel_m)
                continue;
            if(config_.loop_min_detour_ratio > 0.0 &&
               d_arc < config_.loop_min_detour_ratio * std::sqrt(squared_distance))
                continue;
        }
        matches.emplace_back(squared_distance, index);
    }

    std::sort(matches.begin(), matches.end(),
              [](const auto& lhs, const auto& rhs) {return lhs.first < rhs.first;});

    const std::size_t max_total = static_cast<std::size_t>(config_.loop_candidate_num);
    const std::size_t nms_gap = config_.loop_nms_index_gap > 0
        ? static_cast<std::size_t>(config_.loop_nms_index_gap)
        : 0u;
    std::vector<std::size_t> result;
    result.reserve(max_total);
    std::unordered_set<std::size_t> selected_indices;
    auto is_nms_suppressed = [&](std::size_t idx) -> bool {
        if(nms_gap <= 1)
            return false;
        for(const std::size_t chosen : result)
        {
            const std::size_t diff = idx > chosen ? (idx - chosen) : (chosen - idx);
            if(diff < nms_gap)
                return true;
        }
        return false;
    };

    for(const auto& match : matches)
    {
        if(result.size() >= max_total)
            break;
        if(is_nms_suppressed(match.second))
            continue;
        result.push_back(match.second);
        selected_indices.insert(match.second);
    }

    if(config_.enable_scan_context_loop && current.scan_context.valid && result.size() < max_total)
    {
        std::vector<std::pair<double, std::size_t>> sc_matches;
        for(std::size_t index = 0; index < frames.size(); ++index)
        {
            if(selected_indices.count(index))
                continue;
            const LoopFrameSnapshot& candidate = frames[index];
            if(!candidate.scan_context.valid ||
               current.id <= candidate.id ||
               current.id - candidate.id < static_cast<std::size_t>(std::max(0, config_.loop_min_index_gap)) ||
               current.stamp - candidate.stamp < config_.loop_min_time_gap)
            {
                continue;
            }
            if(config_.loop_min_travel_m > 0.0 &&
               (current.cumulative_arc_len_m - candidate.cumulative_arc_len_m) < config_.loop_min_travel_m)
            {
                continue;
            }
            double yaw_unused = 0.0;
            const double sc_dist = pgo::computeScanContextDistance(
                current.scan_context, candidate.scan_context, yaw_unused);
            if(sc_dist <= config_.scan_context_dist_thresh)
            {
                sc_matches.emplace_back(sc_dist, index);
            }
        }
        std::sort(sc_matches.begin(), sc_matches.end(),
                  [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
        for(const auto& sc_match : sc_matches)
        {
            if(result.size() >= max_total)
                break;
            if(is_nms_suppressed(sc_match.second))
                continue;
            result.push_back(sc_match.second);
        }
    }
    return result;
}

std::vector<std::size_t> PgoBackend::detectLoopCandidates(const KeyFrameData& current) const
{
    // Zero-copy candidate scan directly on keyframes_ (avoids O(N) LoopFrameSnapshot allocation).
    std::vector<std::pair<double, std::size_t>> matches;
    if(config_.loop_candidate_num <= 0 || config_.loop_search_radius <= 0.0) return {};

    const double radius_squared = config_.loop_search_radius * config_.loop_search_radius;
    const Eigen::Vector3d current_map_position = (map_to_odom_ * current.odom_pose_lidar).translation();
    for(std::size_t index = 0; index < keyframes_.size(); ++index)
    {
        const KeyFrameData& candidate = keyframes_[index];
        if(current.id <= candidate.id ||
           current.id - candidate.id < static_cast<std::size_t>(std::max(0, config_.loop_min_index_gap)) ||
           current.stamp - candidate.stamp < config_.loop_min_time_gap)
        {
            continue;
        }
        const gtsam::Symbol sym('x', candidate.id);
        const Eigen::Vector3d cand_pos = optimized_estimates_.exists(sym)
            ? Eigen::Vector3d(toIsometry(optimized_estimates_.at<gtsam::Pose3>(sym)).translation())
            : Eigen::Vector3d((map_to_odom_ * candidate.odom_pose_lidar).translation());
        const double squared_distance = (current_map_position - cand_pos).squaredNorm();
        if(squared_distance > radius_squared)
            continue;
        if(config_.loop_min_travel_m > 0.0 || config_.loop_min_detour_ratio > 0.0)
        {
            const double d_arc = current.cumulative_arc_len_m - candidate.cumulative_arc_len_m;
            if(config_.loop_min_travel_m > 0.0 && d_arc < config_.loop_min_travel_m)
                continue;
            if(config_.loop_min_detour_ratio > 0.0 &&
               d_arc < config_.loop_min_detour_ratio * std::sqrt(squared_distance))
                continue;
        }
        matches.emplace_back(squared_distance, index);
    }

    std::sort(matches.begin(), matches.end(),
              [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });

    const std::size_t max_total = static_cast<std::size_t>(config_.loop_candidate_num);
    const std::size_t nms_gap = config_.loop_nms_index_gap > 0
        ? static_cast<std::size_t>(config_.loop_nms_index_gap)
        : 0u;
    std::vector<std::size_t> result;
    result.reserve(max_total);
    std::unordered_set<std::size_t> selected_indices;
    auto is_nms_suppressed = [&](std::size_t idx) -> bool {
        if(nms_gap <= 1)
            return false;
        for(const std::size_t chosen : result)
        {
            const std::size_t diff = idx > chosen ? (idx - chosen) : (chosen - idx);
            if(diff < nms_gap)
                return true;
        }
        return false;
    };

    for(const auto& match : matches)
    {
        if(result.size() >= max_total)
            break;
        if(is_nms_suppressed(match.second))
            continue;
        result.push_back(match.second);
        selected_indices.insert(match.second);
    }

    if(config_.enable_scan_context_loop && current.scan_context.valid && result.size() < max_total)
    {
        std::vector<std::pair<double, std::size_t>> sc_matches;
        for(std::size_t index = 0; index < keyframes_.size(); ++index)
        {
            if(selected_indices.count(index))
                continue;
            const KeyFrameData& candidate = keyframes_[index];
            if(!candidate.scan_context.valid ||
               current.id <= candidate.id ||
               current.id - candidate.id < static_cast<std::size_t>(std::max(0, config_.loop_min_index_gap)) ||
               current.stamp - candidate.stamp < config_.loop_min_time_gap)
            {
                continue;
            }
            if(config_.loop_min_travel_m > 0.0 &&
               (current.cumulative_arc_len_m - candidate.cumulative_arc_len_m) < config_.loop_min_travel_m)
            {
                continue;
            }
            double yaw_unused = 0.0;
            const double sc_dist = pgo::computeScanContextDistance(
                current.scan_context, candidate.scan_context, yaw_unused);
            if(sc_dist <= config_.scan_context_dist_thresh)
            {
                sc_matches.emplace_back(sc_dist, index);
            }
        }
        std::sort(sc_matches.begin(), sc_matches.end(),
                  [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });
        for(const auto& sc_match : sc_matches)
        {
            if(result.size() >= max_total)
                break;
            if(is_nms_suppressed(sc_match.second))
                continue;
            result.push_back(sc_match.second);
        }
    }
    return result;
}

pcl::PointCloud<PointType>::Ptr PgoBackend::buildCandidatesSubmapInFrames(
    const std::vector<LoopFrameSnapshot>& frames,
    const std::size_t candidate_index,
    const std::size_t window_begin,
    const std::size_t window_end,
    const double voxel_leaf_override) const
{
    pcl::PointCloud<PointType>::Ptr submap(new pcl::PointCloud<PointType>());
    if(candidate_index >= frames.size()) return submap;

    std::size_t begin = 0u;
    std::size_t end = 0u;
    if(window_end > window_begin && window_end <= frames.size())
    {
        begin = window_begin;
        end = window_end;
    }
    else
    {
        const std::size_t half_width = static_cast<std::size_t>(std::max(0, config_.loop_submap_half_width));
        begin = candidate_index > half_width ? candidate_index - half_width : 0u;
        end = std::min(frames.size(), candidate_index + half_width + 1u);
    }
    const Eigen::Isometry3d& map_from_target = frames[candidate_index].map_pose_lidar;

    for(std::size_t index = begin; index < end; ++index)
    {
        if(!frames[index].cloud_lidar || frames[index].cloud_lidar -> empty())
            continue;
        const Eigen::Isometry3d target_from_lidar = map_from_target.inverse() * frames[index].map_pose_lidar;
        submap -> reserve(submap -> size() + frames[index].cloud_lidar -> size());
        for(const PointType& point_lidar : frames[index].cloud_lidar -> points)
        {
            if(!std::isfinite(point_lidar.x) || !std::isfinite(point_lidar.y) || !std::isfinite(point_lidar.z))
                continue;
            const Eigen::Vector3d point_target = target_from_lidar * Eigen::Vector3d(point_lidar.x, point_lidar.y, point_lidar.z);
            PointType transformed_point = point_lidar;
            transformed_point.x = static_cast<float>(point_target.x());
            transformed_point.y = static_cast<float>(point_target.y());
            transformed_point.z = static_cast<float>(point_target.z());
            submap -> push_back(transformed_point);
        }
    }

    const double leaf = voxel_leaf_override > 0.0 ? voxel_leaf_override : config_.keyframe_voxel_leaf;
    if(leaf > 0.0 && !submap -> empty())
    {
        return voxelSelect(submap, leaf);
    }
    return submap;
}

bool PgoBackend::verifyLoopInFrames(
    const KeyFrameData& current,
    const std::vector<LoopFrameSnapshot>& frames,
    const Eigen::Isometry3d& map_to_odom,
    const std::size_t candidate_index,
    LoopConstraint& constraint,
    const SourceRegCache* source_cache,
    const std::size_t window_begin,
    const std::size_t window_end,
    TargetSubmapCache* target_cache) const
{
    constraint.source_id = current.id;
    constraint.macro_patch_count = 0;
    if(candidate_index < frames.size()) constraint.target_id = frames[candidate_index].id;
    constraint.rejection_reason = "invalid_input";
    if(candidate_index >= frames.size() || !current.cloud_lidar || current.cloud_lidar -> empty())
        return false;

    const LoopFrameSnapshot& candidate = frames[candidate_index];
    constraint.target_id = candidate.id;
    const Eigen::Isometry3d& map_from_target = candidate.map_pose_lidar;
    const double gicp_leaf = std::max(config_.gicp_voxel_leaf, config_.keyframe_voxel_leaf);

    std::size_t eff_begin = 0u;
    std::size_t eff_end = 0u;
    if(window_end > window_begin && window_end <= frames.size())
    {
        eff_begin = window_begin;
        eff_end = window_end;
    }
    else
    {
        const std::size_t half_width = static_cast<std::size_t>(std::max(0, config_.loop_submap_half_width));
        eff_begin = candidate_index > half_width ? candidate_index - half_width : 0u;
        eff_end = std::min(frames.size(), candidate_index + half_width + 1u);
    }

    const double t_build_0 = omp_get_wtime();
    std::shared_ptr<small_gicp::PointCloud> target_native;
    std::shared_ptr<small_gicp::KdTree<small_gicp::PointCloud>> target_native_tree;
    std::size_t submap_points = 0u;
    std::size_t target_points = 0u;
    bool cache_hit = false;

    TargetSubmapCache::Key cache_key;
    if(target_cache)
    {
        std::uint64_t h = 14695981039346656037ULL;
        auto fnv_mix = [&](std::uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        const Eigen::Isometry3d target_inv = map_from_target.inverse();
        for(std::size_t idx = eff_begin; idx < eff_end; ++idx)
        {
            fnv_mix(static_cast<std::uint64_t>(frames[idx].id));
            fnv_mix(static_cast<std::uint64_t>(frames[idx].cloud_lidar ? frames[idx].cloud_lidar->size() : 0u));
            const Eigen::Isometry3d rel = target_inv * frames[idx].map_pose_lidar;
            for(int r = 0; r < 3; ++r)
            {
                for(int c = 0; c < 4; ++c)
                {
                    const double val = rel.matrix()(r, c);
                    const std::int64_t q = std::isfinite(val) ? static_cast<std::int64_t>(std::llround(val * 1e5)) : 0;
                    fnv_mix(static_cast<std::uint64_t>(q));
                }
            }
        }
        cache_key.target_id = candidate.id;
        cache_key.pose_hash = h;
        cache_key.leaf_um = static_cast<std::int64_t>(std::llround(gicp_leaf * 1e6));
        if(const auto* cached = target_cache->find(cache_key))
        {
            target_native = cached->native;
            target_native_tree = cached->tree;
            submap_points = cached->submap_points;
            target_points = cached->target_points;
            cache_hit = true;
        }
    }

    if(!cache_hit)
    {
        pcl::PointCloud<PointType>::Ptr target_gicp =
            buildCandidatesSubmapInFrames(frames, candidate_index, eff_begin, eff_end, gicp_leaf);
        submap_points = target_gicp ? target_gicp->size() : 0u;
        target_points = submap_points;
        if(!target_gicp || target_gicp->empty())
        {
            constraint.rejection_reason = "empty_submap";
            return false;
        }
        target_native = toSmallGicpCloud(*target_gicp);
        target_native_tree = std::make_shared<small_gicp::KdTree<small_gicp::PointCloud>>(
            target_native, small_gicp::KdTreeBuilderOMP(2));
        small_gicp::estimate_covariances_omp(*target_native, *target_native_tree, 20, 2);
        if(target_cache)
        {
            target_cache->put(cache_key, TargetSubmapCache::Entry{
                target_native, target_native_tree, submap_points, target_points});
        }
    }
    const double t_build_1 = omp_get_wtime();

    const Eigen::Isometry3d odom_seed = candidate.odom_pose_lidar.inverse() * current.odom_pose_lidar;
    const Eigen::Isometry3d graph_seed = map_from_target.inverse() * map_to_odom * current.odom_pose_lidar;

    pcl::PointCloud<PointType>::Ptr source_gicp;
    std::shared_ptr<small_gicp::PointCloud> source_native;
    if(source_cache && source_cache->native && source_cache->cloud_gicp &&
       std::abs(source_cache->voxel_leaf - gicp_leaf) < 1e-9)
    {
        source_gicp = source_cache->cloud_gicp;
        source_native = source_cache->native;
    }
    else
    {
        source_gicp = voxelSelect(current.cloud_lidar, gicp_leaf);
        if(!source_gicp->empty())
        {
            source_native = toSmallGicpCloud(*source_gicp);
            small_gicp::KdTree<small_gicp::PointCloud> source_tree(source_native, small_gicp::KdTreeBuilderOMP(2));
            small_gicp::estimate_covariances_omp(*source_native, source_tree, 20, 2);
        }
    }

    constraint.source_points = source_gicp ? source_gicp->size() : 0u;
    constraint.target_points = target_points;
    if(!source_gicp || source_gicp->empty() || !target_native || target_points == 0u)
    {
        constraint.rejection_reason = "empty_registration_cloud";
        return false;
    }
    {
        double sum_sq = 0.0;
        std::size_t valid_pts = 0;
        for(const auto& pt : *source_gicp)
        {
            if(std::isfinite(pt.x) && std::isfinite(pt.y) && std::isfinite(pt.z))
            {
                sum_sq += static_cast<double>(pt.x) * pt.x +
                          static_cast<double>(pt.y) * pt.y +
                          static_cast<double>(pt.z) * pt.z;
                ++valid_pts;
            }
        }
        constraint.char_length_m = valid_pts > 0
            ? std::clamp(std::sqrt(sum_sq / static_cast<double>(valid_pts)), 1.0, 50.0)
            : 10.0;
    }

    const double t_gicp_prep0 = omp_get_wtime();

    small_gicp::Registration<small_gicp::GICPFactor, small_gicp::ParallelReductionOMP> reg;
    reg.criteria.rotation_eps = 2e-3;
    reg.criteria.translation_eps = 5e-4;
    reg.reduction.num_threads = 2;
    reg.rejector.max_dist_sq = config_.icp_max_correspondence * config_.icp_max_correspondence;
    reg.optimizer.max_iterations = std::max(1, config_.icp_max_iterations);

    const Eigen::Isometry3d seed_difference = graph_seed.inverse() * odom_seed;
    const bool allow_odom_retry =
        seed_difference.translation().norm() > 0.5 ||
        Eigen::AngleAxisd(seed_difference.linear()).angle() > 0.1;

    for(int seed_pass = 0; seed_pass < 2; ++seed_pass)
    {
        const bool use_odom_seed = (seed_pass == 1);
        const Eigen::Isometry3d initial_target_from_source = use_odom_seed ? odom_seed : graph_seed;
        constraint.initial_relative_pose = initial_target_from_source;

        const double t_gicp_0 = (seed_pass == 0) ? t_gicp_prep0 : omp_get_wtime();
        gicp_call_count_.fetch_add(1, std::memory_order_relaxed);
        const small_gicp::RegistrationResult result = reg.align(
            *target_native, *source_native, *target_native_tree, initial_target_from_source);
        const Eigen::Matrix4d target_from_source = result.T_target_source.matrix();
        const double t_gicp_1 = omp_get_wtime();

        int inlier_count = 0;
        double squared_error_sum = 0.0;
        int macro_patch_count = 0;
        const double max_squared_distance = config_.icp_max_correspondence * config_.icp_max_correspondence;
        if(result.converged && target_from_source.allFinite())
        {
            const std::size_t n_src = source_native->size();
            const int az_bins = std::clamp(config_.odom_covariance.patch_azimuth_bins, 4, 180);
            const int el_bins = std::clamp(config_.odom_covariance.patch_elevation_bins, 2, 90);
            const double r_base = config_.odom_covariance.patch_range_base_m;
            if(r_base <= 0.0 && static_cast<std::size_t>(az_bins) * static_cast<std::size_t>(el_bins) <= 64u)
            {
                std::uint64_t patch_mask = 0ULL;
                #pragma omp parallel for num_threads(2) reduction(+:inlier_count, squared_error_sum) reduction(|:patch_mask) schedule(static)
                for(std::size_t i = 0; i < n_src; ++i)
                {
                    const Eigen::Vector4d p_s = source_native->point(i);
                    const Eigen::Vector4d p_t = result.T_target_source * p_s;
                    std::size_t nn_idx = 0;
                    double nn_sq = 0.0;
                    if(target_native_tree->nearest_neighbor_search(p_t, &nn_idx, &nn_sq) &&
                       nn_sq <= max_squared_distance)
                    {
                        ++inlier_count;
                        squared_error_sum += nn_sq;
                        // N01/M4: single-source-of-truth spherical patch bit index (optional equal-solid-angle C2).
                        const int bit = config_.loop_use_equal_solid_angle_patch
                            ? pgo::equalSolidAnglePatchBitIndex(
                                  p_s.x(), p_s.y(), p_s.z(), az_bins, el_bins)
                            : pgo::RelativeOdomPropagator::sphericalPatchBitIndex(
                                  p_s.x(), p_s.y(), p_s.z(), az_bins, el_bins);
                        if(bit >= 0 && bit < 64)
                            patch_mask |= (1ULL << static_cast<std::uint32_t>(bit));
                    }
                }
                macro_patch_count = __builtin_popcountll(patch_mask);
            }
            else
            {
                std::vector<std::uint64_t> patch_keys;
                #pragma omp parallel
                {
                    std::vector<std::uint64_t> local_keys;
                    #pragma omp for reduction(+:inlier_count, squared_error_sum) schedule(static)
                    for(std::size_t i = 0; i < n_src; ++i)
                    {
                        const Eigen::Vector4d p_s = source_native->point(i);
                        const Eigen::Vector4d p_t = result.T_target_source * p_s;
                        std::size_t nn_idx = 0;
                        double nn_sq = 0.0;
                        if(target_native_tree->nearest_neighbor_search(p_t, &nn_idx, &nn_sq) &&
                           nn_sq <= max_squared_distance)
                        {
                            ++inlier_count;
                            squared_error_sum += nn_sq;
                            local_keys.push_back(
                                config_.loop_use_equal_solid_angle_patch
                                    ? pgo::equalSolidAnglePatchKey(
                                          p_s.x(), p_s.y(), p_s.z(), az_bins, el_bins, r_base)
                                    : pgo::RelativeOdomPropagator::sphericalPatchKey(
                                          p_s.x(), p_s.y(), p_s.z(), az_bins, el_bins, r_base));
                        }
                    }
                    #pragma omp critical
                    {
                        patch_keys.insert(patch_keys.end(), local_keys.begin(), local_keys.end());
                    }
                }
                if(!patch_keys.empty())
                {
                    std::sort(patch_keys.begin(), patch_keys.end());
                    patch_keys.erase(std::unique(patch_keys.begin(), patch_keys.end()), patch_keys.end());
                    macro_patch_count = static_cast<int>(patch_keys.size());
                }
            }
        }
        const double fitness = inlier_count > 0
            ? squared_error_sum / static_cast<double>(inlier_count)
            : std::numeric_limits<double>::infinity();
        const double inlier_ratio = source_native->empty()
            ? 0.0
            : static_cast<double>(inlier_count) / static_cast<double>(source_native->size());

        constraint.source_id = current.id;
        constraint.target_id = candidate.id;
        constraint.relative_pose.matrix() = target_from_source;
        constraint.fitness_score = fitness;
        constraint.inlier_count = inlier_count;
        constraint.macro_patch_count = macro_patch_count;
        constraint.inlier_ratio = inlier_ratio;
        constraint.converged = result.converged;
        constraint.hessian = 0.5 * (result.H + result.H.transpose());
        constraint.hessian_valid = result.converged && constraint.hessian.allFinite();
        constraint.registration_ms = (t_gicp_1 - t_gicp_0) * 1000.0;
        constraint.rejection_reason = !result.converged ? "not_converged" :
            !target_from_source.allFinite() ? "nonfinite_transform" :
            inlier_count < config_.icp_min_inliers ? "too_few_inliers" :
            inlier_ratio < config_.icp_min_inlier_ratio ? "low_inlier_ratio" :
            !std::isfinite(fitness) ? "nonfinite_fitness" :
            fitness > config_.effectiveIcpFitnessThreshold() ? "high_fitness" : "verified";
        constraint.verified = constraint.rejection_reason == "verified";

        const double t_build_ms = (t_build_1 - t_build_0) * 1000.0;
        const double t_gicp_ms = (t_gicp_1 - t_gicp_0) * 1000.0;
        FL_DETAIL("GICP", "attempt", "target=" << candidate.id
                  << " source=" << current.id << " seed=" << (use_odom_seed ? "frontend" : "graph")
                  << " cache_hit=" << (cache_hit ? 1 : 0)
                  << " converged=" << result.converged
                  << " fitness=" << fitness << " inliers=" << inlier_count
                  << " macro_patches=" << macro_patch_count
                  << " inlier_ratio=" << inlier_ratio
                  << " submap_points=" << submap_points
                  << " source_points=" << source_gicp->size()
                  << " target_points=" << target_points
                  << " build_ms=" << t_build_ms << " registration_ms=" << t_gicp_ms
                  << " result=" << constraint.rejection_reason);

        if(constraint.verified || !allow_odom_retry)
            break;
    }
    return constraint.verified;
}

bool PgoBackend::verifyLoopByRegistration(const KeyFrameData& current, const std::size_t candidate_index, LoopConstraint& constraint, bool frontend_seed) const
{
    std::vector<LoopFrameSnapshot> frames;
    frames.reserve(keyframes_.size());
    for(const auto& kf : keyframes_)
    {
        LoopFrameSnapshot snap;
        snap.id = kf.id;
        snap.stamp = kf.stamp;
        snap.odom_pose_lidar = kf.odom_pose_lidar;
        const gtsam::Symbol sym('x', kf.id);
        snap.map_pose_lidar = optimized_estimates_.exists(sym)
            ? toIsometry(optimized_estimates_.at<gtsam::Pose3>(sym))
            : (map_to_odom_ * kf.odom_pose_lidar);
        snap.cloud_lidar = kf.cloud_lidar;
        frames.push_back(std::move(snap));
    }
    if(frontend_seed && candidate_index < frames.size())
    {
        // Preserve caller-requested frontend seed when invoked directly.
        KeyFrameData seeded = current;
        seeded.odom_pose_lidar = current.odom_pose_lidar;
        return verifyLoopInFrames(seeded, frames, Eigen::Isometry3d::Identity(), candidate_index, constraint, nullptr);
    }
    return verifyLoopInFrames(current, frames, map_to_odom_, candidate_index, constraint, nullptr);
}

void PgoBackend::updateIsam()
{
    const bool full_diagnostics = config_.diagnostic_full_graph_interval > 0 &&
        (graph_version_.load() + 1) % static_cast<std::size_t>(config_.diagnostic_full_graph_interval) == 0;
    if(residual_log_.is_open())
    {
        try
        {
            gtsam::Values before = optimized_estimates_;
            before.insert(initial_estimates_);
            if(full_diagnostics)
            {
                writeResidualDiagnostics(isam_.getFactorsUnsafe(), before, "before");
            }
            writeResidualDiagnostics(graph_, before, "before", isam_.getFactorsUnsafe().size());
        }
        catch(const std::exception& error)
        {
            FL_ERROR("DIAGNOSTICS", "residual_disabled", "reason=" << error.what());
            residual_log_.close();
        }
    }
    gtsam::ISAM2 isam_backup = isam_;
    gtsam::ISAM2Result isam_res;
    const OdomNisSummary pre_odom_nis =
        (config_.risk_limited.enabled && config_.risk_limited.enable_loop_rollback &&
         !pending_loop_factor_slots_.empty())
            ? computeOdomNisSummaryLocked(20)
            : OdomNisSummary();
    const auto t_isam0 = std::chrono::steady_clock::now();
    try
    {
        isam_res = isam_.update(graph_, initial_estimates_, pending_remove_factor_indices_);
    }
    catch(...)
    {
        isam_ = std::move(isam_backup);
        graph_.resize(0);
        initial_estimates_.clear();
        pending_loop_factor_slots_.clear();
        throw;
    }
    pending_remove_factor_indices_.clear();
    if(!pending_smart_factor_slots_.empty())
    {
        structural_priors_.bindNewIsamFactorIndices(
            isam_res.newFactorsIndices, pending_smart_factor_slots_);
        pending_smart_factor_slots_.clear();
    }
    std::vector<PendingLoopFactorSlot> new_loop_slots;
    new_loop_slots.swap(pending_loop_factor_slots_);
    const std::size_t new_graph_size = graph_.size();
    graph_.resize(0);
    initial_estimates_.clear();
    optimized_estimates_ = isam_.calculateEstimate();

    if(!new_loop_slots.empty() && isam_res.newFactorsIndices.size() == new_graph_size)
    {
        std::vector<ActiveLoopRecord> newly_inserted;
        newly_inserted.reserve(new_loop_slots.size());
        for(const auto& slot : new_loop_slots)
        {
            if(slot.graph_index >= isam_res.newFactorsIndices.size())
                continue;
            const ActiveLoopRecord rec{
                isam_res.newFactorsIndices[slot.graph_index], slot.source_id, slot.target_id};
            active_loop_factors_.push_back(rec);
            newly_inserted.push_back(rec);
        }
        if(config_.risk_limited.enabled && config_.risk_limited.enable_loop_rollback && !newly_inserted.empty())
        {
            const auto& all_factors = isam_.getFactorsUnsafe();
            const OdomNisSummary post_odom_nis = computeOdomNisSummaryLocked(20);
            const bool odom_nis_spiked =
                (post_odom_nis.count > 0 && std::isfinite(post_odom_nis.mean) &&
                 post_odom_nis.mean > 12.0 &&
                 post_odom_nis.mean > config_.risk_limited.loop_rollback_max_odom_nis_ratio *
                                          std::max(1.0, pre_odom_nis.mean));
            gtsam::FactorIndices rollback_indices;
            std::vector<ActiveLoopRecord> rolled_back_records;
            for(const auto& rec : newly_inserted)
            {
                bool bad = odom_nis_spiked;
                double whitened_sq2 = 0.0;
                if(!bad && rec.isam_factor_idx < all_factors.size() && all_factors[rec.isam_factor_idx])
                {
                    try
                    {
                        const double err = all_factors[rec.isam_factor_idx]->error(optimized_estimates_);
                        whitened_sq2 = 2.0 * err;
                        if(!std::isfinite(err) || whitened_sq2 > config_.risk_limited.loop_rollback_max_res)
                            bad = true;
                    }
                    catch(...)
                    {
                        bad = true;
                    }
                }
                if(bad)
                {
                    rollback_indices.push_back(rec.isam_factor_idx);
                    rolled_back_records.push_back(rec);
                    FL_WARN("LOOP", "rolled_back", "target=" << rec.target_id
                                    << " source=" << rec.source_id
                                    << " post_res=" << whitened_sq2
                                    << " pre_odom_nis=" << pre_odom_nis.mean
                                    << " post_odom_nis=" << post_odom_nis.mean);
                }
            }
            if(!rollback_indices.empty())
            {
                try
                {
                    isam_.update(gtsam::NonlinearFactorGraph(), gtsam::Values(), rollback_indices);
                    optimized_estimates_ = isam_.calculateEstimate();
                    for(const auto& rb : rolled_back_records)
                    {
                        active_loop_factors_.erase(
                            std::remove_if(active_loop_factors_.begin(), active_loop_factors_.end(),
                                           [&](const ActiveLoopRecord& a) {
                                               return a.isam_factor_idx == rb.isam_factor_idx;
                                           }),
                            active_loop_factors_.end());
                        loop_constraints_.erase(
                            std::remove_if(loop_constraints_.begin(), loop_constraints_.end(),
                                           [&](const LoopConstraint& lc) {
                                               return lc.source_id == rb.source_id &&
                                                      lc.target_id == rb.target_id;
                                           }),
                            loop_constraints_.end());
                        ++loop_rolled_back_count_;
                        if(non_odom_interventions_ > 0)
                            --non_odom_interventions_;
                    }
                }
                catch(const std::exception& error)
                {
                    FL_ERROR("LOOP", "rollback_failed", "reason=" << error.what());
                }
            }
        }
    }
    pgo_isam_ms_.push_back(std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_isam0).count());
    if(residual_log_.is_open() && full_diagnostics)
    {
        try { writeResidualDiagnostics(isam_.getFactorsUnsafe(), optimized_estimates_, "after"); }
        catch(const std::exception& error)
        {
            FL_ERROR("DIAGNOSTICS", "residual_disabled", "reason=" << error.what());
            residual_log_.close();
        }
    }
}

void PgoBackend::initializeDiagnostics()
{
    if(config_.diagnostics_directory.empty()) return;
    const std::string prefix = config_.diagnostics_directory + "/";
    if(diagnostic::open(keyframe_log_, prefix + "keyframes.csv"))
    {
        keyframe_log_ << "batch,id,frame_id,t,cloud_points";
        diagnostic::poseHeader(keyframe_log_, "odom_lidar_");
        diagnostic::poseHeader(keyframe_log_, "imu_T_lidar_");
        keyframe_log_ << ",interval_samples,interval_invalid_samples,interval_start,interval_end,interval_last_frame_id,session_id,starvation_imu_fallback,eff_lidar_matches\n";
    }
    if(diagnostic::open(pose_history_log_, prefix + "optimized_poses.csv"))
    {
        pose_history_log_ << "batch,id,frame_id,t";
        diagnostic::poseHeader(pose_history_log_, "map_lidar_");
        pose_history_log_ << ",session_id\n";
    }
    if(diagnostic::open(batch_log_, prefix + "optimization_batches.csv"))
    {
        batch_log_ << "batch,latest_id,latest_t,keyframes,verified_loops,factors,candidates";
        diagnostic::poseHeader(batch_log_, "map_T_odom_");
        batch_log_ << '\n';
    }
    if(diagnostic::open(factor_log_, prefix + "pose_factors.csv"))
    {
        factor_log_ << "batch,factor_index,type,from_id,to_id,noise_status";
        diagnostic::poseHeader(factor_log_, "measurement_");
        for(int r = 0; r < 6; ++r)
            for(int c = 0; c < 6; ++c) factor_log_ << ",cov_" << r << c;
        factor_log_ << '\n';
    }
    if(diagnostic::open(loop_log_, prefix + "loop_candidates.csv"))
    {
        loop_log_ << "batch,source_id,target_id,source_t,converged,verified,selected,inserted,reason,fitness,inliers,inlier_ratio,source_points,target_points,registration_ms,sigma,macro_patch_count,macro_patch_divisor";
        diagnostic::poseHeader(loop_log_, "initial_target_T_source_");
        diagnostic::poseHeader(loop_log_, "target_T_source_");
        loop_log_ << '\n';
        loop_log_enabled_.store(true, std::memory_order_release);
    }
    if(diagnostic::open(gravity_log_, prefix + "gravity.csv"))
        gravity_log_ << "batch,id,frame_id,t,inserted,enabled,observation_valid,observation_frame_id,observation_t,samples,first_imu_t,last_imu_t,acc_norm_mean,acc_norm_std,gyr_norm_max,acc_lidar_x,acc_lidar_y,acc_lidar_z,measured_down_x,measured_down_y,measured_down_z,reference_map_x,reference_map_y,reference_map_z,sigma_rad,reference_initialized,mu_att,att_res_ema_deg,arb_u,struct_tracks,struct_norm_res,arb_capped,plane_arb_scale,r_g,r_p,bridge_norm_res,mean_chain_span_m,grav_mode,used_comp,speed_mps,lin_acc_norm\n";
    if(diagnostic::open(residual_log_, prefix + "factor_residuals.csv"))
        residual_log_ << "batch,phase,factor_index,type,from_id,to_id,dim,e0,e1,e2,e3,e4,e5,whitened_squared_norm\n";
}

void PgoBackend::writeFactorDiagnostic(const char* type, std::size_t from, std::size_t to,
                                     const Eigen::Isometry3d& measurement,
                                     const pgo::Matrix6& covariance, const char* noise_status)
{
    if(!factor_log_.is_open()) return;
    factor_log_ << graph_version_.load() + 1 << ',' << isam_.getFactorsUnsafe().size() + graph_.size() - 1
                << ',' << type << ',' << from << ',' << to << ',' << noise_status;
    diagnostic::pose(factor_log_, measurement);
    for(int r = 0; r < 6; ++r)
        for(int c = 0; c < 6; ++c) factor_log_ << ',' << covariance(r, c);
    factor_log_ << '\n';
    diagnostic::check(factor_log_, "pose_factors.csv");
}

void PgoBackend::writeLoopDiagnostic(const KeyFrameData& current, const LoopConstraint& loop,
                                   bool selected)
{
    if(!loop_log_.is_open()) return;
    loop_log_ << graph_version_.load() + 1 << ',' << loop.source_id << ',' << loop.target_id << ','
              << current.stamp << ',' << loop.converged << ',' << loop.verified << ',' << selected
              << ',' << (selected && config_.enable_loop_factors) << ',' << loop.rejection_reason
              << ',' << loop.fitness_score << ',' << loop.inlier_count << ',' << loop.inlier_ratio
              << ',' << loop.source_points << ',' << loop.target_points << ',' << loop.registration_ms
              << ',' << (selected && config_.enable_loop_factors
                  ? std::max(0.1, std::sqrt(loop.fitness_score)) : std::numeric_limits<double>::quiet_NaN())
              << ',' << loop.macro_patch_count
              << ',' << loop.macro_patch_divisor_used;
    diagnostic::pose(loop_log_, loop.initial_relative_pose);
    diagnostic::pose(loop_log_, loop.relative_pose);
    loop_log_ << '\n';
    diagnostic::check(loop_log_, "loop_candidates.csv");
    if(!loop_log_.is_open())
        loop_log_enabled_.store(false, std::memory_order_release);
}

void PgoBackend::writeResidualDiagnostics(const gtsam::NonlinearFactorGraph& factors,
                                        const gtsam::Values& values, const char* phase,
                                        std::size_t offset)
{
    if(!residual_log_.is_open()) return;
    for(std::size_t i = 0; i < factors.size(); ++i)
    {
        const auto* factor = dynamic_cast<const gtsam::NoiseModelFactor*>(factors[i].get());
        if(!factor) continue;
        const char* type = (dynamic_cast<const gtsam::Pose3AttitudeFactor*>(factor) ||
                            dynamic_cast<const pgo::BiasDecoupledGravityFactor*>(factor)) ? "gravity" :
            dynamic_cast<const gtsam::PriorFactor<gtsam::Vector2>*>(factor) ? "gravity_bias_prior" :
            dynamic_cast<const gtsam::CombinedImuFactor*>(factor) ? "imu" :
            dynamic_cast<const gtsam::PriorFactor<gtsam::Pose3>*>(factor) ? "prior" :
            (dynamic_cast<const gtsam::OrientedPlane3Factor*>(factor) ||
             dynamic_cast<const pgo::LocalPlane3Factor*>(factor) ||
             dynamic_cast<const pgo::LocalPlaneAnchorFactor*>(factor) ||
             dynamic_cast<const pgo::RelativePlaneFactor*>(factor)) ? "plane" :
            (dynamic_cast<const pgo::InterSegmentPlaneFactor*>(factor) ||
             dynamic_cast<const pgo::PlaneRegistrationFactor*>(factor)) ? "plane_bridge" :
            dynamic_cast<const pgo::CylinderSectionFactor*>(factor) ? "cylinder" : "between";
        const gtsam::Vector error = factor->unwhitenedError(values);
        const auto& keys = factor->keys();
        residual_log_ << graph_version_.load() + 1 << ',' << phase << ',' << offset + i << ','
                      << type << ',' << gtsam::Symbol(keys.front()).index() << ','
                      << gtsam::Symbol(keys.back()).index() << ',' << error.size();
        for(int j = 0; j < 6; ++j)
            residual_log_ << ',' << (j < error.size() ? error(j) : std::numeric_limits<double>::quiet_NaN());
        residual_log_ << ',' << factor->noiseModel()->whiten(error).squaredNorm() << '\n';
    }
    diagnostic::check(residual_log_, "factor_residuals.csv");
}

void PgoBackend::writeOptimizationDiagnostics(std::size_t candidate_count)
{
    if(batch_log_.is_open())
    {
        batch_log_ << graph_version_.load() << ',' << keyframes_.back().id << ','
                   << keyframes_.back().stamp << ',' << keyframes_.size() << ','
                   << loop_constraints_.size() << ',' << isam_.getFactorsUnsafe().size() << ','
                   << candidate_count;
        diagnostic::pose(batch_log_, map_to_odom_);
        batch_log_ << '\n';
    }
    if(graph_version_.load() == 1 ||
       (config_.diagnostic_full_graph_interval > 0 && graph_version_.load() % static_cast<std::size_t>(config_.diagnostic_full_graph_interval) == 0))
    {
        writePoseHistory();
    }
    // One flush per optimization, no per-frame fsync or additional point clouds.
    for(auto* out : {&keyframe_log_, &pose_history_log_, &batch_log_, &factor_log_,
                    &loop_log_, &gravity_log_, &residual_log_})
        diagnostic::check(*out, "PGO logs", true);
    if(!loop_log_.is_open())
        loop_log_enabled_.store(false, std::memory_order_release);
}

void PgoBackend::writePoseHistory()
{
    const std::size_t batch = graph_version_.load();
    if(!pose_history_log_.is_open() || batch == 0 || batch == last_pose_history_batch_)
    {
        return;
    }
    for(const auto& session : archived_sessions_)
    {
        for(const auto& frame : session.keyframes)
        {
            const gtsam::Symbol symbol('x', frame.id);
            if(!session.estimates.exists(symbol)) continue;
            const Eigen::Isometry3d pose_global =
                session.world_from_session * toIsometry(session.estimates.at<gtsam::Pose3>(symbol));
            pose_history_log_ << batch << ',' << frame.export_id << ',' << frame.frontend_frame_id << ',' << frame.stamp;
            diagnostic::pose(pose_history_log_, pose_global);
            pose_history_log_ << ',' << frame.session_id << '\n';
        }
    }
    const bool bypass_native = config_.native_fidelity_bypass_en &&
                               fidelity_mode_ == FidelityBypassMode::NativeBypass &&
                               archived_sessions_.empty() &&
                               !in_blind_flight_;
    for(const auto& frame : keyframes_)
    {
        const gtsam::Symbol symbol('x', frame.id);
        if(!optimized_estimates_.exists(symbol)) continue;
        const Eigen::Isometry3d pose_global = bypass_native
            ? frame.odom_pose_lidar
            : (current_world_from_session_ * toIsometry(optimized_estimates_.at<gtsam::Pose3>(symbol)));
        pose_history_log_ << batch << ',' << frame.export_id << ',' << frame.frontend_frame_id << ',' << frame.stamp;
        diagnostic::pose(pose_history_log_, pose_global);
        pose_history_log_ << ',' << frame.session_id << '\n';
    }
    last_pose_history_batch_ = batch;
}

void PgoBackend::updateFidelityBypassState(const bool step_added_non_odom)
{
    if(!config_.native_fidelity_bypass_en)
    {
        if(fidelity_mode_ != FidelityBypassMode::Enhanced)
        {
            fidelity_mode_ = FidelityBypassMode::Enhanced;
            ++fidelity_enter_count_;
        }
        nominal_idle_streak_kfs_ = 0;
        return;
    }

    const bool has_active_enhancement =
        !active_loop_factors_.empty() ||
        active_gravity_count_ > 0 ||
        structural_priors_.activeInIsamTrackCount() > 0 ||
        !archived_sessions_.empty() ||
        in_blind_flight_;

    // Immediate return to NativeBypass when no non-odom constraints remain (e.g., after rollback).
    if(!has_active_enhancement && non_odom_interventions_ == 0)
    {
        if(fidelity_mode_ != FidelityBypassMode::NativeBypass)
        {
            ++fidelity_exit_count_;
        }
        fidelity_mode_ = FidelityBypassMode::NativeBypass;
        frozen_map_to_odom_.setIdentity();
        nominal_idle_streak_kfs_ = 0;
        return;
    }

    // Compute latest incremental correction delta relative to previous keyframe's map_to_odom.
    bool small_incremental_delta = false;
    bool latest_is_nominal = false;
    if(!keyframes_.empty())
    {
        const KeyFrameData& latest = keyframes_.back();
        const double mu_floor = config_.structural.supervision.mu_native_floor;
        latest_is_nominal = !latest.in_degenerate_regime &&
                            (!latest.geometry.mu_valid || latest.geometry.mu(0) >= mu_floor);
        const gtsam::Symbol latest_sym('x', latest.id);
        if(optimized_estimates_.exists(latest_sym))
        {
            const Eigen::Isometry3d cand_m2o =
                toIsometry(optimized_estimates_.at<gtsam::Pose3>(latest_sym)) *
                latest.odom_pose_lidar.inverse();
            const Eigen::Isometry3d dT = map_to_odom_.inverse() * cand_m2o;
            const double d_trans = dT.translation().norm();
            const double d_rot_deg =
                Eigen::AngleAxisd(dT.linear()).angle() * (180.0 / M_PI);
            small_incremental_delta =
                (d_trans < config_.bypass_exit_trans_tol_m) &&
                (d_rot_deg < config_.bypass_exit_rot_tol_deg);
        }
    }

    if(step_added_non_odom || (has_active_enhancement && !small_incremental_delta))
    {
        if(fidelity_mode_ != FidelityBypassMode::Enhanced)
        {
            ++fidelity_enter_count_;
        }
        fidelity_mode_ = FidelityBypassMode::Enhanced;
        nominal_idle_streak_kfs_ = 0;
        return;
    }

    if(fidelity_mode_ == FidelityBypassMode::Enhanced)
    {
        if(!step_added_non_odom && latest_is_nominal && small_incremental_delta &&
           archived_sessions_.empty() && !in_blind_flight_)
        {
            ++nominal_idle_streak_kfs_;
            if(nominal_idle_streak_kfs_ >= std::max(1, config_.bypass_exit_window_kfs))
            {
                frozen_map_to_odom_ = map_to_odom_;
                const double t_norm = frozen_map_to_odom_.translation().norm();
                const double r_deg =
                    Eigen::AngleAxisd(frozen_map_to_odom_.linear()).angle() * (180.0 / M_PI);
                if(t_norm < config_.bypass_identity_snap_trans_m &&
                   r_deg < config_.bypass_identity_snap_rot_deg)
                {
                    frozen_map_to_odom_.setIdentity();
                    fidelity_mode_ = FidelityBypassMode::NativeBypass;
                }
                else
                {
                    fidelity_mode_ = FidelityBypassMode::RigidFrozenBypass;
                }
                ++fidelity_exit_count_;
                nominal_idle_streak_kfs_ = 0;
            }
        }
        else
        {
            nominal_idle_streak_kfs_ = 0;
        }
    }
}

void PgoBackend::updateMapToOdomCorrection()
{
  if (keyframes_.empty()) return;
  if (config_.native_fidelity_bypass_en &&
      fidelity_mode_ == FidelityBypassMode::NativeBypass &&
      archived_sessions_.empty() && !in_blind_flight_)
  {
    map_to_odom_ = Eigen::Isometry3d::Identity();
    return;
  }
  if (config_.native_fidelity_bypass_en &&
      fidelity_mode_ == FidelityBypassMode::RigidFrozenBypass &&
      archived_sessions_.empty() && !in_blind_flight_)
  {
    map_to_odom_ = frozen_map_to_odom_;
    return;
  }
  const KeyFrameData &latest = keyframes_.back();
  if (latest.quarantined) return;
  const gtsam::Symbol latest_symbol('x', latest.id);
  if (!optimized_estimates_.exists(latest_symbol)) return;
  const Eigen::Isometry3d map_from_lidar =
      toIsometry(optimized_estimates_.at<gtsam::Pose3>(latest_symbol));
  map_to_odom_ = map_from_lidar * latest.odom_pose_lidar.inverse();
}

bool PgoBackend::getBlindFlightState(Eigen::Isometry3d& map_T_lidar_out,
                                     Eigen::Vector3d& vel_map_out,
                                     Eigen::Matrix3d& pos_cov_map_out) const
{
  std::lock_guard<std::mutex> lock(result_mutex_);
  if(!published_blind_) return false;
  map_T_lidar_out = published_blind_pose_;
  vel_map_out = published_blind_velocity_;
  pos_cov_map_out = published_blind_covariance_;
  return true;
}

bool PgoBackend::getMapToOdom(Eigen::Isometry3d &map_to_odom) const
{
  std::lock_guard<std::mutex> lock(result_mutex_);
  if(!published_snapshot_) return false;
  map_to_odom = published_snapshot_ -> map_to_odom;
  return true;
}

bool PgoBackend::getMapToOdomMeta(Eigen::Isometry3d& map_to_odom,
                                  std::size_t& version_out,
                                  double& latest_kf_stamp_out) const
{
  std::lock_guard<std::mutex> lock(result_mutex_);
  if(!published_snapshot_) return false;
  map_to_odom = published_snapshot_ -> map_to_odom;
  version_out = published_snapshot_ -> version;
  latest_kf_stamp_out = published_snapshot_ -> latest_kf_stamp;
  return true;
}

bool PgoBackend::getLatestMarginalCovariance(pgo::Matrix6& covariance_out) const
{
  std::lock_guard<std::mutex> lock(result_mutex_);
  if(!published_has_covariance_) return false;
  covariance_out = published_covariance_;
  return true;
}

bool PgoBackend::getSnapShot(PgoSnapshot& snapshot) const
{
    std::shared_ptr<const PgoSnapshot> published;
    {
        std::lock_guard<std::mutex> lock(result_mutex_);
        published = published_snapshot_;
    }
    if(!published) return false;
    snapshot = *published;
    return true;
}

void PgoBackend::publishReadState()
{
    auto snapshot = std::make_shared<PgoSnapshot>();
    snapshot -> version = graph_version_.load();
    snapshot -> latest_kf_stamp = keyframes_.empty() ? 0.0 : keyframes_.back().stamp;
    snapshot -> map_to_odom = map_to_odom_;
    snapshot -> world_from_session = current_world_from_session_;
    snapshot -> loop_constraints = loop_constraints_;
    snapshot -> keyframes.reserve(keyframes_.size());
    const bool bypass_native = config_.native_fidelity_bypass_en &&
                               fidelity_mode_ == FidelityBypassMode::NativeBypass &&
                               archived_sessions_.empty() &&
                               !in_blind_flight_;
    for(const KeyFrameData& keyframe : keyframes_)
    {
        const gtsam::Symbol symbol('x', keyframe.id);
        if(!optimized_estimates_.exists(symbol)) return;
        KeyFrameData compact_kf = keyframe;
        compact_kf.scan_context = pgo::ScanContextDescriptor();
        compact_kf.raw_imu_interval.clear();
        compact_kf.raw_scan = pgo::RawScanEntry();
        snapshot -> keyframes.push_back(std::move(compact_kf));
        snapshot -> optimized_poses.push_back(
            bypass_native
                ? keyframe.odom_pose_lidar
                : toIsometry(optimized_estimates_.at<gtsam::Pose3>(symbol)));
    }
    for(const FrozenSession& session : archived_sessions_)
    {
        ArchivedSessionSnapshot archived;
        archived.world_from_session = session.world_from_session;
        archived.clouds.reserve(session.keyframes.size());
        archived.poses.reserve(session.keyframes.size());
        for(const KeyFrameData& kf : session.keyframes)
        {
            const gtsam::Symbol sym('x', kf.id);
            if(!session.estimates.exists(sym))
                continue;
            archived.clouds.push_back(kf.cloud_lidar);
            archived.poses.push_back(toIsometry(session.estimates.at<gtsam::Pose3>(sym)));
        }
        snapshot -> archived_sessions.push_back(std::move(archived));
    }
    std::lock_guard<std::mutex> lock(result_mutex_);
    published_snapshot_ = std::move(snapshot);
    published_has_covariance_ = has_latest_marginal_cov_;
    published_covariance_ = latest_marginal_cov_;
    published_blind_ = in_blind_flight_;
    published_blind_pose_ = latest_blind_pose_map_;
    published_blind_velocity_ = latest_blind_vel_map_;
    published_blind_covariance_ = blind_pos_cov_map_;
}

std::vector<Eigen::Isometry3d> PgoBackend::getOptimizedPoses() const
{
  PgoSnapshot snapshot;
  return getSnapShot(snapshot) ? snapshot.optimized_poses : std::vector<Eigen::Isometry3d>();
}

std::vector<KeyFrameData> PgoBackend::getKeyframesSnapshot() const
{
  std::lock_guard<std::mutex> lock(graph_mutex_);
  return keyframes_;
}

std::vector<LoopConstraint> PgoBackend::getLoopConstraints() const
{
  std::lock_guard<std::mutex> lock(graph_mutex_);
  return loop_constraints_;
}

bool PgoBackend::popPendingReset(pgo::FrontendResetCommand& command_out)
{
    if(!frontend_reset_pending_.load(std::memory_order_acquire))
    {
        return false;
    }
    std::lock_guard<std::mutex> lock(graph_mutex_);
    if(!has_pending_reset_)
        return false;
    // Retain until acknowledgement so a frontend missing history can retry.
    command_out = pending_reset_;
    return true;
}

void PgoBackend::acknowledgeFrontendReset(std::size_t session_id)
{
    std::lock_guard<std::mutex> lock(graph_mutex_);
    if(has_pending_reset_ && session_id == pending_reset_.session_id)
    {
        std::lock_guard<std::mutex> queue_lock(queue_mutex_);
        has_pending_reset_ = false;
        pending_reset_ = pgo::FrontendResetCommand();
        frontend_reset_pending_.store(false, std::memory_order_release);
    }
}

std::size_t PgoBackend::currentSessionId() const
{
    std::lock_guard<std::mutex> lock(graph_mutex_);
    return current_session_id_;
}

std::size_t PgoBackend::archivedSessionCount() const
{
    std::lock_guard<std::mutex> lock(graph_mutex_);
    return archived_sessions_.size();
}

pcl::PointCloud<PointType>::Ptr PgoBackend::buildCleanRecoverySubmap(
    std::size_t max_frames,
    Eigen::Isometry3d* out_anchor_pose,
    std::size_t* out_anchor_id) const
{
    pcl::PointCloud<PointType>::Ptr submap(new pcl::PointCloud<PointType>());
    std::vector<std::size_t> clean_indices;
    for(std::size_t i = keyframes_.size(); i > 0 && clean_indices.size() < max_frames; --i)
    {
        const auto& kf = keyframes_[i - 1];
        if(!kf.quarantined && kf.cloud_lidar && !kf.cloud_lidar->empty())
        {
            clean_indices.push_back(i - 1);
        }
    }
    if(clean_indices.empty())
        return submap;

    const std::size_t anchor_idx = clean_indices.front();
    const gtsam::Symbol anchor_sym('x', keyframes_[anchor_idx].id);
    const Eigen::Isometry3d anchor_pose = optimized_estimates_.exists(anchor_sym)
        ? toIsometry(optimized_estimates_.at<gtsam::Pose3>(anchor_sym))
        : (map_to_odom_ * keyframes_[anchor_idx].odom_pose_lidar);
    if(out_anchor_pose)
        *out_anchor_pose = anchor_pose;
    if(out_anchor_id)
        *out_anchor_id = keyframes_[anchor_idx].id;

    for(const std::size_t idx : clean_indices)
    {
        const auto& kf = keyframes_[idx];
        const gtsam::Symbol sym('x', kf.id);
        const Eigen::Isometry3d map_T_kf = optimized_estimates_.exists(sym)
            ? toIsometry(optimized_estimates_.at<gtsam::Pose3>(sym))
            : (map_to_odom_ * kf.odom_pose_lidar);
        submap->reserve(submap->size() + kf.cloud_lidar->size());
        for(const PointType& pt : kf.cloud_lidar->points)
        {
            if(!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
                continue;
            const Eigen::Vector3d p_map =
                map_T_kf * Eigen::Vector3d(pt.x, pt.y, pt.z);
            PointType out_pt = pt;
            out_pt.x = static_cast<float>(p_map.x());
            out_pt.y = static_cast<float>(p_map.y());
            out_pt.z = static_cast<float>(p_map.z());
            submap->push_back(out_pt);
        }
    }
    if(config_.keyframe_voxel_leaf > 0.0 && !submap->empty())
    {
        submap = voxelSelect(submap, config_.keyframe_voxel_leaf);
    }
    return submap;
}

bool PgoBackend::verifyRobustSubmapRegistration(
    const pcl::PointCloud<PointType>::ConstPtr& source_cloud,
    const pcl::PointCloud<PointType>::ConstPtr& target_submap,
    const Eigen::Isometry3d& initial_target_from_source,
    Eigen::Isometry3d& out_target_from_source,
    double& out_fitness) const
{
    if(!source_cloud || source_cloud->empty() || !target_submap || target_submap->empty())
        return false;

    const double gicp_leaf = std::max(0.1, std::min(config_.gicp_voxel_leaf, config_.keyframe_voxel_leaf > 0.0 ? config_.keyframe_voxel_leaf : 0.3));
    const auto src_ds = voxelSelect(source_cloud, gicp_leaf);
    const auto tgt_ds = voxelSelect(target_submap, gicp_leaf);
    if(src_ds->size() < 15 || tgt_ds->size() < 15)
        return false;

    auto src_native = toSmallGicpCloud(*src_ds);
    auto tgt_native = toSmallGicpCloud(*tgt_ds);
    small_gicp::KdTree<small_gicp::PointCloud> src_tree(src_native, small_gicp::KdTreeBuilderOMP(2));
    small_gicp::KdTree<small_gicp::PointCloud> tgt_tree(tgt_native, small_gicp::KdTreeBuilderOMP(2));
    small_gicp::estimate_covariances_omp(*src_native, src_tree, 10, 2);
    small_gicp::estimate_covariances_omp(*tgt_native, tgt_tree, 10, 2);

    using RobustGicp = small_gicp::RobustFactor<small_gicp::Cauchy, small_gicp::GICPFactor>;
    small_gicp::Registration<RobustGicp, small_gicp::ParallelReductionOMP> reg;
    reg.point_factor.robust_kernel.c = std::max(0.05, config_.takeover.cauchy_kernel_c);
    reg.criteria.rotation_eps = 2e-3;
    reg.criteria.translation_eps = 5e-4;
    reg.reduction.num_threads = 2;
    reg.rejector.max_dist_sq = config_.icp_max_correspondence * config_.icp_max_correspondence;
    reg.optimizer.max_iterations = std::max(20, config_.icp_max_iterations);

    const auto result = reg.align(*tgt_native, *src_native, tgt_tree, initial_target_from_source);
    if(!result.converged || !result.T_target_source.matrix().allFinite())
        return false;

    int inliers = 0;
    double sq_sum = 0.0;
    const double max_sq = config_.icp_max_correspondence * config_.icp_max_correspondence;
    for(std::size_t i = 0; i < src_native->size(); ++i)
    {
        const Eigen::Vector4d p_t = result.T_target_source * src_native->point(i);
        std::size_t nn_idx = 0;
        double nn_sq = 0.0;
        if(tgt_tree.nearest_neighbor_search(p_t, &nn_idx, &nn_sq) && nn_sq <= max_sq)
        {
            ++inliers;
            sq_sum += nn_sq;
        }
    }
    const double inlier_ratio = static_cast<double>(inliers) / static_cast<double>(src_native->size());
    out_fitness = inliers > 0 ? sq_sum / static_cast<double>(inliers) : std::numeric_limits<double>::infinity();
    out_target_from_source = result.T_target_source;

    const int min_inliers = std::min(config_.icp_min_inliers, static_cast<int>(src_native->size() / 2));
    return inliers >= std::max(15, min_inliers) &&
           inlier_ratio >= config_.icp_min_inlier_ratio &&
           std::isfinite(out_fitness) &&
           out_fitness <= config_.effectiveIcpFitnessThreshold();
}

void PgoBackend::attemptQuarantineExitRecovery(KeyFrameData& exit_kf, const gtsam::Symbol& exit_symbol)
{
    if(!exit_kf.cloud_lidar || exit_kf.cloud_lidar->empty())
    {
        recovery_healthy_count_ = 0;
        return;
    }

    double exit_lambda = 0.0;
    const bool exit_healthy = pgo::checkCleanCloudGeometryHealthy(
        *exit_kf.cloud_lidar, config_.takeover.exit_lambda_thresh,
        config_.takeover.exit_min_points, exit_lambda);
    if(!exit_healthy)
    {
        recovery_healthy_count_ = 0;
        return;
    }
    if(++recovery_healthy_count_ < std::max(1, config_.takeover.recovery_healthy_streak))
    {
        return;
    }
    recovery_healthy_count_ = 0;

    Eigen::Vector3d weak_axis = Eigen::Vector3d::Zero();
    bool has_weak_axis = false;
    for(auto it = keyframes_.rbegin(); it != keyframes_.rend(); ++it)
    {
        if(!it->quarantined && it->degen_valid && pgo::isRotation(it->odom_pose_lidar.linear()))
        {
            const Eigen::Isometry3d map_T_kf = optimized_estimates_.exists(gtsam::Symbol('x', it->id))
                ? toIsometry(optimized_estimates_.at<gtsam::Pose3>(gtsam::Symbol('x', it->id)))
                : (map_to_odom_ * it->odom_pose_lidar);
            weak_axis = map_T_kf.linear() * it->V_t_lidar.col(0);
            has_weak_axis = true;
            break;
        }
    }

    const double sigma_d = pgo::computeWeakAxisSigma(blind_pos_cov_map_, weak_axis, has_weak_axis);
    const bool within_basin = (3.0 * sigma_d) < config_.takeover.convergence_radius_m;

    bool branch_a_ok = false;
    if(within_basin)
    {
        Eigen::Isometry3d anchor_pose = Eigen::Isometry3d::Identity();
        std::size_t anchor_id = 0;
        const auto target_submap = buildCleanRecoverySubmap(
            static_cast<std::size_t>(std::max(1, config_.takeover.recovery_submap_keyframes)),
            &anchor_pose, &anchor_id);

        Eigen::Isometry3d registered_pose = Eigen::Isometry3d::Identity();
        double fitness = 0.0;
        if(verifyRobustSubmapRegistration(
               exit_kf.cloud_lidar, target_submap, latest_blind_pose_map_,
               registered_pose, fitness))
        {
            const Eigen::Isometry3d rel_anchor_from_exit = anchor_pose.inverse() * registered_pose;
            const double sigma = std::max(0.03, std::sqrt(fitness));
            const auto base_noise =
                gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(sigma));
            const auto robust_noise = gtsam::noiseModel::Robust::Create(
                gtsam::noiseModel::mEstimator::Cauchy::Create(1.0), base_noise);
            graph_.add(gtsam::BetweenFactor<gtsam::Pose3>(
                gtsam::Symbol('x', anchor_id), exit_symbol,
                toPose3(rel_anchor_from_exit), robust_noise));
            ++non_odom_interventions_;
            writeFactorDiagnostic("recovery_a", anchor_id, exit_kf.id,
                                  rel_anchor_from_exit, pgo::Matrix6::Identity() * sigma * sigma);

            exit_kf.quarantined = false;
            updateIsam();
            in_blind_flight_ = false;

            const Eigen::Isometry3d opt_pose = optimized_estimates_.exists(exit_symbol)
                ? toIsometry(optimized_estimates_.at<gtsam::Pose3>(exit_symbol))
                : registered_pose;
            const gtsam::Symbol exit_v('v', exit_kf.id);
            const Eigen::Vector3d opt_vel = optimized_estimates_.exists(exit_v)
                ? Eigen::Vector3d(optimized_estimates_.at<gtsam::Vector3>(exit_v))
                : latest_blind_vel_map_;

            // Align frontend odom cleanly back to map on Branch A hot reset so odom does not stay
            // stranded in poisoned coordinates. keyframes.csv was already logged with raw frontend pose.
            exit_kf.odom_pose_lidar = opt_pose;
            map_to_odom_.setIdentity();

            pending_reset_ = pgo::FrontendResetCommand();
            pending_reset_.branch = pgo::RecoveryBranch::BranchAHotReset;
            {
                std::lock_guard<std::mutex> queue_lock(queue_mutex_);
                frontend_reset_pending_.store(true, std::memory_order_release);
                session_generation_.fetch_add(1, std::memory_order_acq_rel);
            }
            pending_reset_.session_id = current_session_id_;
            pending_reset_.stamp = exit_kf.stamp;
            pending_reset_.map_T_lidar = opt_pose;
            pending_reset_.vel_map = opt_vel;
            pending_reset_.safe_bg = exit_kf.safe_bg;
            pending_reset_.safe_ba = exit_kf.safe_ba;
            pending_reset_.gravity_map = gravity_reference_initialized_
                ? Eigen::Vector3d(G_m_s2 * gravity_reference_map_.unitVector())
                : Eigen::Vector3d(map_to_odom_.linear() * exit_kf.gravity_odom);
            pending_reset_.clean_map_points = buildCleanRecoverySubmap(
                static_cast<std::size_t>(std::max(1, config_.takeover.recovery_submap_keyframes)));
            has_pending_reset_ = true;
            branch_a_ok = true;
            FL_INFO("RECOVERY", "branch_a", "stamp=" << exit_kf.stamp
                            << " sigma3_m=" << (3.0 * sigma_d)
                            << " convergence_radius_m=" << config_.takeover.convergence_radius_m
                            << " fitness=" << fitness);
        }
    }
    if(branch_a_ok)
        return;

    // Branch B: archive current session G_A, start fresh gravity-aligned session G_B at local origin
    const Eigen::Vector3d g_wA = gravity_reference_initialized_
        ? Eigen::Vector3d(G_m_s2 * gravity_reference_map_.unitVector())
        : Eigen::Vector3d(map_to_odom_.linear() * exit_kf.gravity_odom);
    Eigen::Vector3d z_B = (g_wA.norm() > 1e-3) ? Eigen::Vector3d(-g_wA.normalized()) : Eigen::Vector3d::UnitZ();
    Eigen::Vector3d x_ref = latest_blind_pose_map_.linear().col(0);
    Eigen::Vector3d x_proj = x_ref - x_ref.dot(z_B) * z_B;
    if(x_proj.norm() < 1e-3)
    {
        x_ref = latest_blind_pose_map_.linear().col(1);
        x_proj = x_ref - x_ref.dot(z_B) * z_B;
    }
    const Eigen::Vector3d x_B = x_proj.normalized();
    const Eigen::Vector3d y_B = z_B.cross(x_B).normalized();
    Eigen::Matrix3d wA_R_wB;
    wA_R_wB.col(0) = x_B;
    wA_R_wB.col(1) = y_B;
    wA_R_wB.col(2) = z_B;
    const Eigen::Matrix3d wB_R_wA = wA_R_wB.transpose();

    Eigen::Isometry3d wB_T_L0 = Eigen::Isometry3d::Identity();
    wB_T_L0.linear() = wB_R_wA * latest_blind_pose_map_.linear();
    const Eigen::Vector3d vel_wB = wB_R_wA * latest_blind_vel_map_;
    const Eigen::Vector3d grav_wB(0.0, 0.0, -G_m_s2);

    FrozenSession frozen;
    frozen.session_id = current_session_id_;
    frozen.world_from_session = current_world_from_session_;
    frozen.gravity_reference_initialized = gravity_reference_initialized_;
    frozen.gravity_reference_map = gravity_reference_map_;
    frozen.keyframes = std::move(keyframes_);
    frozen.graph = isam_.getFactorsUnsafe();
    frozen.estimates = optimized_estimates_;
    archived_sessions_.push_back(std::move(frozen));

    Eigen::Isometry3d wA_T_wB = Eigen::Isometry3d::Identity();
    wA_T_wB.linear() = wA_R_wB;
    wA_T_wB.translation() = latest_blind_pose_map_.translation();
    current_world_from_session_ = current_world_from_session_ * wA_T_wB;

    current_session_id_ = next_session_id_++;
    cross_stitch_attempts_ = 0;
    std::size_t new_generation = 0;
    {
        std::lock_guard<std::mutex> queue_lock(queue_mutex_);
        frontend_reset_pending_.store(true, std::memory_order_release);
        new_generation = session_generation_.fetch_add(1, std::memory_order_acq_rel) + 1;
    }
    {
        std::lock_guard<std::mutex> loop_lock(loop_mutex_);
        pending_loop_jobs_.clear();
        completed_loop_batches_.clear();
    }
    keyframes_.clear();
    odom_edges_.clear();
    loop_constraints_.clear();
    nav_augmented_ids_.clear();
    structural_priors_.resetSession();
    pending_remove_factor_indices_.clear();
    pending_smart_factor_slots_.clear();
    pending_loop_factor_slots_.clear();
    active_loop_factors_.clear();
    active_gravity_count_ = 0;
    fidelity_mode_ = FidelityBypassMode::NativeBypass;
    frozen_map_to_odom_.setIdentity();
    nominal_idle_streak_kfs_ = 0;
    gravity_drift_streak_ = 0;
    gravity_drift_active_ = false;
    gravity_drift_latch_kfs_ = 0;
    last_valid_gravity_stamp_ = -1.0;
    gravity_drift_latch_start_stamp_ = -1.0;
    non_odom_interventions_ = 0;
    struct_consistent_streak_ = 0;
    has_last_loop_kf_ = false;
    last_loop_kf_id_ = 0;
    has_last_gravity_kf_ = false;
    last_gravity_kf_id_ = 0;
    last_gravity_arc_len_m_ = 0.0;
    gravity_att_res_ema_deg_ = 0.0;
    gravity_drift_score_ = 0.0;
    arc_len_m_ = 0.0;
    has_active_entry_anchor_ = false;
    isam_ = gtsam::ISAM2(makeIsamParams());
    graph_.resize(0);
    initial_estimates_.clear();
    optimized_estimates_.clear();
    in_blind_flight_ = false;
    has_latest_marginal_cov_ = false;
    map_to_odom_.setIdentity();
    gravity_reference_initialized_ = true;
    gravity_reference_map_ = gtsam::Unit3(0.0, 0.0, -1.0);
    gravity_bias_node_inserted_ = false;
    gravity_body_consensus_buffer_.clear();
    gravity_init_R_wl_ = Eigen::Matrix3d::Identity();
    gravity_init_arc_len_m_ = 0.0;
    gravity_world_basis_ = gravity_init_R_wl_ * gravity_body_basis_;
    next_keyframe_id_.store(1);

    KeyFrameData b0 = exit_kf;
    b0.id = 0;
    b0.session_id = current_session_id_;
    b0.export_id = next_export_id_.fetch_add(1, std::memory_order_acq_rel);
    b0.stamp = exit_kf.stamp + 1e-5;
    b0.session_generation = new_generation;
    b0.quarantined = false;
    b0.odom_pose_lidar = wB_T_L0;
    b0.vel_odom = vel_wB;
    b0.gravity_odom = grav_wB;
    if(b0.cloud_lidar && !b0.cloud_lidar->empty())
    {
        const double yaw_b0 = std::atan2(wB_T_L0.linear()(1, 0), wB_T_L0.linear()(0, 0));
        const Eigen::Matrix3d R_rp_b0 =
            Eigen::AngleAxisd(-yaw_b0, Eigen::Vector3d::UnitZ()).toRotationMatrix() *
            wB_T_L0.linear();
        b0.scan_context = pgo::extractScanContext<PointType>(b0.cloud_lidar, R_rp_b0);
    }
    if(keyframe_log_.is_open())
    {
        keyframe_log_ << graph_version_.load() + 1 << ',' << b0.export_id << ','
                      << b0.frontend_frame_id << ',' << b0.stamp << ','
                      << (b0.cloud_lidar ? b0.cloud_lidar->size() : 0);
        diagnostic::pose(keyframe_log_, b0.odom_pose_lidar);
        diagnostic::pose(keyframe_log_, b0.imu_T_lidar);
        keyframe_log_ << ',' << b0.interval.samples << ',' << b0.interval.invalid_samples
                      << ',' << b0.interval.start_stamp << ',' << b0.interval.end_stamp
                      << ',' << b0.interval.last_frame_id << ',' << b0.session_id
                      << ",0," << b0.geometry.effective_points << '\n';
        diagnostic::check(keyframe_log_, "keyframes.csv");
    }
    const gtsam::Symbol b0_sym('x', 0);
    const gtsam::Pose3 b0_pose = toPose3(wB_T_L0);
    graph_.add(gtsam::PriorFactor<gtsam::Pose3>(
        b0_sym, b0_pose,
        gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(1e-8))));
    initial_estimates_.insert(b0_sym, b0_pose);
    updateIsam();
    keyframes_.push_back(b0);

    auto b0_map_cloud = pcl::make_shared<pcl::PointCloud<PointType>>();
    if(b0.cloud_lidar)
    {
        pcl::transformPointCloud(*b0.cloud_lidar, *b0_map_cloud, wB_T_L0.matrix().cast<float>());
    }
    if(!archived_sessions_.empty() && b0_map_cloud->size() < 100)
    {
        const FrozenSession& prev_frozen = archived_sessions_.back();
        Eigen::Isometry3d wB_T_wA = Eigen::Isometry3d::Identity();
        wB_T_wA.linear() = wB_R_wA;
        wB_T_wA.translation() = -wB_R_wA * latest_blind_pose_map_.translation();
        std::size_t seeded = 0;
        for(auto it = prev_frozen.keyframes.rbegin();
            it != prev_frozen.keyframes.rend() && seeded < 5; ++it)
        {
            if(!it->cloud_lidar || it->cloud_lidar->empty())
                continue;
            const gtsam::Symbol kf_sym('x', it->id);
            if(!prev_frozen.estimates.exists(kf_sym))
                continue;
            const Eigen::Isometry3d wA_T_kf =
                toIsometry(prev_frozen.estimates.at<gtsam::Pose3>(kf_sym));
            const Eigen::Isometry3d wB_T_kf = wB_T_wA * wA_T_kf;
            pcl::PointCloud<PointType> transformed;
            pcl::transformPointCloud(*it->cloud_lidar, transformed, wB_T_kf.matrix().cast<float>());
            *b0_map_cloud += transformed;
            ++seeded;
        }
        if(config_.keyframe_voxel_leaf > 0.0 && !b0_map_cloud->empty())
        {
            b0_map_cloud = voxelSelect(b0_map_cloud, config_.keyframe_voxel_leaf);
        }
    }
    pending_reset_ = pgo::FrontendResetCommand();
    pending_reset_.branch = pgo::RecoveryBranch::BranchBNewSession;
    pending_reset_.session_id = current_session_id_;
    pending_reset_.stamp = exit_kf.stamp;
    pending_reset_.map_T_lidar = wB_T_L0;
    pending_reset_.vel_map = vel_wB;
    pending_reset_.safe_bg = b0.safe_bg;
    pending_reset_.safe_ba = b0.safe_ba;
    pending_reset_.gravity_map = grav_wB;
    pending_reset_.clean_map_points = b0_map_cloud;
    has_pending_reset_ = true;
    FL_WARN("RECOVERY", "branch_b", "sigma3_m=" << (3.0 * sigma_d)
                    << " session="
                    << current_session_id_);
}

bool PgoBackend::tryCrossSessionStitch(
    std::size_t archived_idx,
    std::size_t kf_a_idx,
    std::size_t kf_b_idx,
    const Eigen::Isometry3d& initial_a_from_b,
    std::vector<Eigen::Isometry3d>* stitched_session_b_poses,
    bool merge_into_active_session)
{
    std::lock_guard<std::mutex> lock(graph_mutex_);
    const bool stitched = tryCrossSessionStitchLocked(
        archived_idx, kf_a_idx, kf_b_idx, initial_a_from_b,
        stitched_session_b_poses, merge_into_active_session);
    if(stitched && merge_into_active_session)
    {
        publishReadState();
    }
    return stitched;
}

bool PgoBackend::tryCrossSessionStitchLocked(
    std::size_t archived_idx,
    std::size_t kf_a_idx,
    std::size_t kf_b_idx,
    const Eigen::Isometry3d& initial_a_from_b,
    std::vector<Eigen::Isometry3d>* stitched_session_b_poses,
    bool merge_into_active_session)
{
    if(archived_idx >= archived_sessions_.size())
        return false;
    const FrozenSession& session_a = archived_sessions_[archived_idx];
    if(kf_a_idx >= session_a.keyframes.size() || kf_b_idx >= keyframes_.size())
        return false;

    const KeyFrameData& kf_a = session_a.keyframes[kf_a_idx];
    const KeyFrameData& kf_b = keyframes_[kf_b_idx];
    Eigen::Isometry3d measured_a_from_b = Eigen::Isometry3d::Identity();
    double fitness = 0.0;
    if(!verifyRobustSubmapRegistration(
           kf_b.cloud_lidar, kf_a.cloud_lidar, initial_a_from_b,
           measured_a_from_b, fitness))
    {
        return false;
    }

    auto makeSessionKey = [](std::size_t sid, gtsam::Key old_key) -> gtsam::Key
    {
        const gtsam::Symbol sym(old_key);
        const std::uint64_t tagged =
            (static_cast<std::uint64_t>(sid) << 32) |
            (static_cast<std::uint64_t>(sym.index()) & 0xFFFFFFFFULL);
        return gtsam::Symbol(sym.chr(), tagged);
    };

    gtsam::NonlinearFactorGraph joint_graph;
    gtsam::Values joint_init;

    std::map<gtsam::Key, gtsam::Key> map_a;
    for(const auto kv : session_a.estimates)
    {
        const gtsam::Key nk = makeSessionKey(session_a.session_id, kv.key);
        map_a.emplace(kv.key, nk);
        joint_init.insert(nk, kv.value);
    }
    for(const auto& f : session_a.graph)
    {
        if(f)
            joint_graph.add(f->rekey(map_a));
    }

    const gtsam::Symbol sym_a0('x', kf_a.id);
    const Eigen::Isometry3d wA_T_a = session_a.estimates.exists(sym_a0)
        ? toIsometry(session_a.estimates.at<gtsam::Pose3>(sym_a0))
        : kf_a.odom_pose_lidar;
    const gtsam::Symbol sym_b0('x', kf_b.id);
    const Eigen::Isometry3d wB_T_b = optimized_estimates_.exists(sym_b0)
        ? toIsometry(optimized_estimates_.at<gtsam::Pose3>(sym_b0))
        : kf_b.odom_pose_lidar;
    const Eigen::Isometry3d wA_T_wB = wA_T_a * measured_a_from_b * wB_T_b.inverse();

    std::map<gtsam::Key, gtsam::Key> map_b;
    for(const auto kv : optimized_estimates_)
    {
        const gtsam::Key nk = makeSessionKey(current_session_id_, kv.key);
        map_b.emplace(kv.key, nk);
        const gtsam::Symbol s(kv.key);
        if(s.chr() == 'x')
        {
            const Eigen::Isometry3d wB_T_x = toIsometry(kv.value.cast<gtsam::Pose3>());
            joint_init.insert(nk, toPose3(wA_T_wB * wB_T_x));
        }
        else if(s.chr() == 'v')
        {
            const Eigen::Vector3d v_wB = kv.value.cast<gtsam::Vector3>();
            joint_init.insert(nk, gtsam::Vector3(wA_T_wB.linear() * v_wB));
        }
        else if(s.chr() == 'p')
        {
            joint_init.insert(nk, kv.value);
        }
        else
        {
            joint_init.insert(nk, kv.value);
        }
    }
    const gtsam::NonlinearFactorGraph graph_b = isam_.getFactorsUnsafe();
    for(const auto& f : graph_b)
    {
        if(!f)
            continue;
        const auto* prior_b = dynamic_cast<const gtsam::PriorFactor<gtsam::Pose3>*>(f.get());
        if(prior_b && gtsam::Symbol(prior_b->key()).index() == 0)
            continue;
        if(const auto* att_b = dynamic_cast<const gtsam::Pose3AttitudeFactor*>(f.get()))
        {
            const auto key_it = map_b.find(att_b->key());
            if(key_it != map_b.end())
            {
                const gtsam::Unit3 nZ_A(wA_T_wB.linear() * att_b->nZ().unitVector());
                joint_graph.add(gtsam::Pose3AttitudeFactor(
                    key_it->second, nZ_A, att_b->noiseModel(), att_b->bRef()));
                continue;
            }
        }
        if(const auto* vel_prior = dynamic_cast<const gtsam::PriorFactor<gtsam::Vector3>*>(f.get()))
        {
            const auto key_it = map_b.find(vel_prior->key());
            if(key_it != map_b.end() && gtsam::Symbol(vel_prior->key()).chr() == 'v')
            {
                const Eigen::Vector3d v_A = wA_T_wB.linear() * vel_prior->prior();
                joint_graph.add(gtsam::PriorFactor<gtsam::Vector3>(
                    key_it->second, v_A, vel_prior->noiseModel()));
                continue;
            }
        }
        if(const auto* imu_b = dynamic_cast<const gtsam::CombinedImuFactor*>(f.get()))
        {
            const auto& keys = imu_b->keys();
            if(keys.size() == 6u)
            {
                bool all_mapped = true;
                std::array<gtsam::Key, 6> mapped_keys{};
                for(std::size_t ki = 0; ki < 6u; ++ki)
                {
                    const auto key_it = map_b.find(keys[ki]);
                    if(key_it == map_b.end())
                    {
                        all_mapped = false;
                        break;
                    }
                    mapped_keys[ki] = key_it->second;
                }
                if(all_mapped)
                {
                    const auto rotated_pim = clonePimWithRotatedGravity(
                        imu_b->preintegratedMeasurements(), wA_T_wB.linear());
                    joint_graph.add(gtsam::CombinedImuFactor(
                        mapped_keys[0], mapped_keys[1], mapped_keys[2],
                        mapped_keys[3], mapped_keys[4], mapped_keys[5], rotated_pim));
                    continue;
                }
            }
        }
        joint_graph.add(f->rekey(map_b));
    }

    const double sigma = std::max(0.03, std::sqrt(fitness));
    joint_graph.add(gtsam::BetweenFactor<gtsam::Pose3>(
        makeSessionKey(session_a.session_id, sym_a0),
        makeSessionKey(current_session_id_, sym_b0),
        toPose3(measured_a_from_b),
        gtsam::noiseModel::Diagonal::Sigmas(gtsam::Vector6::Constant(sigma))));

    gtsam::LevenbergMarquardtParams lm_params;
    lm_params.maxIterations = 100;
    const gtsam::Values joint_opt =
        gtsam::LevenbergMarquardtOptimizer(joint_graph, joint_init, lm_params).optimize();

    if(stitched_session_b_poses)
    {
        stitched_session_b_poses->clear();
        for(const auto& kf : keyframes_)
        {
            const gtsam::Key k = makeSessionKey(current_session_id_, gtsam::Symbol('x', kf.id));
            if(joint_opt.exists(k))
            {
                stitched_session_b_poses->push_back(
                    toIsometry(joint_opt.at<gtsam::Pose3>(k)));
            }
        }
    }

    if(merge_into_active_session)
    {
        std::size_t max_id_a = 0;
        for(const auto& kfa : session_a.keyframes)
            max_id_a = std::max(max_id_a, kfa.id);
        const std::size_t offset_b = session_a.keyframes.empty() ? 0 : (max_id_a + 1);

        std::map<gtsam::Key, gtsam::Key> rekey_unified;
        for(const auto& kv : map_a)
            rekey_unified.emplace(kv.second, kv.first);
        for(const auto& kv : map_b)
        {
            const gtsam::Symbol s(kv.first);
            rekey_unified.emplace(kv.second, gtsam::Symbol(s.chr(), s.index() + offset_b));
        }

        gtsam::NonlinearFactorGraph unified_graph;
        for(const auto& f : joint_graph)
        {
            if(f)
                unified_graph.add(f->rekey(rekey_unified));
        }
        gtsam::Values unified_init;
        for(const auto kv : joint_opt)
        {
            auto it = rekey_unified.find(kv.key);
            if(it != rekey_unified.end())
                unified_init.insert(it->second, kv.value);
        }

        isam_ = gtsam::ISAM2(makeIsamParams());
        isam_.update(unified_graph, unified_init);
        optimized_estimates_ = isam_.calculateEstimate();
        graph_.resize(0);
        initial_estimates_.clear();
        session_generation_.fetch_add(1, std::memory_order_acq_rel);
        {
            std::lock_guard<std::mutex> loop_lock(loop_mutex_);
            pending_loop_jobs_.clear();
            completed_loop_batches_.clear();
        }
        for(auto& e : odom_edges_)
        {
            e.prev_id += offset_b;
            e.curr_id += offset_b;
        }
        for(auto& c : loop_constraints_)
        {
            c.source_id += offset_b;
            c.target_id += offset_b;
        }
        structural_priors_.resetSession();
        pending_remove_factor_indices_.clear();
        pending_smart_factor_slots_.clear();
        has_active_entry_anchor_ = false;
        active_entry_anchor_id_ = 0;

        std::vector<KeyFrameData> merged_kfs = session_a.keyframes;
        std::size_t max_unified_id = max_id_a;
        for(auto kfb : keyframes_)
        {
            kfb.id += offset_b;
            max_unified_id = std::max(max_unified_id, kfb.id);
            merged_kfs.push_back(std::move(kfb));
        }
        keyframes_ = std::move(merged_kfs);

        std::set<std::size_t> merged_nav;
        for(const std::size_t id : nav_augmented_ids_)
            merged_nav.insert(id + offset_b);
        nav_augmented_ids_ = std::move(merged_nav);

        current_session_id_ = session_a.session_id;
        current_world_from_session_ = session_a.world_from_session;
        if(session_a.gravity_reference_initialized)
        {
            gravity_reference_initialized_ = true;
            gravity_reference_map_ = session_a.gravity_reference_map;
        }
        else if(gravity_reference_initialized_)
        {
            gravity_reference_map_ =
                gtsam::Unit3(wA_T_wB.linear() * gravity_reference_map_.unitVector());
        }
        gravity_consensus_buffer_.clear();
        gravity_body_consensus_buffer_.clear();
        gravity_bias_node_inserted_ = false;
        gravity_init_R_wl_ = wA_T_wB.linear() * gravity_init_R_wl_;
        gravity_init_arc_len_m_ = 0.0;
        gravity_world_basis_ = gravity_init_R_wl_ * gravity_body_basis_;
        gravity_drift_streak_ = 0;
        gravity_drift_active_ = false;
        gravity_drift_latch_kfs_ = 0;
        last_valid_gravity_stamp_ = -1.0;
        gravity_drift_latch_start_stamp_ = -1.0;
        struct_consistent_streak_ = 0;
        has_last_loop_kf_ = false;
        last_loop_kf_id_ = 0;
        has_last_gravity_kf_ = false;
        last_gravity_kf_id_ = 0;
        last_gravity_arc_len_m_ = 0.0;
        gravity_att_res_ema_deg_ = 0.0;
        gravity_drift_score_ = 0.0;
        next_keyframe_id_.store(max_unified_id + 1);
        archived_sessions_.erase(archived_sessions_.begin() + archived_idx);
        ++non_odom_interventions_;
        updateMapToOdomCorrection();
        ++graph_version_;
        FL_INFO("RECOVERY", "sessions_stitched", "session="
                        << current_session_id_ << " nodes=" << keyframes_.size()
                        << " fitness=" << fitness);
    }
    return true;
}

bool PgoBackend::tryAutoCrossSessionLoop(std::size_t current_kf_idx)
{
    if(current_kf_idx >= keyframes_.size() || archived_sessions_.empty())
        return false;
    const KeyFrameData& kf_b = keyframes_[current_kf_idx];
    if(kf_b.quarantined || !kf_b.scan_context.valid)
        return false;
    if(config_.cross_session_max_attempts > 0 &&
       cross_stitch_attempts_ >= config_.cross_session_max_attempts)
        return false;
    if(config_.cross_session_stitch_cooldown_sec > 0.0 &&
       kf_b.stamp - last_cross_stitch_attempt_stamp_ < config_.cross_session_stitch_cooldown_sec)
        return false;
    last_cross_stitch_attempt_stamp_ = kf_b.stamp;
    ++cross_stitch_attempts_;

    for(std::size_t a_idx = 0; a_idx < archived_sessions_.size(); ++a_idx)
    {
        const FrozenSession& session_a = archived_sessions_[a_idx];
        std::vector<std::pair<double, std::size_t>> ring_candidates;
        ring_candidates.reserve(session_a.keyframes.size());
        for(std::size_t k = 0; k < session_a.keyframes.size(); ++k)
        {
            const KeyFrameData& kf_a = session_a.keyframes[k];
            if(kf_a.quarantined || !kf_a.scan_context.valid)
                continue;
            const double rk_dist =
                (kf_b.scan_context.ring_key - kf_a.scan_context.ring_key).norm();
            ring_candidates.emplace_back(rk_dist, k);
        }
        if(ring_candidates.empty())
            continue;
        std::sort(ring_candidates.begin(), ring_candidates.end(),
                  [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });

        const std::size_t top_k = std::min<std::size_t>(3, ring_candidates.size());
        double best_sc_dist = 1.0;
        double best_yaw = 0.0;
        std::size_t best_kfa_idx = 0;
        bool found_sc = false;
        for(std::size_t c = 0; c < top_k; ++c)
        {
            const std::size_t kfa_idx = ring_candidates[c].second;
            double yaw_a_from_b = 0.0;
            const double sc_dist = pgo::computeScanContextDistance(
                kf_b.scan_context, session_a.keyframes[kfa_idx].scan_context, yaw_a_from_b);
            if(sc_dist < best_sc_dist)
            {
                best_sc_dist = sc_dist;
                best_yaw = yaw_a_from_b;
                best_kfa_idx = kfa_idx;
                found_sc = true;
            }
        }
        if(!found_sc || best_sc_dist > config_.scan_context_dist_thresh)
            continue;

        Eigen::Isometry3d initial_a_from_b = Eigen::Isometry3d::Identity();
        initial_a_from_b.linear() =
            Eigen::AngleAxisd(best_yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        if(tryCrossSessionStitchLocked(
               a_idx, best_kfa_idx, current_kf_idx, initial_a_from_b, nullptr, true))
        {
            return true;
        }
    }
    return false;
}
