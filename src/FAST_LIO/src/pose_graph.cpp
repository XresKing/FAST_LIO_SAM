/*
This file is an extension of FAST-LIO2.
Developer: XresKing Howard <XresKing1109935337@outlook.com>


This file implements loop detection and pose graph optimization.
*/
#include "pose_graph.hpp"
#include "common_lib.h"
#include "degenerate_aware_module.hpp"
#include "ros/console.h"

#include <Eigen/src/Core/Matrix.h>
#include <Eigen/src/Geometry/Transform.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/navigation/AttitudeFactor.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>
#include <limits>
#include <mutex>
#include <memory>
#include <omp.h>
#include <pcl/point_cloud.h>
#include <small_gicp/registration/registration_result.hpp>
#include <unordered_set>
#include <utility>

#include <pcl/common/transforms.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/gicp.h>

#include <small_gicp/registration/registration_helper.hpp>
#include <small_gicp/ann/kdtree_omp.hpp>
#include <small_gicp/factors/gicp_factor.hpp>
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
}  // namespace

// 超绝构建函数
PgoBackend::PgoBackend(const PgoConfig& config) : config_(config), isam_(makeIsamParams())
{
    ;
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
}

bool PgoBackend::enqueueKeyframe(KeyFrameData keyframe)
{
    //const Eigen::Isometry3d &transform;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if(!config_.enabled || !running_.load()) return false;
        keyframe.id = next_keyframe_id_.fetch_add(1);
        keyframe_queue_.push(std::move(keyframe));
    }
    queue_cv_.notify_one();
    return true;
}

void PgoBackend::workerLoop()
{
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

        try
        {
            processKeyframe(current_keyframe);
        }
        catch (const std::exception &error)
        {
            ROS_ERROR_STREAM("[PGO] Faied to process keyframe " << current_keyframe.id << ": " << error.what());
        }
    }
}

void PgoBackend::processKeyframe(const KeyFrameData& keyframe)
{
    std::lock_guard<std::mutex> lock(graph_mutex_);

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
    const bool valid_gravity = config_.enable_gravity_factors && gravity.valid &&
        gravity.frame_id == keyframe.frontend_frame_id && gravity.samples >= 2 &&
        std::isfinite(config_.gravity_factor_sigma_deg) && config_.gravity_factor_sigma_deg >= 1.0 &&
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
        std::isfinite(config_.gravity_max_acc_norm_error) && config_.gravity_max_acc_norm_error > 0.0 &&
        std::isfinite(config_.gravity_max_acc_std) && config_.gravity_max_acc_std > 0.0 &&
        std::isfinite(config_.gravity_max_gyr_norm) && config_.gravity_max_gyr_norm > 0.0 &&
        std::abs(gravity.acc_norm_mean - G_m_s2) <= config_.gravity_max_acc_norm_error &&
        std::abs(gravity.acceleration_lidar.norm() - G_m_s2) <= config_.gravity_max_acc_norm_error &&
        gravity.acc_norm_std <= config_.gravity_max_acc_std &&
        gravity.gyr_norm_max <= config_.gravity_max_gyr_norm;
    if(!gravity_reference_initialized_ && valid_gravity)
    {
        // Establish the reference once in the graph frame, even if the first
        // accepted observation arrives after an earlier loop correction.
        gravity_reference_map_ = current_initial_pose.rotation().rotate(
            gtsam::Unit3(-gravity.acceleration_lidar.normalized()));
        gravity_reference_initialized_ = true;
    }
    if(valid_gravity && gravity_reference_initialized_)
    {
        const double sigma = config_.gravity_factor_sigma_deg / degen::kRad2Deg;
        const gtsam::Vector2 sigmas = gtsam::Vector2::Constant(sigma);
        graph_.add(gtsam::Pose3AttitudeFactor(
            current_symbol, gravity_reference_map_,
            gtsam::noiseModel::Diagonal::Sigmas(sigmas),
            gtsam::Unit3(-gravity.acceleration_lidar.normalized())));
    }
    initial_estimates_.insert(current_symbol, current_initial_pose);

    LoopConstraint best_constraint;
    bool has_verified_loop = false;
    const std::vector<std::size_t> candidate_indices = detectLoopCandidates(keyframe);
    for(const std::size_t candidate_index : candidate_indices)
    {
        LoopConstraint candidate_constraint;
        if(!verifyLoopByRegistration(keyframe, candidate_index, candidate_constraint)) 
            continue;
        if(!has_verified_loop || candidate_constraint.fitness_score < best_constraint.fitness_score)
        {
            best_constraint = candidate_constraint;
            has_verified_loop = true;
        }
    }

    if(has_verified_loop)
    {
        loop_constraints_.push_back(best_constraint);
        ROS_INFO_STREAM(ANSI_COLOR_RED "[PGO] Verified loop target_id=" 
                        << best_constraint.target_id
                        << " current_id=" << best_constraint.source_id
                        << " fitness=" << best_constraint.fitness_score
                        << " inliers=" << best_constraint.inlier_count << ANSI_COLOR_RESET);
        if(config_.enable_loop_factors)
        {
            const double sigma = std::max(0.1, std::sqrt(best_constraint.fitness_score));
            gtsam::Vector6 sigmas;
            sigmas << sigma, sigma, sigma, sigma, sigma, sigma;
            graph_.add(gtsam::BetweenFactor<gtsam::Pose3>(
                gtsam::Symbol('x', best_constraint.target_id), current_symbol, toPose3(best_constraint.relative_pose), gtsam::noiseModel::Diagonal::Sigmas(sigmas)
            ));
            ROS_INFO_STREAM("[PGO] Added loop factor " << best_constraint.target_id
                            << " -> " << best_constraint.source_id);
        }
    }

    keyframes_.push_back(keyframe);
    updateIsam();
    updateMapToOdomCorrection();
    ++graph_version_;
}

void PgoBackend::addOdomFactor(const KeyFrameData& previous,const KeyFrameData& current)
{
    const gtsam::Pose3 relative_pose = toPose3(previous.odom_pose_lidar).between(toPose3(current.odom_pose_lidar));
    const Eigen::Matrix3d world_R_imu = current.odom_pose_lidar.linear() *
                                      current.imu_T_lidar.linear().transpose();
    const pgo::Matrix6 covariance = pgo::odomCovariance(
        current.interval, current.stamp, current.frontend_frame_id,
        world_R_imu, current.imu_T_lidar, config_.odom_covariance);
    const gtsam::SharedNoiseModel noise =
        gtsam::noiseModel::Gaussian::Covariance(covariance);

    graph_.add(gtsam::BetweenFactor<gtsam::Pose3>(
        gtsam::Symbol('x', previous.id), gtsam::Symbol('x', current.id), relative_pose, noise
    ));
}

void PgoBackend::addOdomFactor(const gtsam::SharedNoiseModel &odom_noise, const KeyFrameData &previous, const KeyFrameData &current)
{
  const gtsam::Pose3 relative_pose = toPose3(previous.odom_pose_lidar).between(toPose3(current.odom_pose_lidar));
  
  //gtsam::Vector6 sigmas = Eigen::Map<const gtsam::Vector6>(sigma.data());
  
  //auto noise = calculateDynamicNoiseModel(loop_constraints_.at(graph_version_ - 1));
  graph_.add(gtsam::BetweenFactor<gtsam::Pose3>(
      gtsam::Symbol('x', previous.id), gtsam::Symbol('x', current.id), relative_pose, odom_noise
    ));
}

std::vector<std::size_t> PgoBackend::detectLoopCandidates(const KeyFrameData& current) const
{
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
        Eigen::Vector3d candidate_map_position = candidate.odom_pose_lidar.translation();
        const gtsam::Symbol candidate_symbol('x', candidate.id);
        if(optimized_estimates_.exists(candidate_symbol))
            candidate_map_position = optimized_estimates_.at<gtsam::Pose3>(candidate_symbol).translation();
        const double squared_distance = (current_map_position - candidate_map_position).squaredNorm();
        if(squared_distance <= radius_squared)
            matches.emplace_back(squared_distance, index);
    }

    std::sort(matches.begin(), matches.end(),
              [](const auto& lhs, const auto& rhs) {return lhs.first < rhs.first;}
             );
    if(matches.size() > static_cast<std::size_t>(config_.loop_candidate_num))
        matches.resize(static_cast<std::size_t>(config_.loop_candidate_num));

    std::vector<std::size_t> result;
    result.reserve(matches.size());
    for(const auto& match : matches)
        result.push_back(match.second);
    return result;
}

pcl::PointCloud<PointType>::Ptr PgoBackend::buildCandidatesSubmap(const std::size_t candidate_index) const
{
    pcl::PointCloud<PointType>::Ptr submap(new pcl::PointCloud<PointType>());
    if(candidate_index >= keyframes_.size()) return submap;

    const std::size_t half_width = static_cast<std::size_t>(std::max(0, config_.loop_submap_half_width));
    const std::size_t begin = candidate_index > half_width ? candidate_index - half_width : 0;
    const std::size_t end = std::min(keyframes_.size(), candidate_index + half_width +1);
    Eigen::Isometry3d map_from_target = keyframes_[candidate_index].odom_pose_lidar;
    const gtsam::Symbol target_symbol('x', keyframes_[candidate_index].id);
    if(optimized_estimates_.exists(target_symbol))
        map_from_target = toIsometry(optimized_estimates_.at<gtsam::Pose3>(target_symbol));

    for(std::size_t index = begin; index < end; ++index)
    {
        if(!keyframes_[index].cloud_lidar || keyframes_[index].cloud_lidar -> empty())
            continue;
        Eigen::Isometry3d map_from_lidar = map_to_odom_ * keyframes_[index].odom_pose_lidar;
        const gtsam::Symbol symbol('x', keyframes_[index].id);
        if(optimized_estimates_.exists(symbol))
            map_from_lidar = toIsometry(optimized_estimates_.at<gtsam::Pose3>(symbol));
        const Eigen::Isometry3d target_from_lidar = map_from_target.inverse() * map_from_lidar;
        submap -> reserve(submap -> size() + keyframes_[index].cloud_lidar -> size());
        for(const PointType& point_lidar : keyframes_[index].cloud_lidar -> points)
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

    if(config_.keyframe_voxel_leaf > 0.0 && !submap -> empty())
    {
        return voxelSelect(submap, config_.keyframe_voxel_leaf);
    }
    return submap;
}

bool PgoBackend::verifyLoopByRegistration(const KeyFrameData& current, const std::size_t candidate_index, LoopConstraint& constraint) const
{
    if(candidate_index >= keyframes_.size() || !current.cloud_lidar || current.cloud_lidar -> empty())
        return false;

    const KeyFrameData& candidate = keyframes_[candidate_index];
    const double t_build_0 = omp_get_wtime();
    pcl::PointCloud<PointType>::Ptr target_submap = buildCandidatesSubmap(candidate_index);
    if(target_submap -> empty())
        return false;
    const double t_build_1 = omp_get_wtime();

    Eigen::Isometry3d map_from_target = map_to_odom_ * candidate.odom_pose_lidar;
    const gtsam::Symbol target_symbol('x', candidate.id);
    if(optimized_estimates_.exists(target_symbol))
        map_from_target = toIsometry(optimized_estimates_.at<gtsam::Pose3>(target_symbol));
    const Eigen::Isometry3d initial_target_from_source = map_from_target.inverse() * map_to_odom_ * current.odom_pose_lidar;

    const double gicp_leaf = std::max(config_.gicp_voxel_leaf, config_.keyframe_voxel_leaf);
    pcl::PointCloud<PointType>::Ptr source_gicp = voxelSelect(current.cloud_lidar, gicp_leaf);
    pcl::PointCloud<PointType>::Ptr target_gicp = voxelSelect(target_submap, gicp_leaf);

    if(source_gicp -> empty() || target_gicp -> empty()) return false;

    const double t_gicp_0 = omp_get_wtime();
    auto source_native = toSmallGicpCloud(*source_gicp);
    auto target_native = toSmallGicpCloud(*target_gicp);
    small_gicp::KdTree<small_gicp::PointCloud> source_tree(source_native, small_gicp::KdTreeBuilderOMP(4));
    small_gicp::KdTree<small_gicp::PointCloud> target_native_tree(target_native, small_gicp::KdTreeBuilderOMP(4));
    small_gicp::estimate_covariances_omp(*source_native, source_tree, 20, 4);
    small_gicp::estimate_covariances_omp(*target_native, target_native_tree, 20, 4);

    small_gicp::GaussianVoxelMap target_voxelmap(1.0);
    target_voxelmap.insert(*target_native);

    small_gicp::Registration<small_gicp::GICPFactor, small_gicp::ParallelReductionOMP> reg;
    reg.criteria.rotation_eps = 2e-3;
    reg.criteria.translation_eps = 5e-4;
    reg.reduction.num_threads = 4;
    reg.rejector.max_dist_sq = config_.icp_max_correspondence * config_.icp_max_correspondence;
    reg.optimizer.max_iterations = std::max(1, config_.icp_max_iterations);
    const small_gicp::RegistrationResult result = reg.align(
        target_voxelmap, *source_native, target_voxelmap, initial_target_from_source);

    auto aligned = pcl::make_shared<pcl::PointCloud<PointType>>();
    pcl::transformPointCloud(*source_gicp, *aligned, result.T_target_source.matrix().cast<float>());
    const Eigen::Matrix4d target_from_source = result.T_target_source.matrix();
    const double t_gicp_1 = omp_get_wtime();

    int inlier_count = 0;
    double squared_error_sum = 0.0;
    if(result.converged && target_from_source.allFinite())
    {
        pcl::KdTreeFLANN<PointType> target_tree;
        target_tree.setInputCloud(target_submap);
        const double max_squared_distance = config_.icp_max_correspondence * config_.icp_max_correspondence;

        const std::size_t n_check = aligned->size();
        std::vector<int> thread_inliers(omp_get_max_threads(), 0);
        std::vector<double> thread_sq_errors(omp_get_max_threads(), 0.0);

        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            int local_inliers = 0;
            double local_sq = 0.0;
            std::vector<int> nn_idx(1);
            std::vector<float> nn_sq(1);

            #pragma omp for nowait
            for(std::size_t i = 0; i < n_check; ++i)
            {
                if(target_tree.nearestKSearch((*aligned)[i], 1, nn_idx, nn_sq) > 0 && nn_sq.front() <= max_squared_distance)
                {
                    local_sq += nn_sq.front();
                    ++local_inliers;
                }
            }
            thread_inliers[tid] = local_inliers;
            thread_sq_errors[tid] = local_sq;
        }

        for(std::size_t t = 0; t < thread_inliers.size(); ++t)
        {
            inlier_count += thread_inliers[t];
            squared_error_sum += thread_sq_errors[t];
        }
    }
    const double fitness = inlier_count > 0 ? squared_error_sum / static_cast<double>(inlier_count) : std::numeric_limits<double>::infinity();
    const double inlier_ratio = aligned->empty() ? 0.0 : static_cast<double>(inlier_count) / static_cast<double>(aligned->size());

    constraint.source_id = current.id;
    constraint.target_id = candidate.id;
    constraint.relative_pose.matrix() = target_from_source;
    constraint.fitness_score = fitness;
    constraint.inlier_count = inlier_count;

    const double t_build_ms = (t_build_1 - t_build_0) * 1000.0;
    const double t_gicp_ms = (t_gicp_1 - t_gicp_0) * 1000.0;
    ROS_INFO_STREAM(ANSI_COLOR_BLUE "[PGO] GICP candidate_id=" << candidate.id
              << " current_id=" << current.id << " converged=" << result.converged
              << " fitness=" << fitness << " inliers=" << inlier_count
              << " inlier_ratio=" << inlier_ratio
              << "\n[PGO]   submap=" << target_submap->size()
              << "pts src=" << source_gicp->size()
              << " tgt=" << target_gicp->size()
              << " build=" << t_build_ms << "ms gicp=" << t_gicp_ms << "ms"
              << "\n[PGO]   T_target_source=\n" << target_from_source << ANSI_COLOR_RESET);

    return result.converged && inlier_count >= config_.icp_min_inliers && inlier_ratio >= config_.icp_min_inlier_ratio && std::isfinite(fitness) && fitness <= config_.icp_fitness_threshold;
}

void PgoBackend::updateIsam()
{
    isam_.update(graph_, initial_estimates_);
    graph_.resize(0);
    initial_estimates_.clear();
    optimized_estimates_ = isam_.calculateEstimate();
}

void PgoBackend::updateMapToOdomCorrection()
{
  if (keyframes_.empty()) return;
  const KeyFrameData &latest = keyframes_.back();
  const gtsam::Symbol latest_symbol('x', latest.id);
  if (!optimized_estimates_.exists(latest_symbol)) return;
  const Eigen::Isometry3d map_from_lidar =
      toIsometry(optimized_estimates_.at<gtsam::Pose3>(latest_symbol));
  map_to_odom_ = map_from_lidar * latest.odom_pose_lidar.inverse();
}

bool PgoBackend::getMapToOdom(Eigen::Isometry3d &map_to_odom) const
{
  std::lock_guard<std::mutex> lock(graph_mutex_);
  if (keyframes_.empty()) return false;
  map_to_odom = map_to_odom_;
  return true;
}

bool PgoBackend::getSnapShot(PgoSnapshot& snapshot) const
{
    std::lock_guard<std::mutex> lock(graph_mutex_);
    if(keyframes_.empty() || optimized_estimates_.empty()) return false;

    snapshot.version = graph_version_;
    snapshot.map_to_odom = map_to_odom_;
    snapshot.keyframes = keyframes_;
    snapshot.loop_constraints = loop_constraints_;
    snapshot.optimized_poses.clear();
    snapshot.optimized_poses.reserve(keyframes_.size());
    for(const KeyFrameData& keyframe : keyframes_)
    {
        const gtsam::Symbol symbol('x', keyframe.id);
        if(!optimized_estimates_.exists(symbol)) return false;
        snapshot.optimized_poses.push_back(toIsometry(optimized_estimates_.at<gtsam::Pose3>(symbol)));
    }
    return true;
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

 bool PgoBackend::isKeyframe() const
 {
   return is_keyframe_;
 }
 void PgoBackend::setKeyframe(bool flg)
 {
   is_keyframe_ = flg;
 }