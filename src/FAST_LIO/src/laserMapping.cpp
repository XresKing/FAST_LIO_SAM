// This is an advanced implementation of the algorithm described in the
// following paper:
//   J. Zhang and S. Singh. LOAM: Lidar Odometry and Mapping in Real-time.
//     Robotics: Science and Systems Conference (RSS). Berkeley, CA, July 2014.

// Modifier: Livox               dev@livoxtech.com

// Copyright 2013, Ji Zhang, Carnegie Mellon University
// Further contributions copyright (c) 2016, Southwest Research Institute
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from this
//    software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
#include "laserMapping.hpp"
#include "ikdtree_map_backend.hpp"
#include "subspace_projection.hpp"
#include "voxel_select.hpp"
#include "pgo_map_io.hpp"
#include "console_log.hpp"
#include "IMU_Processing.hpp"
#include "pgo_measurements.hpp"
#include <mutex>
#include <stdexcept>
#include "diagnostic_io.hpp"
#include <chrono>
#include <filesystem>
#include <unistd.h>
#include <sensor_msgs/point_cloud2_iterator.h>

LaserMapper* LaserMapper::instance_ = nullptr;
volatile std::sig_atomic_t LaserMapper::pending_signal_ = 0;

LaserMapper::LaserMapper(ros::NodeHandle& nh)
    : nh_(nh), root_dir_(ROOT_DIR), featsFromMap_(new PointCloudXYZI()),
      feats_undistort_(new PointCloudXYZI()),
      feats_down_body_(new PointCloudXYZI()),
      feats_down_retry_body_(new PointCloudXYZI()),
      feats_down_world_(new PointCloudXYZI()),
      normvec_(new PointCloudXYZI(100000, 1)),
      laserCloudOri_(new PointCloudXYZI(100000, 1)),
      corr_normvect_(new PointCloudXYZI(100000, 1)),
      pcl_wait_save_(new PointCloudXYZI()),
      p_pre_(std::make_shared<Preprocess>()),
      p_imu_(std::make_shared<ImuProcess>())
{
    if(instance_)
        throw std::logic_error("IKFoM callback supports one active LaserMapper");
    readParameters(nh_);
    res_last_.resize(100000, 0.0f);
    point_selected_surf_.resize(100000, true);
    ensureTimingCapacity(MAXN - 1);
    initializeComponents();
    initializeFiles();
    initializeSubscribersAndPublishers(nh_);
    pending_signal_ = 0;
    instance_ = this;
}

LaserMapper::~LaserMapper()
{
    requestExit();
    sub_pcl_.shutdown();
    sub_imu_.shutdown();
    map_recovery_pose_sub_.shutdown();
    if(pgo_backend_)
        pgo_backend_ -> stop();
    writeIntegritySummary();
    if(instance_ == this)
        instance_ = nullptr;
    if(fp_pos_log_)
        fclose(fp_pos_log_);
}

void LaserMapper::requestExit()
{
    flg_exit_ = true;
    sig_buffer_.notify_all();
}

void LaserMapper::sigHandle(int sig)
{
    // Signal handlers must not call ROS logging or condition_variable methods.
    pending_signal_ = sig;
}

void LaserMapper::hShareModelWrapper(
    state_ikfom& s, esekfom::dyn_share_datastruct<double>& data)
{
    if(instance_)
        instance_ -> hShareModel(s, data);
    else
        data.valid = false;
}

void LaserMapper::ensureTimingCapacity(std::size_t index)
{
    if(index < T1_.size())
        return;
    const std::size_t size = std::max(index + 1, T1_.size() * 2);
    for(auto* values :
        {&T1_, &s_plot_, &s_plot2_, &s_plot3_, &s_plot4_, &s_plot5_, &s_plot6_,
         &s_plot7_, &s_plot8_, &s_plot9_, &s_plot10_, &s_plot11_})
        values -> resize(size, 0.0);
}

void LaserMapper::readParameters(ros::NodeHandle& nh)
{
    bool color = true, verbose = false, keyframes = true;
    double status_interval = 1.0;
    nh_.param<bool>("logging/color_en", color, true);
    nh_.param<bool>("logging/verbose_en", verbose, false);
    nh_.param<bool>("logging/keyframe_en", keyframes, true);
    nh_.param<double>("logging/status_interval_sec", status_interval, 1.0);
    fastlio_log::configure(color, verbose, keyframes, status_interval);
    nh_.param<bool>("publish/path_en", path_en_, true);
    nh_.param<bool>("publish/scan_publish_en", scan_pub_en_, true);
    nh_.param<bool>("publish/dense_publish_en", dense_pub_en_, true);
    nh_.param<bool>("publish/scan_bodyframe_pub_en", scan_body_pub_en_, true);
    nh_.param<int>("max_iteration", num_max_iterations_, 4);
    nh_.param<string>("map_file_path", map_file_path_, "");
    nh_.param<string>("common/lid_topic", lid_topic_, "/livox/lidar");
    nh_.param<string>("common/imu_topic", imu_topic_, "/livox/imu");
    nh_.param<bool>("common/time_sync_en", time_sync_en_, false);
    nh_.param<bool>("preprocess/geode_negative_point_time_en",
                    geode_negative_point_time_en_, false);
    nh_.param<double>("common/time_offset_lidar_to_imu", time_diff_lidar_to_imu_,
                      0.0);
    nh_.param<double>("filter_size_corner", filter_size_corner_min_, 0.5);
    nh_.param<double>("filter_size_surf", filter_size_surf_min_, 0.5);
    nh_.param<double>("filter_size_map", filter_size_map_min_, 0.5);
    nh_.param<double>("cube_side_length", cube_len_, 200);
    nh_.param<float>("mapping/det_range", det_range_, 300.f);
    nh_.param<double>("mapping/fov_degree", fov_deg_, 180);
    nh_.param<double>("mapping/gyr_cov", gyr_cov_, 0.1);
    nh_.param<double>("mapping/acc_cov", acc_cov_, 0.1);
    nh_.param<double>("mapping/b_gyr_cov", b_gyr_cov_, 0.0001);
    nh_.param<double>("mapping/b_acc_cov", b_acc_cov_, 0.0001);
    nh_.param<double>("preprocess/blind", p_pre_ -> blind, 0.01);
    nh_.param<int>("preprocess/lidar_type", lidar_type_, AVIA);
    nh_.param<int>("preprocess/scan_line", p_pre_ -> N_SCANS, 16);
    nh_.param<int>("preprocess/timestamp_unit", p_pre_ -> time_unit, US);
    nh_.param<int>("preprocess/scan_rate", p_pre_ -> SCAN_RATE, 10);
    nh_.param<int>("point_filter_num", p_pre_ -> point_filter_num, 2);
    nh_.param<bool>("feature_extract_enable", p_pre_ -> feature_enabled, false);
    nh_.param<bool>("runtime_pos_log_enable", runtime_pos_log_, 0);
    nh_.param<bool>("mapping/extrinsic_est_en", extrinsic_est_en_, true);
    nh_.param<bool>("mapping/starvation_retry_en", starvation_retry_en_, false);
    nh_.param<bool>("mapping/starvation_fine_retry_en", starvation_fine_retry_en_, false);
    nh_.param<int>("mapping/starvation_min_matches", starvation_min_matches_, 25);
    nh_.param<double>("mapping/starvation_retry_leaf_m", starvation_retry_leaf_m_, 0.15);
    nh_.param<int>("mapping/starvation_accept_min_matches", starvation_accept_min_matches_, 15);
    starvation_min_matches_ = std::max(5, starvation_min_matches_);
    starvation_retry_leaf_m_ = std::max(0.05, starvation_retry_leaf_m_);
    starvation_accept_min_matches_ = std::max(5, starvation_accept_min_matches_);
    nh_.param<std::string>("mapping/map_backend", map_backend_name_, "ikdtree");
    if(map_backend_name_ != "ikdtree" && map_backend_name_ != "voxel_map")
        throw std::invalid_argument("mapping/map_backend must be ikdtree or voxel_map");

    nh_.param<double>("voxel_map/voxel_size", voxel_map_cfg_.voxel_size, 0.8);
    nh_.param<int>("voxel_map/max_layer", voxel_map_cfg_.max_layer, 2);
    nh_.param<std::vector<int>>("voxel_map/min_points_for_plane",
                                voxel_map_cfg_.min_points_for_plane,
                                std::vector<int>{6, 5, 5});
    nh_.param<int>("voxel_map/max_points_size", voxel_map_cfg_.max_points_size, 50);
    nh_.param<int>("voxel_map/refit_stride", voxel_map_cfg_.refit_stride, 8);
    nh_.param<bool>("voxel_map/use_dense_insert", voxel_map_cfg_.use_dense_insert, true);
    int max_insert_pts_int = 4000;
    nh_.param<int>("voxel_map/max_insert_points", max_insert_pts_int, 4000);
    voxel_map_cfg_.max_insert_points =
        max_insert_pts_int > 0 ? static_cast<size_t>(max_insert_pts_int) : 0;
    nh_.param<std::vector<double>>("voxel_map/plane_eval_thresh",
                                   voxel_map_cfg_.plane_eval_thresh,
                                   std::vector<double>{0.01, 0.008, 0.005});
    nh_.param<std::vector<double>>("voxel_map/plane_min_lambda2",
                                   voxel_map_cfg_.plane_min_lambda2,
                                   std::vector<double>{0.003, 0.0015, 0.0005});
    nh_.param<double>("voxel_map/plane_flatness_ratio",
                      voxel_map_cfg_.plane_flatness_ratio, 0.08);
    nh_.param<bool>("voxel_map/enable_plane_merging",
                    voxel_map_cfg_.enable_plane_merging, true);
    nh_.param<double>("voxel_map/merge_angle_deg",
                      voxel_map_cfg_.merge_angle_deg, 5.0);
    nh_.param<double>("voxel_map/merge_dist_m",
                      voxel_map_cfg_.merge_dist_m, 0.06);
    nh_.param<int>("voxel_map/max_merged_points",
                   voxel_map_cfg_.max_merged_points, 300);
    nh_.param<double>("voxel_map/lidar_range_sigma",
                      voxel_map_cfg_.lidar_range_sigma, 0.02);
    nh_.param<double>("voxel_map/lidar_bearing_sigma_deg",
                      voxel_map_cfg_.lidar_bearing_sigma_deg, 0.05);
    nh_.param<double>("voxel_map/meas_sigma_floor",
                      voxel_map_cfg_.meas_sigma_floor, 0.015);
    nh_.param<double>("voxel_map/min_incidence_cos",
                      voxel_map_cfg_.min_incidence_cos, 0.12);
    nh_.param<double>("voxel_map/weight_clamp_min",
                      voxel_map_cfg_.weight_clamp_min, 0.05);
    nh_.param<double>("voxel_map/weight_clamp_max",
                      voxel_map_cfg_.weight_clamp_max, 2.0);
    nh_.param<double>("voxel_map/match_sigma_multiplier",
                      voxel_map_cfg_.match_sigma_multiplier, 3.0);
    nh_.param<double>("voxel_map/max_match_residual",
                      voxel_map_cfg_.max_match_residual, 0.50);
    nh_.param<double>("voxel_map/neighbor_boundary_ratio",
                      voxel_map_cfg_.neighbor_boundary_ratio, 0.25);
    nh_.param<bool>("voxel_map/fallback_6_neighbors",
                    voxel_map_cfg_.fallback_6_neighbors, false);
    nh_.param<double>("voxel_map/local_map_half_len",
                      voxel_map_cfg_.local_map_half_len, 150.0);
    int max_root_voxels_int = 30000;
    nh_.param<int>("voxel_map/max_root_voxels", max_root_voxels_int, 30000);
    voxel_map_cfg_.max_root_voxels =
        max_root_voxels_int > 0 ? static_cast<size_t>(max_root_voxels_int) : 0;
    nh_.param<int>("voxel_map/evict_interval_frames",
                   voxel_map_cfg_.evict_interval_frames, 20);
    nh_.param<double>("voxel_map/max_insert_pose_cov_trace",
                      voxel_map_cfg_.max_insert_pose_cov_trace, 0.0);
    nh_.param<double>("voxel_map/mu_freeze_thresh",
                      voxel_map_cfg_.mu_freeze_thresh, 0.8);
    nh_.param<double>("voxel_map/mu_cov_inflate_min_ratio",
                      voxel_map_cfg_.mu_cov_inflate_min_ratio, 0.1);
    if(voxel_map_cfg_.voxel_size <= 0.0 ||
       voxel_map_cfg_.max_layer < 0 || voxel_map_cfg_.max_layer > 3)
        throw std::invalid_argument("voxel_map/voxel_size must be > 0 and max_layer in [0, 3]");
    nh_.param<bool>("pcd_save/pcd_save_en", pcd_save_en_, false);
    nh_.param<bool>("pcd_save/pgo_pcd_save_en", pgo_pcd_save_en_, false);
    nh_.param<std::string>("pcd_save/pgo_pcd_save_path", pgo_pcd_save_path_, root_dir_ + "PCD/pgo_map.pcd");
    if(pgo_pcd_save_en_ && (pgo_pcd_save_path_.empty() || !std::filesystem::path(pgo_pcd_save_path_).is_absolute() || std::filesystem::path(pgo_pcd_save_path_).filename().empty()))
    {
        throw std::invalid_argument("pcd_save/pgo_pcd_save_path must be an absolute file path");
    }
    nh_.param<int>("pcd_save/interval", pcd_save_interval_, -1);
    nh_.param<vector<double>>("mapping/extrinsic_T", extrinT_, vector<double>());
    nh_.param<vector<double>>("mapping/extrinsic_R", extrinR_, vector<double>());
    /****
      [Degeneracy-Aware modification BEGIN: Degeneracy-Aware project syntaxes]
   */
    nh_.param<bool>(
        "degeneracy_aware_feature/degeneracy_aware_subspace_projection",
        degeneracy_params_.degeneracy_aware_subspace_projection, false);
    nh_.param<bool>("degeneracy_aware_feature/diagnostics_en",
                    degeneracy_params_.diagnostics_en, false);
    nh_.param<bool>("degeneracy_aware_feature/frontend_update_trace_en",
                    frontend_update_trace_en_, false);
    if(frontend_update_trace_en_ && !degeneracy_params_.diagnostics_en)
        FL_WARN("CONFIG", "trace_disabled", "reason=diagnostics_disabled");
    std::string map_write_mode;
    nh_.param<std::string>("mapping/map_write_protection", map_write_mode, "off");
    if(map_write_mode == "audit") map_write_mode_ = map_protection::Mode::Audit;
    else if(map_write_mode == "enforce") map_write_mode_ = map_protection::Mode::Enforce;
    else if(map_write_mode != "off")
        throw std::invalid_argument("mapping/map_write_protection must be off, audit, or enforce");
    if(map_write_mode == "audit" && !degeneracy_params_.diagnostics_en)
        throw std::invalid_argument("map_write_protection=audit requires diagnostics_en");
    nh_.param<bool>("mapping/map_write_recovery_en", map_recovery_enabled_, false);
    if(map_recovery_enabled_)
    {
        std::string topic;
        double max_angle_deg = 0.0;
        if(map_write_mode_ != map_protection::Mode::Enforce ||
           !nh_.getParam("mapping/map_write_recovery_pose_topic", topic) || topic.empty() ||
           !nh_.getParam("mapping/map_write_recovery_max_position_error_m", map_recovery_max_position_error_m_) ||
           !nh_.getParam("mapping/map_write_recovery_max_angle_error_deg", max_angle_deg) ||
           !std::isfinite(map_recovery_max_position_error_m_) || map_recovery_max_position_error_m_ <= 0.0 ||
           !std::isfinite(max_angle_deg) || max_angle_deg <= 0.0 || max_angle_deg >= 180.0)
            throw std::invalid_argument("map_write_recovery_en requires enforce, an independent pose topic and positive pose tolerances");
        map_recovery_max_angle_error_rad_ = max_angle_deg * std::acos(-1.0) / 180.0;
        // Same callback queue as LiDAR/IMU; consume only an observation received before this write.
        map_recovery_pose_sub_ = nh_.subscribe<nav_msgs::Odometry>(topic, 1,
            [this](const nav_msgs::Odometry::ConstPtr& msg) {
                std::lock_guard<std::mutex> lock(mtx_buffer_);
                map_recovery_pose_ = msg;
            });
    }
    nh_.param<double>("degeneracy_aware_feature/lambda_thresh",
                      degeneracy_params_.lambda_thresh, 0.02);
    // 未单独配置时回退到 lambda_thresh，保持旧 yaml 可用
    nh_.param<double>("degeneracy_aware_feature/lambda_thresh_trans",
                      degeneracy_params_.lambda_thresh_trans,
                      degeneracy_params_.lambda_thresh);
    nh_.param<double>("degeneracy_aware_feature/lambda_thresh_rot",
                      degeneracy_params_.lambda_thresh_rot,
                      degeneracy_params_.lambda_thresh);
    nh_.param<double>("degeneracy_aware_feature/lambda_safe_norm",
                      degeneracy_params_.lambda_safe_norm, 0.05);
    nh_.param<bool>("degeneracy_aware_feature/debug_en",
                    degeneracy_params_.debug_en, false);
    nh_.param<string>("degeneracy_aware_feature/path_to_logs",
                      degeneracy_params_.path_to_logs, "");
    nh_.param<double>("degeneracy_aware_feature/acc_quiet_thresh",
                      degeneracy_params_.acc_quiet_thresh, 0.35);
    nh_.param<double>("degeneracy_aware_feature/acc_std_thresh",
                      degeneracy_params_.acc_std_thresh, 0.25);
    nh_.param<double>("degeneracy_aware_feature/gyr_quiet_thresh",
                      degeneracy_params_.gyr_quiet_thresh, 0.15);
    nh_.param<double>("degeneracy_aware_feature/mu_thresh",
                      degeneracy_params_.mu_thresh, 0.3);
    nh_.param<bool>("degeneracy_aware_feature/legacy_h_attenuation_en",
                    degeneracy_params_.legacy_h_attenuation_en, false);
    nh_.param<bool>("degeneracy_aware_feature/mu_ieskf_decouple_en",
                    degeneracy_params_.mu_ieskf_decouple_en, false);
    nh_.param<double>("degeneracy_aware_feature/mu_pose_thresh",
                      degeneracy_params_.mu_pose_thresh, 0.0);
    nh_.param<double>("degeneracy_aware_feature/mu_min_weight",
                      degeneracy_params_.mu_min_weight, 0.02);
    nh_.param<double>("degeneracy_aware_feature/mu_bias_thresh",
                      degeneracy_params_.mu_bias_thresh, 0.0);
    nh_.param<double>("degeneracy_aware_feature/mu_vel_thresh",
                      degeneracy_params_.mu_vel_thresh, 0.0);

    nh_.param<bool>("pgo_backend/enable", pgo_config_.enabled, false);
    nh_.param<double>("pgo_backend/keyframe_distance",
                      pgo_config_.keyframe_distance, 1.0);
    nh_.param<double>("pgo_backend/keyframe_angle_deg",
                      pgo_config_.keyframe_angle_deg, 10.0);
    nh_.param<double>("pgo_backend/keyframe_max_interval",
                      pgo_config_.keyframe_max_interval, 2.0);
    nh_.param<bool>("pgo_backend/weak_direction_keyframes",
                    weak_direction_keyframes_.enabled, false);
    nh_.param<bool>("pgo_backend/dynamic_keyframe_en",
                    dynamic_keyframe_gate_.config.enabled, false);
    nh_.param<double>("pgo_backend/info_distance_thresh",
                      dynamic_keyframe_gate_.config.info_distance_thresh, 0.45);
    nh_.param<double>("pgo_backend/reference_point_count",
                      dynamic_keyframe_gate_.config.reference_point_count, 300.0);
    nh_.param<double>("pgo_backend/entropy_low_thresh",
                      dynamic_keyframe_gate_.config.entropy_low_thresh, 0.15);
    nh_.param<double>("pgo_backend/entropy_high_thresh",
                      dynamic_keyframe_gate_.config.entropy_high_thresh, 3.50);
    nh_.param<double>("pgo_backend/grad_enter_thresh",
                      dynamic_keyframe_gate_.config.grad_enter_thresh, 0.15);
    nh_.param<double>("pgo_backend/grad_exit_thresh",
                      dynamic_keyframe_gate_.config.grad_exit_thresh, 0.15);
    nh_.param<double>("pgo_backend/max_euclid_distance",
                      dynamic_keyframe_gate_.config.max_euclid_distance, 5.0);
    nh_.param<double>("pgo_backend/max_odom_cov_trace",
                      dynamic_keyframe_gate_.config.max_odom_cov_trace, 0.50);
    nh_.param<double>("pgo_backend/high_leverage_aux_info_thresh",
                      dynamic_keyframe_gate_.config.high_leverage_aux_info_thresh, 0.15);
    nh_.param<double>("pgo_backend/anchor_cooldown_sec",
                      dynamic_keyframe_gate_.config.anchor_cooldown_sec, 0.50);
    nh_.param<double>("pgo_backend/merge_cooldown_sec",
                      dynamic_keyframe_gate_.config.merge_cooldown_sec, 0.50);
    nh_.param<bool>("pgo_backend/normalize_by_effective_points",
                    dynamic_keyframe_gate_.config.normalize_by_effective_points, false);
    nh_.param<bool>("pgo_backend/use_mu_dynamic_keyframe",
                    dynamic_keyframe_gate_.config.use_mu_regime, false);
    nh_.param<double>("pgo_backend/mu_degen_thresh",
                      dynamic_keyframe_gate_.config.mu_degen_thresh,
                      degeneracy_params_.mu_thresh);
    nh_.param<double>("pgo_backend/mu_grad_enter_thresh",
                      dynamic_keyframe_gate_.config.mu_grad_enter_thresh, 1.0);
    nh_.param<double>("pgo_backend/mu_grad_exit_thresh",
                      dynamic_keyframe_gate_.config.mu_grad_exit_thresh, 1.0);
    dynamic_keyframe_gate_.config.max_time_interval = pgo_config_.keyframe_max_interval;
    nh_.param<double>("pgo_backend/keyframe_min_interval", dynamic_keyframe_gate_.config.min_time_interval, 0.3);
    dynamic_keyframe_gate_.config.laser_point_cov = LASER_POINT_COV;
    nh_.param<bool>("pgo_backend/enable_covisibility_factors", pgo_config_.enable_covisibility_factors, false);
    nh_.param<bool>("pgo_backend/enable_robust_odom", pgo_config_.enable_robust_odom, false);
    nh_.param<double>("pgo_backend/covisibility_min_interval", pgo_config_.covisibility_min_interval, 2.0);
    nh_.param<int>("pgo_backend/covisibility_max_registrations", pgo_config_.covisibility_max_registrations, 1);
    nh_.param<int>("pgo_backend/diagnostic_full_graph_interval", pgo_config_.diagnostic_full_graph_interval, 50);
    nh_.param<double>("pgo_backend/map_publish_interval", pgo_publish_interval_, 1.0);
    dynamic_keyframe_gate_.config.soft_alpha_trans = degeneracy_params_.lambda_thresh_trans;
    dynamic_keyframe_gate_.config.soft_alpha_rot = degeneracy_params_.lambda_thresh_rot;
    dynamic_keyframe_gate_.config.lambda_degen_thresh = degeneracy_params_.lambda_thresh;
    dynamic_keyframe_gate_.config.lambda_degen_thresh_trans = degeneracy_params_.lambda_thresh_trans;
    dynamic_keyframe_gate_.config.lambda_degen_thresh_rot = degeneracy_params_.lambda_thresh_rot;
    nh_.param<double>("pgo_backend/keyframe_voxel_leaf",
                      pgo_config_.keyframe_voxel_leaf, 0.4);
    nh_.param<bool>("pgo_backend/enable_loop_factors",
                    pgo_config_.enable_loop_factors, false);
    nh_.param<int>("pgo_backend/loop_min_index_gap",
                   pgo_config_.loop_min_index_gap, 50);
    nh_.param<int>("pgo_backend/loop_candidate_num",
                   pgo_config_.loop_candidate_num, 5);
    nh_.param<int>("pgo_backend/loop_nms_index_gap",
                   pgo_config_.loop_nms_index_gap, 5);
    nh_.param<int>("pgo_backend/loop_submap_half_width",
                   pgo_config_.loop_submap_half_width, 10);
    nh_.param<double>("pgo_backend/loop_min_time_gap",
                      pgo_config_.loop_min_time_gap, 30.0);
    nh_.param<double>("pgo_backend/loop_search_radius",
                      pgo_config_.loop_search_radius, 15.0);
    nh_.param<double>("pgo_backend/loop_min_travel_m",
                      pgo_config_.loop_min_travel_m, 0.0);
    nh_.param<double>("pgo_backend/loop_min_detour_ratio",
                      pgo_config_.loop_min_detour_ratio, 0.0);
    nh_.param<int>("pgo_backend/icp_max_iterations",
                   pgo_config_.icp_max_iterations, 50);
    nh_.param<int>("pgo_backend/icp_min_inliers", pgo_config_.icp_min_inliers,
                   150);
    nh_.param<double>("pgo_backend/icp_min_inlier_ratio",
                      pgo_config_.icp_min_inlier_ratio, 0.2);
    nh_.param<double>("pgo_backend/icp_max_correspondence",
                      pgo_config_.icp_max_correspondence, 1.5);
    nh_.param<double>("pgo_backend/icp_fitness_threshold",
                      pgo_config_.icp_fitness_threshold, 0.25);
    nh_.param<double>("pgo_backend/icp_fitness_voxel_ratio",
                      pgo_config_.icp_fitness_voxel_ratio, 0.0);
    nh_.param<double>("pgo_backend/gicp_voxel_leaf", pgo_config_.gicp_voxel_leaf,
                      0.3);
    nh_.param<bool>("pgo_backend/publish_global_map",
                    pgo_config_.publish_global_map, false);
    nh_.param<double>("pgo_backend/global_map_voxel_lear",
                      pgo_config_.global_map_voxel_leaf, 0.1);
    if (nh_.hasParam("pgo_backend/global_map_voxel_leaf")) {
        nh_.getParam("pgo_backend/global_map_voxel_leaf",
                     pgo_config_.global_map_voxel_leaf);
    }
    nh_.param<bool>("pgo_backend/enable_gravity_factors",
                    pgo_config_.enable_gravity_factors, false);
    nh_.param<double>("pgo_backend/gravity_factor_sigma_deg",
                      pgo_config_.gravity_factor_sigma_deg, 3.0);
    nh_.param<double>("pgo_backend/odom_degeneracy_lambda_floor",
                      pgo_config_.odom_covariance.lambda_floor, 0.04);
    nh_.param<double>("pgo_backend/odom_degeneracy_max_inflation",
                      pgo_config_.odom_covariance.max_inflation, 25.0);
    nh_.param<bool>("pgo_backend/enable_adaptive_covariance",
                    pgo_config_.odom_covariance.enabled, false);
    std::string odom_cov_mode_str = "loewner_envelope";
    nh_.param<std::string>("pgo_backend/odom_cov_mode",
                           odom_cov_mode_str, "loewner_envelope");
    pgo_config_.odom_covariance.mode = pgo::parseOdomCovarianceMode(odom_cov_mode_str);
    nh_.param<double>("pgo_backend/odom_min_point_rms_m",
                      pgo_config_.odom_covariance.min_point_rms_m, 0.015);
    nh_.param<int>("pgo_backend/odom_patch_azimuth_bins",
                   pgo_config_.odom_covariance.patch_azimuth_bins, 10);
    nh_.param<int>("pgo_backend/odom_patch_elevation_bins",
                   pgo_config_.odom_covariance.patch_elevation_bins, 6);
    nh_.param<double>("pgo_backend/odom_patch_range_base_m",
                      pgo_config_.odom_covariance.patch_range_base_m, 0.0);
    nh_.param<bool>("pgo_backend/enable_mu_coupled_covariance",
                    pgo_config_.odom_covariance.use_mu_coupled_covariance, false);
    nh_.param<double>("pgo_backend/odom_degeneracy_mu_floor",
                      pgo_config_.odom_covariance.mu_cov_floor, 0.5);
    nh_.param<double>("pgo_backend/odom_rotation_sigma",
                      pgo_config_.odom_covariance.rotation_sigma, 0.01);
    nh_.param<double>("pgo_backend/odom_translation_sigma",
                      pgo_config_.odom_covariance.translation_sigma, 0.05);
    nh_.param<double>("pgo_backend/gravity_max_imu_age",
                      pgo_config_.gravity_max_imu_age, 0.05);
    nh_.param<double>("pgo_backend/gravity_max_acc_norm_error",
                      pgo_config_.gravity_max_acc_norm_error, 0.35);
    nh_.param<double>("pgo_backend/gravity_max_acc_std",
                      pgo_config_.gravity_max_acc_std, 0.25);
    nh_.param<double>("pgo_backend/gravity_max_gyr_norm",
                      pgo_config_.gravity_max_gyr_norm, 0.15);
    nh_.param<std::string>("pgo_backend/gravity_model_mode",
                           pgo_config_.gravity_model_mode, "legacy");
    nh_.param<double>("pgo_backend/gravity_static_max_acc_err",
                      pgo_config_.gravity_static_max_acc_err, 0.25);
    nh_.param<double>("pgo_backend/gravity_static_max_acc_std",
                      pgo_config_.gravity_static_max_acc_std, 0.15);
    nh_.param<double>("pgo_backend/gravity_static_max_gyr_norm",
                      pgo_config_.gravity_static_max_gyr_norm, 0.08);
    nh_.param<double>("pgo_backend/gravity_static_max_speed_mps",
                      pgo_config_.gravity_static_max_speed_mps, 0.15);
    nh_.param<double>("pgo_backend/gravity_static_max_lin_acc_mps2",
                      pgo_config_.gravity_static_max_lin_acc_mps2, 0.30);
    nh_.param<double>("pgo_backend/gravity_dynamic_max_comp_norm_err",
                      pgo_config_.gravity_dynamic_max_comp_norm_err, 0.35);
    nh_.param<double>("pgo_backend/gravity_dynamic_max_acc_std",
                      pgo_config_.gravity_dynamic_max_acc_std, 0.60);
    nh_.param<double>("pgo_backend/gravity_dynamic_max_gyr_norm",
                      pgo_config_.gravity_dynamic_max_gyr_norm, 0.35);
    nh_.param<double>("pgo_backend/gravity_dynamic_max_lin_acc_mps2",
                      pgo_config_.gravity_dynamic_max_lin_acc_mps2, 1.50);
    nh_.param<double>("pgo_backend/gravity_dynamic_cosource_scale",
                      pgo_config_.gravity_dynamic_cosource_scale, 2.0);
    nh_.param<double>("pgo_backend/gravity_dynamic_min_sigma_deg",
                      pgo_config_.gravity_dynamic_min_sigma_deg, 4.5);
    nh_.param<bool>("pgo_backend/enable_mu_gravity_gating",
                    pgo_config_.enable_mu_gravity_gating, false);
    nh_.param<double>("pgo_backend/gravity_mu_thresh",
                      pgo_config_.gravity_mu_thresh, 1.0);
    nh_.param<double>("pgo_backend/gravity_mu_hard_cutoff",
                      pgo_config_.gravity_mu_hard_cutoff, 0.0);
    nh_.param<double>("pgo_backend/gravity_att_deadzone_deg",
                      pgo_config_.gravity_att_deadzone_deg, 1.8);
    nh_.param<int>("pgo_backend/gravity_drift_confirm_frames",
                   pgo_config_.gravity_drift_confirm_frames, 3);
    nh_.param<bool>("pgo_backend/enable_prior_arbitration",
                    pgo_config_.enable_prior_arbitration, false);
    nh_.param<double>("pgo_backend/gravity_arbitration_struct_sigma_scale",
                      pgo_config_.gravity_arbitration_struct_sigma_scale, 2.0);
    nh_.param<int>("pgo_backend/gravity_arbitration_min_plane_tracks",
                   pgo_config_.gravity_arbitration_min_plane_tracks, 2);
    nh_.param<double>("pgo_backend/gravity_arbitration_strong_drift_ratio",
                      pgo_config_.gravity_arbitration_strong_drift_ratio, 2.0);
    nh_.param<double>("pgo_backend/gravity_arb_max_struct_norm_res",
                      pgo_config_.gravity_arb_max_struct_norm_res, 0.8);
    nh_.param<double>("pgo_backend/gravity_arb_deadzone_lo_deg",
                      pgo_config_.gravity_arb_deadzone_lo_deg, 1.8);
    nh_.param<double>("pgo_backend/gravity_arb_deadzone_hi_deg",
                      pgo_config_.gravity_arb_deadzone_hi_deg, 2.6);
    nh_.param<double>("pgo_backend/gravity_arb_ema_alpha",
                      pgo_config_.gravity_arb_ema_alpha, 0.5);
    nh_.param<double>("pgo_backend/gravity_arb_min_chain_span_m",
                      pgo_config_.gravity_arb_min_chain_span_m, 4.0);
    nh_.param<int>("pgo_backend/gravity_arb_min_consistent_frames",
                   pgo_config_.gravity_arb_min_consistent_frames, 3);
    nh_.param<double>("pgo_backend/gravity_arb_max_bridge_norm_res",
                      pgo_config_.gravity_arb_max_bridge_norm_res, 1.0);
    nh_.param<int>("pgo_backend/gravity_arb_loop_window_kfs",
                   pgo_config_.gravity_arb_loop_window_kfs, 20);
    nh_.param<int>("pgo_backend/gravity_arb_max_latch_kfs",
                   pgo_config_.gravity_arb_max_latch_kfs, 50);
    nh_.param<double>("pgo_backend/gravity_huber_k_base",
                      pgo_config_.gravity_huber_k_base, 1.345);
    nh_.param<double>("pgo_backend/gravity_huber_k_drift",
                      pgo_config_.gravity_huber_k_drift, 1.345);
    nh_.param<bool>("pgo_backend/enable_bidirectional_plane_downweight",
                    pgo_config_.enable_bidirectional_plane_downweight, false);
    nh_.param<bool>("pgo_backend/enable_legacy_u_struct_cap",
                    pgo_config_.enable_legacy_u_struct_cap, false);
    nh_.param<double>("pgo_backend/plane_arb_gain",
                      pgo_config_.plane_arb_gain, 1.0);
    nh_.param<double>("pgo_backend/plane_arb_max_sigma_scale",
                      pgo_config_.plane_arb_max_sigma_scale, 3.0);
    nh_.param<double>("pgo_backend/plane_gravity_max_acc_err",
                      pgo_config_.plane_gravity_max_acc_err, 0.8);
    nh_.param<double>("pgo_backend/plane_gravity_max_acc_std",
                      pgo_config_.plane_gravity_max_acc_std, 0.8);
    nh_.param<double>("pgo_backend/plane_gravity_max_gyr_norm",
                      pgo_config_.plane_gravity_max_gyr_norm, 0.5);
    nh_.param<int>("pgo_backend/gravity_consensus_frames",
                   pgo_config_.gravity_consensus_frames, 1);
    nh_.param<double>("pgo_backend/gravity_consensus_max_spread_deg",
                      pgo_config_.gravity_consensus_max_spread_deg, 1.5);
    nh_.param<double>("pgo_backend/gravity_max_att_res_deg",
                      pgo_config_.gravity_max_att_res_deg, 0.0);
    nh_.param<double>("pgo_backend/gravity_arb_max_gap_sec",
                      pgo_config_.gravity_arb_max_gap_sec, 3.0);
    nh_.param<double>("pgo_backend/gravity_arb_ema_tau_sec",
                      pgo_config_.gravity_arb_ema_tau_sec, 2.0);
    nh_.param<double>("pgo_backend/gravity_arb_max_latch_sec",
                      pgo_config_.gravity_arb_max_latch_sec, 15.0);
    nh_.param<int>("pgo_backend/gravity_min_keyframe_gap",
                   pgo_config_.gravity_min_keyframe_gap, 0);
    nh_.param<double>("pgo_backend/gravity_min_arc_gap_m",
                      pgo_config_.gravity_min_arc_gap_m, 0.0);
    nh_.param<bool>("pgo_backend/gravity_bias_decouple_en",
                    pgo_config_.gravity_bias_decouple_en, false);
    nh_.param<double>("pgo_backend/gravity_bias_prior_sigma_deg",
                      pgo_config_.gravity_bias_prior_sigma_deg, 2.0);
    nh_.param<double>("pgo_backend/gravity_decoupled_min_sigma_deg",
                      pgo_config_.gravity_decoupled_min_sigma_deg, 0.5);
    nh_.param<double>("pgo_backend/gravity_decoupled_chi2_gate",
                      pgo_config_.gravity_decoupled_chi2_gate, 25.0);
    nh_.param<bool>("pgo_backend/enable_entry_exit_bridge",
                    pgo_config_.enable_entry_exit_bridge, false);
    nh_.param<bool>("pgo_backend/log_loop_candidates_when_disabled",
                    pgo_config_.log_loop_candidates_when_disabled, false);
    nh_.param<bool>("pgo_backend/deterministic_loop_mode",
                    pgo_config_.deterministic_loop_mode, false);
    nh_.param<bool>("pgo_backend/native_fidelity_bypass_en",
                    pgo_config_.native_fidelity_bypass_en, true);
    nh_.param<int>("pgo_backend/bypass_exit_window_kfs",
                   pgo_config_.bypass_exit_window_kfs, 10);
    nh_.param<double>("pgo_backend/bypass_exit_trans_tol_m",
                      pgo_config_.bypass_exit_trans_tol_m, 0.005);
    nh_.param<double>("pgo_backend/bypass_exit_rot_tol_deg",
                      pgo_config_.bypass_exit_rot_tol_deg, 0.15);
    nh_.param<double>("pgo_backend/bypass_identity_snap_trans_m",
                      pgo_config_.bypass_identity_snap_trans_m, 0.002);
    nh_.param<double>("pgo_backend/bypass_identity_snap_rot_deg",
                      pgo_config_.bypass_identity_snap_rot_deg, 0.05);
    nh_.param<bool>("pgo_backend/risk_limited_enabled",
                    pgo_config_.risk_limited.enabled, true);
    nh_.param<double>("pgo_backend/risk_loop_bias_fit_scale",
                      pgo_config_.risk_limited.loop_bias_fit_scale, 0.35);
    nh_.param<double>("pgo_backend/risk_loop_bias_voxel_scale",
                      pgo_config_.risk_limited.loop_bias_voxel_scale, 0.25);
    nh_.param<double>("pgo_backend/risk_loop_min_worst_eig_margin",
                      pgo_config_.risk_limited.loop_min_worst_eig_margin, 0.0);
    nh_.param<double>("pgo_backend/risk_loop_min_trace_gain",
                      pgo_config_.risk_limited.loop_min_trace_gain, 1e-5);
    nh_.param<bool>("pgo_backend/risk_enable_plane_gate",
                    pgo_config_.risk_limited.enable_plane_risk_gate, true);
    nh_.param<double>("pgo_backend/risk_plane_bias_rmse_scale",
                      pgo_config_.risk_limited.plane_bias_rmse_scale, 1.0);
    nh_.param<double>("pgo_backend/risk_plane_bias_normal_floor_deg",
                      pgo_config_.risk_limited.plane_bias_normal_floor_deg, 0.35);
    nh_.param<double>("pgo_backend/risk_plane_bias_dist_floor_m",
                      pgo_config_.risk_limited.plane_bias_dist_floor_m, 0.015);
    nh_.param<double>("pgo_backend/risk_plane_min_worst_eig_margin",
                      pgo_config_.risk_limited.plane_min_worst_eig_margin, -1e-6);
    nh_.param<bool>("pgo_backend/risk_enable_loop_rollback",
                    pgo_config_.risk_limited.enable_loop_rollback, true);
    nh_.param<double>("pgo_backend/risk_loop_rollback_max_res",
                      pgo_config_.risk_limited.loop_rollback_max_res, 25.0);
    nh_.param<double>("pgo_backend/risk_loop_rollback_max_odom_nis_ratio",
                      pgo_config_.risk_limited.loop_rollback_max_odom_nis_ratio, 3.0);
    pgo_config_.structural.risk_limited = pgo_config_.risk_limited;
    // v0.7.4 (N03 + N18): directional protection levels & localization integrity monitor.
    nh_.param<bool>("pgo_backend/integrity_enabled", integrity_config_.enabled, true);
    nh_.param<double>("pgo_backend/integrity_k_alpha", integrity_config_.k_alpha, 1.4317);
    nh_.param<double>("pgo_backend/integrity_bias_weak_m", integrity_config_.bias_weak_m, 0.25);
    nh_.param<double>("pgo_backend/integrity_bias_vert_m", integrity_config_.bias_vert_m, 0.0346);
    nh_.param<double>("pgo_backend/integrity_bias_along_m", integrity_config_.bias_along_m, 0.1887);
    nh_.param<double>("pgo_backend/integrity_bias_lat_m", integrity_config_.bias_lat_m, 0.25);
    nh_.param<double>("pgo_backend/integrity_bias_3d_m", integrity_config_.bias_3d_m, 0.25);
    nh_.param<double>("pgo_backend/integrity_fault_bias_gain", integrity_config_.fault_bias_gain, 1.5);
    nh_.param<double>("pgo_backend/integrity_alert_limit_m", integrity_config_.alert_limit_m, 2.0);
    nh_.param<double>("pgo_backend/integrity_local_alert_limit_m", integrity_config_.local_alert_limit_m, 2.0);
    nh_.param<double>("pgo_backend/integrity_hard_global_alert_limit_m", integrity_config_.hard_global_alert_limit_m, 10.0);
    nh_.param<double>("pgo_backend/integrity_max_coasting_sec", integrity_config_.max_coasting_sec, 2.0);
    nh_.param<double>("pgo_backend/integrity_max_plausible_speed_mps", integrity_config_.max_plausible_speed_mps, 25.0);
    nh_.param<double>("pgo_backend/integrity_max_plausible_accel_mps2", integrity_config_.max_plausible_accel_mps2, 40.0);
    nh_.param<int>("pgo_backend/integrity_recovery_verify_scans", integrity_config_.recovery_verify_scans, 5);
    nh_.param<int>("pgo_backend/integrity_recovery_min_matches", integrity_config_.recovery_min_matches, 25);
    integrity_config_.trust_min_score = pgo_config_.structural.supervision.trust_min_score;
    integrity_config_.trust_res_ref_m = pgo_config_.structural.supervision.trust_res_ref_m;
    integrity_config_.mu_degen_thresh = degeneracy_params_.mu_thresh;
    integrity_config_.geom_obs_trans_thresh = pgo_config_.structural.supervision.geom_obs_trans_thresh;
    integrity_monitor_.setConfig(integrity_config_);
    nh_.param<bool>("pgo_backend/enable_mu_loop_covariance",
                    pgo_config_.enable_mu_loop_covariance, false);
    nh_.param<double>("pgo_backend/loop_mu_min_thresh",
                      pgo_config_.loop_mu_min_thresh, 0.02);
    nh_.param<double>("pgo_backend/loop_cauchy_kernel_c",
                      pgo_config_.loop_cauchy_kernel_c, 0.5);
    nh_.param<double>("pgo_backend/loop_sigma_min",
                      pgo_config_.loop_sigma_min, 0.05);
    nh_.param<double>("pgo_backend/loop_sigma_max",
                      pgo_config_.loop_sigma_max, 1.0);
    nh_.param<double>("pgo_backend/loop_rot_sigma_max",
                      pgo_config_.loop_rot_sigma_max, 0.20);
    nh_.param<bool>("pgo_backend/enable_adjoint_loop_covariance",
                    pgo_config_.enable_adjoint_loop_covariance, true);
    nh_.param<bool>("pgo_backend/use_correlated_chain_cov",
                    pgo_config_.use_correlated_chain_cov, true);
    nh_.param<double>("pgo_backend/loop_cosource_sigma_scale",
                      pgo_config_.loop_cosource_sigma_scale, 1.0);
    nh_.param<double>("pgo_backend/loop_fitness_var_divisor",
                      pgo_config_.loop_fitness_var_divisor, 1.0);
    nh_.param<bool>("pgo_backend/loop_use_macro_patch_divisor",
                    pgo_config_.loop_use_macro_patch_divisor, false);
    nh_.param<bool>("pgo_backend/loop_use_equal_solid_angle_patch",
                    pgo_config_.loop_use_equal_solid_angle_patch, true);
    {
        std::string spatial_mode_str = "c2_equal_solid_angle";
        nh_.param<std::string>("pgo_backend/spatial_info_mode", spatial_mode_str, spatial_mode_str);
        pgo_config_.spatial_info.mode = pgo::parseSpatialInfoModelMode(spatial_mode_str);
    }
    nh_.param<double>("pgo_backend/spatial_info_tau_d_m",
                      pgo_config_.spatial_info.tau_d_m, 0.025);
    nh_.param<double>("pgo_backend/spatial_info_sigma_n_rad",
                      pgo_config_.spatial_info.sigma_n_rad, 0.025);
    nh_.param<double>("pgo_backend/spatial_info_map_reuse_gain",
                      pgo_config_.spatial_info.map_reuse_gain, 0.5);
    nh_.param<bool>("pgo_backend/loop_enable_consistency_gate",
                    pgo_config_.loop_enable_consistency_gate, false);
    nh_.param<double>("pgo_backend/loop_max_chi2",
                      pgo_config_.loop_max_chi2, 25.0);
    nh_.param<double>("pgo_backend/loop_min_norm_eig_ratio",
                      pgo_config_.loop_min_norm_eig_ratio, 0.0);
    nh_.param<double>("pgo_backend/loop_min_info_gain",
                      pgo_config_.loop_min_info_gain, 0.0);
    nh_.param<int>("pgo_backend/loop_cooldown_kfs",
                   pgo_config_.loop_cooldown_kfs, 0);
    nh_.param<bool>("pgo_backend/enable_scan_context_loop",
                    pgo_config_.enable_scan_context_loop, false);
    nh_.param<double>("pgo_backend/scan_context_dist_thresh",
                      pgo_config_.scan_context_dist_thresh, 0.35);
    nh_.param<double>("pgo_backend/cross_session_stitch_cooldown_sec",
                      pgo_config_.cross_session_stitch_cooldown_sec, 0.0);
    nh_.param<int>("pgo_backend/cross_session_max_attempts",
                   pgo_config_.cross_session_max_attempts, 0);
    nh_.param<std::string>("pgo_backend/structural_backend_mode",
                           pgo_config_.structural.structural_backend_mode, "gauge_free");
    nh_.param<int>("pgo_backend/reg_min_rank",
                   pgo_config_.structural.reg_min_rank, 5);
    nh_.param<double>("pgo_backend/reg_min_norm_eigenvalue",
                      pgo_config_.structural.reg_min_norm_eigenvalue, 0.5);
    nh_.param<double>("pgo_backend/reg_min_structural_gain",
                      pgo_config_.structural.reg_min_structural_gain, 0.0);
    nh_.param<int>("pgo_backend/reg_gain_window_pad_kfs",
                   pgo_config_.structural.reg_gain_window_pad_kfs, 8);
    nh_.param<bool>("pgo_backend/reg_prune_redundant_modes",
                    pgo_config_.structural.reg_prune_redundant_modes, false);
    nh_.param<bool>("pgo_backend/enable_three_quantity_gate",
                    pgo_config_.structural.supervision.enable_three_quantity_gate, false);
    nh_.param<double>("pgo_backend/geom_obs_trans_thresh",
                      pgo_config_.structural.supervision.geom_obs_trans_thresh, 0.065);
    nh_.param<double>("pgo_backend/geom_obs_rot_thresh",
                      pgo_config_.structural.supervision.geom_obs_rot_thresh, 0.015);
    nh_.param<double>("pgo_backend/mu_native_floor",
                      pgo_config_.structural.supervision.mu_native_floor, 0.30);
    nh_.param<double>("pgo_backend/trust_res_ref_m",
                      pgo_config_.structural.supervision.trust_res_ref_m, 0.030);
    nh_.param<double>("pgo_backend/trust_res_scale_m",
                      pgo_config_.structural.supervision.trust_res_scale_m, 0.030);
    nh_.param<double>("pgo_backend/trust_min_inlier_ratio",
                      pgo_config_.structural.supervision.trust_min_inlier_ratio, 0.35);
    nh_.param<double>("pgo_backend/trust_min_score",
                      pgo_config_.structural.supervision.trust_min_score, 0.35);
    nh_.param<double>("pgo_backend/plane_cosource_sigma_scale",
                      pgo_config_.structural.plane_cosource_sigma_scale, 1.0);
    nh_.param<double>("pgo_backend/bridge_cosource_sigma_scale",
                      pgo_config_.structural.bridge_cosource_sigma_scale, 1.0);
    nh_.param<bool>("pgo_backend/reg_enable_consistency_gate",
                    pgo_config_.structural.reg_enable_consistency_gate, false);
    nh_.param<double>("pgo_backend/reg_consistency_chi2_scale",
                      pgo_config_.structural.reg_consistency_chi2_scale, 1.0);
    nh_.param<double>("pgo_backend/reg_max_prior_rot_diff_deg",
                      pgo_config_.structural.reg_max_prior_rot_diff_deg, 3.0);
    nh_.param<double>("pgo_backend/reg_max_prior_trans_diff_m",
                      pgo_config_.structural.reg_max_prior_trans_diff_m, 0.20);
    nh_.param<int>("pgo_backend/max_active_plane_tracks",
                   pgo_config_.structural.max_active_plane_tracks, 16);
    nh_.param<int>("pgo_backend/max_obs_per_track",
                   pgo_config_.structural.max_obs_per_track, 10);
    nh_.param<int>("pgo_backend/max_sealed_track_poses",
                   pgo_config_.structural.max_sealed_track_poses, 8);
    nh_.param<bool>("pgo_backend/enable_plane_priors",
                    pgo_config_.structural.enable_plane_priors, false);
    nh_.param<int>("pgo_backend/max_planes_per_frame",
                   pgo_config_.structural.max_planes_per_frame, 4);
    nh_.param<double>("pgo_backend/plane_voxel_leaf_m",
                      pgo_config_.structural.plane_voxel_leaf_m, 0.6);
    nh_.param<double>("pgo_backend/plane_planarity_max",
                      pgo_config_.structural.plane_planarity_max, 0.04);
    nh_.param<int>("pgo_backend/plane_min_voxels",
                   pgo_config_.structural.plane_min_voxels, 6);
    nh_.param<int>("pgo_backend/plane_min_points",
                   pgo_config_.structural.plane_min_points, 60);
    nh_.param<double>("pgo_backend/plane_min_span_m",
                      pgo_config_.structural.plane_min_span_m, 0.8);
    nh_.param<double>("pgo_backend/plane_max_rmse_m",
                      pgo_config_.structural.plane_max_rmse_m, 0.045);
    nh_.param<double>("pgo_backend/plane_max_angle_deg",
                      pgo_config_.structural.plane_max_angle_deg, 6.0);
    nh_.param<double>("pgo_backend/plane_max_dist_m",
                      pgo_config_.structural.plane_max_dist_m, 0.15);
    nh_.param<double>("pgo_backend/plane_max_segment_arc_m",
                      pgo_config_.structural.plane_max_segment_arc_m, 8.0);
    nh_.param<bool>("pgo_backend/plane_long_horizon_striding_en",
                    pgo_config_.structural.plane_long_horizon_striding_en, false);
    nh_.param<double>("pgo_backend/plane_long_horizon_max_arc_m",
                      pgo_config_.structural.plane_long_horizon_max_arc_m, 50.0);
    nh_.param<int>("pgo_backend/plane_strided_tail_size",
                   pgo_config_.structural.plane_strided_tail_size, 4);
    {
        std::string policy_str = "weak_subspace_info";
        nh_.param<std::string>("pgo_backend/plane_thinning_policy", policy_str, policy_str);
        pgo_config_.structural.plane_thinning_policy = pgo::parsePlaneThinningPolicy(policy_str);
    }
    nh_.param<int>("pgo_backend/plane_max_gap_keyframes",
                   pgo_config_.structural.plane_max_gap_keyframes, 6);
    nh_.param<int>("pgo_backend/plane_min_track_obs",
                   pgo_config_.structural.plane_min_track_obs, 3);
    nh_.param<double>("pgo_backend/plane_normal_sigma_deg",
                      pgo_config_.structural.plane_normal_sigma_deg, 2.0);
    nh_.param<double>("pgo_backend/plane_dist_sigma_m",
                      pgo_config_.structural.plane_dist_sigma_m, 0.04);
    nh_.param<double>("pgo_backend/plane_mu_thresh",
                      pgo_config_.structural.plane_mu_thresh, 1.0);
    nh_.param<double>("pgo_backend/plane_mu_hard_cutoff",
                      pgo_config_.structural.plane_mu_hard_cutoff, 1.5);
    nh_.param<double>("pgo_backend/plane_max_obs_norm_res",
                      pgo_config_.structural.plane_max_obs_norm_res, 0.0);
    nh_.param<bool>("pgo_backend/enable_plane_subspace_mu_gate",
                    pgo_config_.structural.enable_plane_subspace_mu_gate, false);
    nh_.param<double>("pgo_backend/plane_floor_sigma_scale",
                      pgo_config_.structural.plane_floor_sigma_scale, 2.5);
    nh_.param<double>("pgo_backend/plane_dcs_c",
                      pgo_config_.structural.plane_dcs_c, 0.0);
    nh_.param<bool>("pgo_backend/enable_plane_gravity_invariance",
                    pgo_config_.structural.enable_plane_gravity_invariance, false);
    nh_.param<double>("pgo_backend/plane_gravity_base_sigma_deg",
                      pgo_config_.structural.plane_gravity_base_sigma_deg, 1.5);
    nh_.param<double>("pgo_backend/plane_gravity_scale_deg",
                      pgo_config_.structural.plane_gravity_scale_deg, 2.0);
    nh_.param<double>("pgo_backend/plane_gravity_max_inflate",
                      pgo_config_.structural.plane_gravity_max_inflate, 4.0);
    nh_.param<bool>("pgo_backend/enable_inter_segment_plane_bridge",
                    pgo_config_.structural.enable_inter_segment_plane_bridge, false);
    nh_.param<double>("pgo_backend/plane_bridge_max_angle_deg",
                      pgo_config_.structural.plane_bridge_max_angle_deg, 2.0);
    nh_.param<double>("pgo_backend/plane_bridge_max_dist_m",
                      pgo_config_.structural.plane_bridge_max_dist_m, 0.08);
    nh_.param<double>("pgo_backend/plane_bridge_normal_sigma_deg",
                      pgo_config_.structural.plane_bridge_normal_sigma_deg, 1.5);
    nh_.param<double>("pgo_backend/plane_bridge_dist_sigma_m",
                      pgo_config_.structural.plane_bridge_dist_sigma_m, 0.05);
    nh_.param<double>("pgo_backend/plane_bridge_dcs_c",
                      pgo_config_.structural.plane_bridge_dcs_c, 1.5);
    nh_.param<double>("pgo_backend/plane_bridge_max_chain_angle_deg",
                      pgo_config_.structural.plane_bridge_max_chain_angle_deg, 3.5);
    nh_.param<double>("pgo_backend/plane_bridge_max_parent_norm_res",
                      pgo_config_.structural.plane_bridge_max_parent_norm_res, 0.45);
    nh_.param<bool>("pgo_backend/plane_use_centroid_dist_matching",
                    pgo_config_.structural.plane_use_centroid_dist_matching, true);
    nh_.param<bool>("pgo_backend/plane_bridge_use_uncertainty_scale",
                    pgo_config_.structural.plane_bridge_use_uncertainty_scale, true);
    nh_.param<bool>("pgo_backend/plane_bridge_require_multi_obs",
                    pgo_config_.structural.plane_bridge_require_multi_obs, true);
    nh_.param<int>("pgo_backend/plane_residual_window_frames",
                   pgo_config_.structural.plane_residual_window_frames, 5);
    nh_.param<bool>("pgo_backend/enable_cylinder_priors",
                    pgo_config_.structural.enable_cylinder_priors, false);
    nh_.param<double>("pgo_backend/cylinder_slice_half_width_m",
                      pgo_config_.structural.cylinder_slice_half_width_m, 0.8);
    nh_.param<int>("pgo_backend/cylinder_min_points",
                   pgo_config_.structural.cylinder_min_points, 40);
    nh_.param<double>("pgo_backend/cylinder_min_radius_m",
                      pgo_config_.structural.cylinder_min_radius_m, 0.35);
    nh_.param<double>("pgo_backend/cylinder_max_radius_m",
                      pgo_config_.structural.cylinder_max_radius_m, 3.6);
    nh_.param<double>("pgo_backend/cylinder_max_rmse_m",
                      pgo_config_.structural.cylinder_max_rmse_m, 0.045);
    nh_.param<double>("pgo_backend/cylinder_min_inlier_ratio",
                      pgo_config_.structural.cylinder_min_inlier_ratio, 0.55);
    nh_.param<int>("pgo_backend/cylinder_min_sectors",
                   pgo_config_.structural.cylinder_min_sectors, 7);
    nh_.param<double>("pgo_backend/cylinder_radius_tol_m",
                      pgo_config_.structural.cylinder_radius_tol_m, 0.12);
    nh_.param<double>("pgo_backend/cylinder_max_bend_deg",
                      pgo_config_.structural.cylinder_max_bend_deg, 5.0);
    nh_.param<double>("pgo_backend/cylinder_max_segment_arc_m",
                      pgo_config_.structural.cylinder_max_segment_arc_m, 12.0);
    nh_.param<int>("pgo_backend/cylinder_max_gap_keyframes",
                   pgo_config_.structural.cylinder_max_gap_keyframes, 6);
    nh_.param<double>("pgo_backend/cylinder_pos_sigma_m",
                      pgo_config_.structural.cylinder_pos_sigma_m, 0.05);
    nh_.param<double>("pgo_backend/cylinder_dir_sigma_deg",
                      pgo_config_.structural.cylinder_dir_sigma_deg, 2.0);
    nh_.param<double>("pgo_backend/cylinder_mu_thresh",
                      pgo_config_.structural.cylinder_mu_thresh, 0.8);
    nh_.param<double>("pgo_backend/cylinder_mu_hard_cutoff",
                      pgo_config_.structural.cylinder_mu_hard_cutoff, 1.5);
    nh_.param<bool>("pgo_backend/inertial_takeover_en",
                    pgo_config_.takeover.enabled, false);
    nh_.param<int>("pgo_backend/takeover_min_healthy_matches",
                   pgo_config_.takeover.min_healthy_matches, 15);
    nh_.param<int>("pgo_backend/takeover_recovery_healthy_streak", pgo_config_.takeover.recovery_healthy_streak, 3);
    nh_.param<double>("pgo_backend/takeover_convergence_radius_m",
                      pgo_config_.takeover.convergence_radius_m, 2.5);
    nh_.param<double>("pgo_backend/takeover_exit_lambda_thresh",
                      pgo_config_.takeover.exit_lambda_thresh, 0.03);
    nh_.param<double>("pgo_backend/takeover_cauchy_kernel_c",
                      pgo_config_.takeover.cauchy_kernel_c, 0.5);
    nh_.param<int>("pgo_backend/takeover_recovery_submap_keyframes",
                   pgo_config_.takeover.recovery_submap_keyframes, 12);
    nh_.param<double>("pgo_backend/takeover_vel_prior_sigma",
                      pgo_config_.takeover.vel_prior_sigma, 0.10);
    nh_.param<bool>("pgo_backend/takeover_use_mu_subspace",
                    pgo_config_.takeover.use_mu_subspace, false);
    nh_.param<double>("pgo_backend/takeover_mu_thresh",
                      pgo_config_.takeover.mu_thresh, degeneracy_params_.mu_thresh);
    nh_.param<bool>("pgo_backend/takeover_enable_mu_starvation_guard",
                    pgo_config_.takeover.enable_mu_starvation_guard, false);
    nh_.param<double>("pgo_backend/takeover_mu_starvation_thresh",
                      pgo_config_.takeover.mu_starvation_thresh, 0.25);
    nh_.param<int>("pgo_backend/takeover_mu_starvation_max_matches",
                   pgo_config_.takeover.mu_starvation_max_matches, 60);
    nh_.param<int>("pgo_backend/takeover_exit_min_points",
                   pgo_config_.takeover.exit_min_points, 30);
    nh_.param<double>("pgo_backend/takeover_max_reset_defer_sec",
                      pgo_config_.takeover.max_reset_defer_sec, 0.5);
    nh_.param<int>("pgo_backend/takeover_post_reset_warmup_scans",
                   pgo_config_.takeover.post_reset_warmup_scans, 0);
    pgo_config_.takeover.lambda_thresh_trans = degeneracy_params_.lambda_thresh_trans;
    pgo_config_.takeover.lambda_thresh_rot = degeneracy_params_.lambda_thresh_rot;
    pgo_config_.takeover.acc_cov = acc_cov_;
    pgo_config_.takeover.gyr_cov = gyr_cov_;
    pgo_config_.takeover.b_acc_cov = b_acc_cov_;
    pgo_config_.takeover.b_gyr_cov = b_gyr_cov_;
    if(!pgo_config_.odom_covariance.valid())
    {
        FL_WARN("CONFIG", "covariance_fallback", "reason=invalid_configuration noise=baseline");
        pgo_config_.odom_covariance = pgo::CovarianceConfig();
    }
    FL_INFO("CONFIG", "loaded", "pgo=" << pgo_config_.enabled << " dynamic_keyframes=" << dynamic_keyframe_gate_.config.enabled << " takeover=" << pgo_config_.takeover.enabled << " diagnostics=" << degeneracy_params_.diagnostics_en << " verbose=" << verbose << " keyframe_log=" << keyframes << " status_interval_s=" << fastlio_log::status_interval.load());
    if(degeneracy_params_.diagnostics_en)
    {
        FL_DETAIL("CONFIG", "eigenvalue_layout", "topic=/fast_lio/eigenvalues lambda_norm=0:5 diag_norm=6:11 lambda_t=12:14 lambda_r=15:17 condition=18 length=19 residual=20 matches=21");
    }
    /****
      [Degeneracy-Aware modification END: Degeneracy-Aware project syntaxes]
   */
}

void LaserMapper::initializeComponents()
{
    if(extrinT_.size() != 3 || extrinR_.size() != 9)
        throw std::invalid_argument("mapping/extrinsic_T must have 3 entries and "
                                    "mapping/extrinsic_R must have 9 entries");
    p_pre_ -> lidar_type = lidar_type_;
    FL_INFO("LIDAR", "configured", "type=" << p_pre_ -> lidar_type);

    path_.header.stamp = ros::Time::now();
    path_.header.frame_id = "camera_init";

    fov_deg_actual_ = (fov_deg_ + 10.0) > 179.9 ? 179.9 : (fov_deg_ + 10.0);
    half_fov_cos_ = cos((fov_deg_actual_)*0.5 * PI_M / 180.0);

    featsArray_.reset(new PointCloudXYZI());

    downSizeFilterSurf_.setLeafSize(filter_size_surf_min_, filter_size_surf_min_,
                                    filter_size_surf_min_);
    downSizeFilterMap_.setLeafSize(filter_size_map_min_, filter_size_map_min_,
                                   filter_size_map_min_);
    downSizeFilterStarvation_.setLeafSize(starvation_retry_leaf_m_, starvation_retry_leaf_m_,
                                          starvation_retry_leaf_m_);

    Lidar_T_wrt_IMU_ << VEC_FROM_ARRAY(extrinT_);
    Lidar_R_wrt_IMU_ << MAT_FROM_ARRAY(extrinR_);
    p_imu_ -> set_extrinsic(Lidar_T_wrt_IMU_, Lidar_R_wrt_IMU_);
    p_imu_ -> set_gyr_cov(V3D(gyr_cov_, gyr_cov_, gyr_cov_));
    p_imu_ -> set_acc_cov(V3D(acc_cov_, acc_cov_, acc_cov_));
    p_imu_ -> set_gyr_bias_cov(V3D(b_gyr_cov_, b_gyr_cov_, b_gyr_cov_));
    p_imu_ -> set_acc_bias_cov(V3D(b_acc_cov_, b_acc_cov_, b_acc_cov_));
    p_imu_ -> lidar_type = lidar_type_;
    double epsi[23] = {0.001};
    fill(epsi, epsi + 23, 0.001);
    kf_.init_dyn_share(get_f, df_dx, df_dw, hShareModelWrapper,
                       num_max_iterations_, epsi);

    if(map_backend_name_ == "voxel_map")
    {
        map_backend_ = std::make_unique<fast_lio::VoxelPlaneMapBackend>(voxel_map_cfg_);
    }
    else
    {
        fast_lio::IkdTreeBackendConfig ikd_cfg;
        ikd_cfg.filter_size_map_min = filter_size_map_min_;
        ikd_cfg.cube_len = cube_len_;
        ikd_cfg.det_range = det_range_;
        ikd_cfg.mov_threshold = mov_threshold_;
        nh_.param<bool>("mapping/ikdtree_sync_rebuild_en", ikd_cfg.sync_rebuild_en, false);
        pgo_config_.ikdtree_sync_rebuild_en = ikd_cfg.sync_rebuild_en;
        map_backend_ = std::make_unique<fast_lio::IkdTreeMapBackend>(ikd_cfg);
    }
    FL_INFO("CONFIG", "map_backend", "backend=" << map_backend_->name());

}

void LaserMapper::initializeFiles()
{
    /*** debug record ***/
    string pos_log_dir = root_dir_ + "/Log/pos_log.txt";
    fp_pos_log_ = fopen(pos_log_dir.c_str(), "w");

    fout_pre_.open(DEBUG_FILE_DIR("mat_pre.txt"), ios::out);
    fout_out_.open(DEBUG_FILE_DIR("mat_out.txt"), ios::out);
    fout_dbg_.open(DEBUG_FILE_DIR("dbg.txt"), ios::out);
    if(fout_pre_ && fout_out_)
        FL_DETAIL("DIAGNOSTICS", "files_opened", "directory=" << ROOT_DIR);
    else
        FL_ERROR("DIAGNOSTICS", "open_failed", "directory=" << ROOT_DIR);

    if(degeneracy_params_.diagnostics_en)
    {
        const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const std::filesystem::path parent = std::filesystem::path(root_dir_) / "Log";
        std::error_code error;
        std::filesystem::create_directories(parent, error);
        for(unsigned suffix = 0; !error; ++suffix)
        {
            diagnostics_directory_ = (parent / ("run_" + std::to_string(micros) + "_" +
                std::to_string(getpid()) + "_" + std::to_string(suffix))).string();
            if(std::filesystem::create_directory(diagnostics_directory_, error)) break;
        }
        if(error)
        {
            FL_ERROR("DIAGNOSTICS", "directory_failed", "reason=" << error.message());
            diagnostics_directory_.clear();
        }
        else
        {
            pgo_config_.diagnostics_directory = diagnostics_directory_;
            if(diagnostic::open(pgo_publication_log_, diagnostics_directory_ + "/pgo_publications.csv"))
                pgo_publication_log_ << "batch,stamp,keyframes,map_published,map_points\n";
            if(diagnostic::open(online_published_log_, diagnostics_directory_ + "/online_published_poses.csv"))
                online_published_log_ << "t,x,y,z,qx,qy,qz,qw,graph_version,pub_latency_s,integrity_state,trusted,pl_3d\n";
            if(diagnostic::open(integrity_log_, diagnostics_directory_ + "/integrity_log.csv"))
                integrity_log_ << "t,frame_id,state,trusted,ieskf_committed,cloud_empty,eff_matches,coasting_s,speed_mps,mu_min,lam_t0,trust_score,sigma_weak,sigma_vert,sigma_along,sigma_lat,sigma_3d,pl_weak,pl_vert,pl_along,pl_lat,pl_3d,uw_x,uw_y,uw_z,ua_x,ua_y,ua_z,x,y,z,reason,pl_local_3d\n";
            const std::string csv = degeneracy_params_.path_to_logs.empty()
                ? diagnostics_directory_ + "/degeneracy_log.csv" : degeneracy_params_.path_to_logs;
            degeneracy_logger_.open(csv);
            if(frontend_update_trace_en_ &&
               diagnostic::open(frontend_update_log_, diagnostics_directory_ + "/frontend_update.csv"))
            {
                frontend_update_log_ << "stamp,frame_id,scan_begin,imu_samples,scan_points,downsampled_points,last_match_points,geometry_valid,mu_valid,prior_tightened";
                for(const char* stage : {"pred_", "post_"})
                {
                    diagnostic::poseHeader(frontend_update_log_, stage);
                    for(const char* field : {"vel", "bg", "ba"})
                        for(const char axis : {'x', 'y', 'z'})
                            frontend_update_log_ << ',' << stage << field << '_' << axis;
                }
                frontend_update_log_ << '\n';
            }
            std::ofstream metadata;
            if(map_write_mode_ != map_protection::Mode::Off &&
               diagnostic::open(map_write_log_, diagnostics_directory_ + "/map_write.csv"))
                map_write_log_ << "stamp,stage,frame_id,points,matched,state,evidence,would_hold,held,"
                                  "crop_called,crop_deleted,bootstrap_points,incremental_ops\n";
            if(diagnostic::open(metadata, diagnostics_directory_ + "/run_info.txt"))
            {
                metadata << "schema_version=1\nrun_directory=" << diagnostics_directory_
                         << "\nfrontend_csv=" << csv << "\nnode=" << ros::this_node::getName()
                         << "\nwall_start_unix_us=" << micros
                         << "\npose=T_parent_child; translation_m; quaternion_xyzw"
                         << "\nodom=camera_init; imu=body; graph_node=LiDAR; graph_frame=map"
                         << "\nbetween_measurement=T_from_to; tangent=[rx,ry,rz,tx,ty,tz]"
                         << "\ncovariance=row_major_6x6; rotation_rad; translation_m"
                         << "\ngravity=negative_corrected_specific_force_in_lidar; Unit3 residual_2d"
                         << "\natt_res_valid=quiet; z_grav_is_frontend_derived_not_ground_truth"
                         << "\nhistory=periodic_all_nodes_and_final_batch_after_drain"
                         << "\nmap_topic=/pgo/map; map_frame=map; map_version=published_graph_version"
                         << "\nfrontend_pcd=" << root_dir_ << "PCD/scans.pcd"
                         << "\nfrontend_pcd_frame=camera_init; pcd_is_not_optimized_map\n";
                // Capture loaded parameters (including launch overrides), plus resolved
                // defaults and sanitized backend values used by this process below.
                for(const char* key : {"common", "mapping", "preprocess", "publish", "pcd_save", "logging",
                     "degeneracy_aware_feature", "pgo_backend", "max_iteration", "point_filter_num",
                     "feature_extract_enable", "filter_size_surf", "filter_size_map",
                     "cube_side_length", "runtime_pos_log_enable", "/use_sim_time"})
                {
                    XmlRpc::XmlRpcValue value;
                    if(nh_.getParam(key, value)) metadata << "parameter " << key << '=' << value << '\n';
                }
#define LOG_EFFECTIVE(value) metadata << "effective " #value "=" << value << '\n'
                LOG_EFFECTIVE(pgo_config_.enabled);
                LOG_EFFECTIVE(pgo_config_.keyframe_distance);
                LOG_EFFECTIVE(pgo_config_.keyframe_angle_deg);
                LOG_EFFECTIVE(pgo_config_.keyframe_max_interval);
                LOG_EFFECTIVE(weak_direction_keyframes_.enabled);
                LOG_EFFECTIVE(pgo_config_.keyframe_voxel_leaf);
                LOG_EFFECTIVE(pgo_config_.enable_loop_factors);
                LOG_EFFECTIVE(pgo_config_.loop_min_index_gap);
                LOG_EFFECTIVE(pgo_config_.loop_candidate_num);
                LOG_EFFECTIVE(pgo_config_.loop_submap_half_width);
                LOG_EFFECTIVE(pgo_config_.loop_min_time_gap);
                LOG_EFFECTIVE(pgo_config_.loop_search_radius);
                LOG_EFFECTIVE(pgo_config_.loop_nms_index_gap);
                LOG_EFFECTIVE(pgo_config_.loop_min_travel_m);
                LOG_EFFECTIVE(pgo_config_.loop_min_detour_ratio);
                LOG_EFFECTIVE(pgo_config_.icp_max_iterations);
                LOG_EFFECTIVE(pgo_config_.icp_min_inliers);
                LOG_EFFECTIVE(pgo_config_.icp_min_inlier_ratio);
                LOG_EFFECTIVE(pgo_config_.icp_max_correspondence);
                LOG_EFFECTIVE(pgo_config_.icp_fitness_threshold);
                LOG_EFFECTIVE(pgo_config_.icp_fitness_voxel_ratio);
                const double effective_icp_fitness_threshold =
                    pgo_config_.effectiveIcpFitnessThreshold();
                LOG_EFFECTIVE(effective_icp_fitness_threshold);
                LOG_EFFECTIVE(pgo_config_.loop_fitness_var_divisor);
                LOG_EFFECTIVE(pgo_config_.loop_use_macro_patch_divisor);
                LOG_EFFECTIVE(pgo_config_.gicp_voxel_leaf);
                LOG_EFFECTIVE(pgo_config_.publish_global_map);
                LOG_EFFECTIVE(pgo_config_.global_map_voxel_leaf);
                LOG_EFFECTIVE(pgo_config_.enable_gravity_factors);
                LOG_EFFECTIVE(pgo_config_.gravity_factor_sigma_deg);
                LOG_EFFECTIVE(pgo_config_.gravity_bias_decouple_en);
                LOG_EFFECTIVE(pgo_config_.gravity_bias_prior_sigma_deg);
                LOG_EFFECTIVE(pgo_config_.gravity_decoupled_min_sigma_deg);
                LOG_EFFECTIVE(pgo_config_.gravity_decoupled_chi2_gate);
                LOG_EFFECTIVE(pgo_config_.odom_covariance.enabled);
                metadata << "effective pgo_config_.odom_covariance.mode="
                         << pgo::odomCovarianceModeName(pgo_config_.odom_covariance.mode) << '\n';
                LOG_EFFECTIVE(pgo_config_.odom_covariance.min_point_rms_m);
                LOG_EFFECTIVE(pgo_config_.odom_covariance.patch_azimuth_bins);
                LOG_EFFECTIVE(pgo_config_.odom_covariance.patch_elevation_bins);
                LOG_EFFECTIVE(pgo_config_.odom_covariance.patch_range_base_m);
                LOG_EFFECTIVE(pgo_config_.odom_covariance.rotation_sigma);
                LOG_EFFECTIVE(pgo_config_.odom_covariance.translation_sigma);
                LOG_EFFECTIVE(pgo_config_.odom_covariance.lambda_floor);
                LOG_EFFECTIVE(pgo_config_.odom_covariance.max_inflation);
                LOG_EFFECTIVE(pgo_config_.gravity_max_imu_age);
                LOG_EFFECTIVE(pgo_config_.gravity_max_acc_norm_error);
                LOG_EFFECTIVE(pgo_config_.gravity_max_acc_std);
                LOG_EFFECTIVE(pgo_config_.gravity_max_gyr_norm);
                LOG_EFFECTIVE(pgo_config_.structural.enable_plane_priors);
                LOG_EFFECTIVE(pgo_config_.structural.plane_mu_thresh);
                LOG_EFFECTIVE(pgo_config_.structural.plane_mu_hard_cutoff);
                LOG_EFFECTIVE(pgo_config_.structural.enable_cylinder_priors);
                LOG_EFFECTIVE(pgo_config_.structural.cylinder_mu_thresh);
                LOG_EFFECTIVE(pgo_config_.structural.cylinder_mu_hard_cutoff);
                LOG_EFFECTIVE(starvation_retry_en_);
                LOG_EFFECTIVE(starvation_fine_retry_en_);
                LOG_EFFECTIVE(starvation_min_matches_);
                LOG_EFFECTIVE(starvation_retry_leaf_m_);
                LOG_EFFECTIVE(starvation_accept_min_matches_);
                LOG_EFFECTIVE(pgo_config_.structural.plane_long_horizon_striding_en);
                LOG_EFFECTIVE(pgo_config_.structural.plane_long_horizon_max_arc_m);
                LOG_EFFECTIVE(pgo_config_.structural.plane_strided_tail_size);
                LOG_EFFECTIVE(num_max_iterations_);
                LOG_EFFECTIVE(filter_size_surf_min_);
                LOG_EFFECTIVE(filter_size_map_min_);
                LOG_EFFECTIVE(cube_len_);
                LOG_EFFECTIVE(time_sync_en_);
                LOG_EFFECTIVE(time_diff_lidar_to_imu_);
                LOG_EFFECTIVE(extrinsic_est_en_);
                LOG_EFFECTIVE(degeneracy_params_.diagnostics_en);
                LOG_EFFECTIVE(frontend_update_trace_en_);
                metadata << "effective map_write_protection=" << static_cast<int>(map_write_mode_) << '\n';
                LOG_EFFECTIVE(map_recovery_enabled_);
                LOG_EFFECTIVE(degeneracy_params_.degeneracy_aware_subspace_projection);
                LOG_EFFECTIVE(degeneracy_params_.lambda_thresh_trans);
                LOG_EFFECTIVE(degeneracy_params_.lambda_thresh_rot);
                LOG_EFFECTIVE(degeneracy_params_.lambda_safe_norm);
                LOG_EFFECTIVE(degeneracy_params_.mu_thresh);
                LOG_EFFECTIVE(degeneracy_params_.legacy_h_attenuation_en);
                LOG_EFFECTIVE(degeneracy_params_.mu_ieskf_decouple_en);
                LOG_EFFECTIVE(degeneracy_params_.mu_bias_thresh);
                LOG_EFFECTIVE(degeneracy_params_.mu_vel_thresh);
                LOG_EFFECTIVE(degeneracy_params_.acc_quiet_thresh);
                LOG_EFFECTIVE(degeneracy_params_.acc_std_thresh);
                LOG_EFFECTIVE(degeneracy_params_.gyr_quiet_thresh);
                LOG_EFFECTIVE(gyr_cov_);
                LOG_EFFECTIVE(acc_cov_);
                LOG_EFFECTIVE(b_gyr_cov_);
                LOG_EFFECTIVE(b_acc_cov_);
                LOG_EFFECTIVE(lidar_type_);
                LOG_EFFECTIVE(p_pre_->blind);
                LOG_EFFECTIVE(p_pre_->N_SCANS);
                LOG_EFFECTIVE(p_pre_->time_unit);
                LOG_EFFECTIVE(p_pre_->SCAN_RATE);
                LOG_EFFECTIVE(p_pre_->point_filter_num);
                LOG_EFFECTIVE(p_pre_->feature_enabled);
                LOG_EFFECTIVE(pcd_save_en_);
                LOG_EFFECTIVE(pgo_pcd_save_en_);
                LOG_EFFECTIVE(pgo_pcd_save_path_);
                LOG_EFFECTIVE(pcd_save_interval_);
                LOG_EFFECTIVE(scan_pub_en_);
                LOG_EFFECTIVE(dense_pub_en_);
                LOG_EFFECTIVE(scan_body_pub_en_);
                LOG_EFFECTIVE(det_range_);
                LOG_EFFECTIVE(fov_deg_);
                metadata << "effective extrinsic_T=" << Lidar_T_wrt_IMU_.transpose()
                         << "\neffective extrinsic_R=\n" << Lidar_R_wrt_IMU_ << '\n';
#undef LOG_EFFECTIVE
                diagnostic::check(metadata, "run_info.txt", true);
            }
            FL_INFO("DIAGNOSTICS", "run_created", "directory=" << diagnostics_directory_);
        }
    }
    if(pgo_config_.enabled)
        pgo_backend_ = std::make_unique<PgoBackend>(pgo_config_);
}

void LaserMapper::initializeSubscribersAndPublishers(ros::NodeHandle& nh)
{
    /*** ROS subscribe initialization ***/
    sub_pcl_ = p_pre_ -> lidar_type == AVIA
                   ? nh_.subscribe(lid_topic_, 200000,
                                   &LaserMapper::livoxPclCallback, this)
                   : nh_.subscribe(lid_topic_, 200000,
                                   &LaserMapper::standardPclCallback, this);
    sub_imu_ = nh_.subscribe(imu_topic_, 200000, &LaserMapper::imuCallback, this);
    pubLaserCloudFull_ =
        nh_.advertise<sensor_msgs::PointCloud2>("/cloud_registered", 100000);
    pubLaserCloudFull_body_ =
        nh_.advertise<sensor_msgs::PointCloud2>("/cloud_registered_body", 100000);
    pubLaserCloudEffect_ =
        nh_.advertise<sensor_msgs::PointCloud2>("/cloud_effected", 100000);
    pubLaserCloudMap_ =
        nh_.advertise<sensor_msgs::PointCloud2>("/Laser_map", 100000);
    pubOdomAftMapped_ = nh_.advertise<nav_msgs::Odometry>("/Odometry", 100000);
    pubPath_ = nh_.advertise<nav_msgs::Path>("/path", 100000);

    /****
      [Degeneracy-Aware modification BEGIN: Degeneracy-Aware project publisher]
   */
    pub_degeneracy_marker_ = nh_.advertise<visualization_msgs::Marker>(
        "/fast_lio/degeneracy_direction", 100);
    pub_eigen_values_ =
        nh_.advertise<std_msgs::Float32MultiArray>("/fast_lio/eigenvalues", 100);
    pub_health_status_ =
        nh_.advertise<std_msgs::Float32MultiArray>("/fast_lio/health_status", 100);
    if(pgo_config_.enabled)
    {
        pubPgoOdom_ = nh.advertise<nav_msgs::Odometry>("/pgo/odometry", 100);
        pubPgoPath_ = nh.advertise<nav_msgs::Path>("/pgo/path", 1, true);
        pubPgoMap_ = nh.advertise<sensor_msgs::PointCloud2>("/pgo/map", 1, true);
        pubLoopMarkers_ = nh.advertise<visualization_msgs::MarkerArray>(
            "/pgo/loop_markers", 1, true);
        pubIntegrityStatus_ = nh.advertise<std_msgs::Float64MultiArray>(
            "/pgo/integrity_status", 100);
    }
    /****
      [Degeneracy-Aware modification END: Degeneracy-Aware project publisher]
   */
}

void LaserMapper::dumpLioStateToLog(FILE* fp)
{
    if(!fp)
        return;
    V3D rot_ang(Log(state_point_.rot.toRotationMatrix()));
    fprintf(fp, "%lf ", Measures_.lidar_beg_time - first_lidar_time_);
    fprintf(fp, "%lf %lf %lf ", rot_ang(0), rot_ang(1), rot_ang(2)); // Angle
    fprintf(fp, "%lf %lf %lf ", state_point_.pos(0), state_point_.pos(1),
            state_point_.pos(2));               // Pos
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0); // omega
    fprintf(fp, "%lf %lf %lf ", state_point_.vel(0), state_point_.vel(1),
            state_point_.vel(2));               // Vel
    fprintf(fp, "%lf %lf %lf ", 0.0, 0.0, 0.0); // Acc
    fprintf(fp, "%lf %lf %lf ", state_point_.bg(0), state_point_.bg(1),
            state_point_.bg(2)); // Bias_g
    fprintf(fp, "%lf %lf %lf ", state_point_.ba(0), state_point_.ba(1),
            state_point_.ba(2)); // Bias_a
    fprintf(fp, "%lf %lf %lf ", state_point_.grav[0], state_point_.grav[1],
            state_point_.grav[2]); // Bias_a
    fprintf(fp, "\r\n");
    fflush(fp);
}

void LaserMapper::pointBodyToWorldIkfom(PointType const* const pi,
                                        PointType* const po, state_ikfom& s)
{
    V3D p_body(pi -> x, pi -> y, pi -> z);
    V3D p_global(s.rot * (s.offset_R_L_I * p_body + s.offset_T_L_I) + s.pos);

    po -> x = p_global(0);
    po -> y = p_global(1);
    po -> z = p_global(2);
    po -> intensity = pi -> intensity;
}

void LaserMapper::pointBodyToWorld(PointType const* const pi,
                                   PointType* const po)
{
    V3D p_body(pi -> x, pi -> y, pi -> z);
    V3D p_global(state_point_.rot * (state_point_.offset_R_L_I * p_body +
                                     state_point_.offset_T_L_I) +
                 state_point_.pos);

    po -> x = p_global(0);
    po -> y = p_global(1);
    po -> z = p_global(2);
    po -> intensity = pi -> intensity;
}

void LaserMapper::RGBpointBodyToWorld(PointType const* const pi,
                                      PointType* const po)
{
    V3D p_body(pi -> x, pi -> y, pi -> z);
    V3D p_global(state_point_.rot * (state_point_.offset_R_L_I * p_body +
                                     state_point_.offset_T_L_I) +
                 state_point_.pos);

    po -> x = p_global(0);
    po -> y = p_global(1);
    po -> z = p_global(2);
    po -> intensity = pi -> intensity;
}

void LaserMapper::RGBpointBodyLidarToIMU(PointType const* const pi,
                                         PointType* const po)
{
    V3D p_body_lidar(pi -> x, pi -> y, pi -> z);
    V3D p_body_imu(state_point_.offset_R_L_I * p_body_lidar +
                   state_point_.offset_T_L_I);

    po -> x = p_body_imu(0);
    po -> y = p_body_imu(1);
    po -> z = p_body_imu(2);
    po -> intensity = pi -> intensity;
}

void LaserMapper::laserMapFovSegment(const V3D& pos_LiD)
{
    kdtree_delete_time_ = 0.0;
    kdtree_delete_counter_ =
        map_backend_->segmentFov(pos_LiD, static_cast<uint32_t>(frontend_frame_id_),
                                 kdtree_delete_time_);
}

bool LaserMapper::tryResumeMapWrites()
{
    if(!map_recovery_enabled_) return false;
    const auto scan_end = ros::Time().fromSec(lidar_end_time_);
    nav_msgs::Odometry::ConstPtr observation;
    {
        std::lock_guard<std::mutex> lock(mtx_buffer_);
        if(!map_recovery_pose_) return false;
        if(map_recovery_pose_->header.stamp > scan_end) return false;
        observation = std::move(map_recovery_pose_);
        map_recovery_pose_.reset();
    }
    const auto& header = observation->header;
    if(header.stamp != scan_end || header.stamp.isZero() || header.frame_id != "camera_init" ||
       observation->child_frame_id != "lidar") return false;
    const auto& p = observation->pose.pose.position;
    const auto& q = observation->pose.pose.orientation;
    const V3D reference(p.x, p.y, p.z);
    const Eigen::Quaterniond orientation(q.w, q.x, q.y, q.z);
    const Eigen::Quaterniond estimate = state_point_.rot * state_point_.offset_R_L_I;
    if(!reference.allFinite() || !orientation.coeffs().allFinite() ||
       std::abs(orientation.norm() - 1.0) > 1e-6 || !estimate.coeffs().allFinite() ||
       std::abs(estimate.norm() - 1.0) > 1e-6) return false;
    const double position_error = (reference - pos_lid_).norm();
    const double angle_error = orientation.angularDistance(estimate);
    const bool resumed = map_write_gate_.tryResume(map_write_mode_, map_recovery_enabled_,
        position_error <= map_recovery_max_position_error_m_ && angle_error <= map_recovery_max_angle_error_rad_);
    if(resumed)
        FL_INFO("MAP", "write_resumed", "stamp=" << scan_end
                         << " position_error_m=" << position_error << " angle_error_rad=" << angle_error);
    return resumed;
}

void LaserMapper::standardPclCallback(
    const sensor_msgs::PointCloud2::ConstPtr& msg)
{
    {
        std::lock_guard<std::mutex> lock(mtx_buffer_);
        scan_count_++;
        double preprocess_start_time = omp_get_wtime();
        sensor_msgs::PointCloud2::ConstPtr input = msg;
        if(geode_negative_point_time_en_)
        {
            sensor_msgs::PointCloud2 normalized = *msg;
            double min_offset = std::numeric_limits<double>::infinity();
            sensor_msgs::PointCloud2ConstIterator<float> x_it(*msg, "x");
            sensor_msgs::PointCloud2ConstIterator<float> y_it(*msg, "y");
            sensor_msgs::PointCloud2ConstIterator<float> z_it(*msg, "z");
            sensor_msgs::PointCloud2ConstIterator<float> time_it(*msg, "time");
            const auto time_end = time_it.end();
            for(; time_it != time_end; ++x_it, ++y_it, ++z_it, ++time_it)
                if(std::isfinite(*x_it) && std::isfinite(*y_it) &&
                   std::isfinite(*z_it) && std::isfinite(*time_it))
                    min_offset = std::min(min_offset, static_cast<double>(*time_it));
            if(!std::isfinite(min_offset))
            {
                FL_ERROR_EVERY(5.0, "LIDAR", "invalid_point_times", "source=geode");
                return;
            }
            sensor_msgs::PointCloud2Iterator<float> normalized_it(normalized, "time");
            const auto normalized_end = normalized_it.end();
            for(; normalized_it != normalized_end; ++normalized_it)
                *normalized_it = static_cast<float>(*normalized_it - min_offset);
            normalized.header.stamp += ros::Duration(min_offset);
            input.reset(new sensor_msgs::PointCloud2(std::move(normalized)));
        }
        if(input -> header.stamp.toSec() < last_timestamp_lidar_)
        {
            FL_ERROR("LIDAR", "timestamp_regressed", "action=clear_buffer");
            lidar_buffer_.clear();
            time_buffer_.clear();
            lidar_pushed_ = false;
        }

        PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
        p_pre_ -> process(input, ptr);
        lidar_buffer_.push_back(ptr);
        time_buffer_.push_back(input -> header.stamp.toSec());
        last_timestamp_lidar_ = input -> header.stamp.toSec();
        ensureTimingCapacity(scan_count_);
        s_plot11_[scan_count_] = omp_get_wtime() - preprocess_start_time;
    }
    sig_buffer_.notify_all();
}

void LaserMapper::livoxPclCallback(
    const livox_ros_driver2::CustomMsg::ConstPtr& msg)
{
    {
        std::lock_guard<std::mutex> lock(mtx_buffer_);
        double preprocess_start_time = omp_get_wtime();
        scan_count_++;
        if(msg -> header.stamp.toSec() < last_timestamp_lidar_)
        {
            FL_ERROR("LIDAR", "timestamp_regressed", "action=clear_buffer");
            lidar_buffer_.clear();
            time_buffer_.clear();
            lidar_pushed_ = false;
        }
        last_timestamp_lidar_ = msg -> header.stamp.toSec();

        if(!time_sync_en_ &&
           abs(last_timestamp_imu_ - last_timestamp_lidar_) > 10.0 &&
           !imu_buffer_.empty() && !lidar_buffer_.empty())
        {
            FL_WARN_EVERY(2.0, "SYNC", "time_mismatch", "imu_stamp=" << last_timestamp_imu_ << " lidar_stamp=" << last_timestamp_lidar_);
        }

        if(time_sync_en_ && !timediff_set_flg_ &&
           abs(last_timestamp_lidar_ - last_timestamp_imu_) > 1 &&
           !imu_buffer_.empty())
        {
            timediff_set_flg_ = true;
            timediff_lidar_wrt_imu_ = last_timestamp_lidar_ + 0.1 - last_timestamp_imu_;
            FL_INFO("SYNC", "offset_set", "offset_s=" << timediff_lidar_wrt_imu_);
        }

        PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
        p_pre_ -> process(msg, ptr);
        lidar_buffer_.push_back(ptr);
        time_buffer_.push_back(last_timestamp_lidar_);

        ensureTimingCapacity(scan_count_);
        s_plot11_[scan_count_] = omp_get_wtime() - preprocess_start_time;
    }
    sig_buffer_.notify_all();
}

void LaserMapper::imuCallback(const sensor_msgs::Imu::ConstPtr& msg_in)
{
    publish_count_++;
    // cout<<"IMU got at: "<<msg_in->header.stamp.toSec()<<endl;
    sensor_msgs::Imu::Ptr msg(new sensor_msgs::Imu(*msg_in));

    msg -> header.stamp = ros::Time().fromSec(msg_in -> header.stamp.toSec() -
                                            time_diff_lidar_to_imu_);
    if(abs(timediff_lidar_wrt_imu_) > 0.1 && time_sync_en_)
    {
        msg -> header.stamp = ros::Time().fromSec(timediff_lidar_wrt_imu_ +
                                                msg_in -> header.stamp.toSec());
    }

    double timestamp = msg -> header.stamp.toSec();

    {
        std::lock_guard<std::mutex> lock(mtx_buffer_);
        if(timestamp < last_timestamp_imu_)
        {
            FL_WARN("IMU", "timestamp_regressed", "action=clear_buffer");
            imu_buffer_.clear();
        }

        last_timestamp_imu_ = timestamp;

        imu_buffer_.push_back(msg);
    }
    sig_buffer_.notify_all();
}

bool LaserMapper::syncPackages(MeasureGroup& meas)
{
    std::lock_guard<std::mutex> lock(mtx_buffer_);
    if(lidar_buffer_.empty() || imu_buffer_.empty())
    {
        return false;
    }

    /*** push a lidar scan ***/
    if(!lidar_pushed_)
    {
        meas.lidar = lidar_buffer_.front();
        meas.lidar_beg_time = time_buffer_.front();

        if(meas.lidar -> points.size() <= 1) // time too little
        {
            lidar_end_time_ = meas.lidar_beg_time + lidar_mean_scantime_;
            FL_WARN_EVERY(2.0, "LIDAR", "sparse_input", "points=" << meas.lidar -> size());
        }
        else
        {
            double max_curv_ms = 0.0;
            for(const auto& pt : meas.lidar -> points)
            {
                if(std::isfinite(pt.curvature) && pt.curvature > max_curv_ms)
                    max_curv_ms = static_cast<double>(pt.curvature);
            }
            const double scan_dt = max_curv_ms / 1000.0;
            if(scan_dt < 0.5 * lidar_mean_scantime_)
            {
                lidar_end_time_ = meas.lidar_beg_time + lidar_mean_scantime_;
            }
            else
            {
                scan_num_++;
                lidar_end_time_ = meas.lidar_beg_time + scan_dt;
                lidar_mean_scantime_ += (scan_dt - lidar_mean_scantime_) / scan_num_;
            }
        }
        if(lidar_type_ == MARSIM)
            lidar_end_time_ = meas.lidar_beg_time;

        meas.lidar_end_time = lidar_end_time_;

        lidar_pushed_ = true;
    }

    if(last_timestamp_imu_ < lidar_end_time_)
    {
        return false;
    }

    /*** push imu data, and pop from imu buffer ***/
    meas.imu.clear();
    meas.imu_after_end.reset();
    while(!imu_buffer_.empty())
    {
        const double imu_time = imu_buffer_.front() -> header.stamp.toSec();
        if(imu_time > lidar_end_time_)
            break;
        meas.imu.push_back(imu_buffer_.front());
        imu_buffer_.pop_front();
    }
    if(!imu_buffer_.empty())
    {
        meas.imu_after_end = imu_buffer_.front();
    }

    lidar_buffer_.pop_front();
    time_buffer_.pop_front();
    lidar_pushed_ = false;
    ++input_lidar_scans_;
    return true;
}

int LaserMapper::mapIncremental()
{
    feats_down_world_->resize(feats_down_size_);
    for(int i = 0; i < feats_down_size_; i++)
    {
        /* transform to world frame */
        pointBodyToWorld(&(feats_down_body_->points[i]),
                         &(feats_down_world_->points[i]));
    }

    fast_lio::MapInsertContext insert_ctx;
    insert_ctx.R_wi = state_point_.rot.toRotationMatrix();
    insert_ctx.t_wi = state_point_.pos;
    insert_ctx.R_il = state_point_.offset_R_L_I.toRotationMatrix();
    insert_ctx.t_il = state_point_.offset_T_L_I;
    insert_ctx.P_pose_post = P_pose_post_;
    insert_ctx.dense_body = feats_undistort_.get();
    insert_ctx.mu_valid = geometry_snapshot_.mu_valid;
    insert_ctx.mu_min = geometry_snapshot_.mu_valid
        ? std::max(0.0, geometry_snapshot_.mu.minCoeff())
        : 1.0;
    insert_ctx.weak_trans_dir_world = geometry_snapshot_.valid
        ? Eigen::Vector3d(state_point_.rot.toRotationMatrix() *
                          geometry_snapshot_.V_t_imu.col(0))
        : Eigen::Vector3d::Zero();
    insert_ctx.frame_id = static_cast<uint32_t>(frontend_frame_id_);
    insert_ctx.ekf_inited = flg_EKF_inited_;

    return map_backend_->insertPoints(
        *feats_down_body_, *feats_down_world_, insert_ctx,
        add_point_size_, kdtree_incremental_time_);
}

void LaserMapper::logMapWrite(const char* stage, int points, int matched, bool crop_called,
                              int bootstrap_points, int incremental_ops)
{
    if(!map_write_log_.is_open()) return;
    map_write_log_ << lidar_end_time_ << ',' << stage << ',' << frontend_frame_id_
                   << ',' << points << ',' << matched << ',' << static_cast<int>(map_write_gate_.state())
                   << ',' << static_cast<int>(map_write_gate_.evidence())
                   << ',' << map_protection::holdsMap(map_write_gate_.state())
                   << ',' << map_write_gate_.blocks(map_write_mode_)
                   << ',' << crop_called << ',' << kdtree_delete_counter_ << ',' << bootstrap_points
                   << ',' << incremental_ops << '\n';
    diagnostic::check(map_write_log_, "map_write.csv");
}

void LaserMapper::publishFrameWorld(const ros::Publisher& pubLaserCloudFull_)
{
    if(scan_pub_en_)
    {
        PointCloudXYZI::Ptr laserCloudFullRes(dense_pub_en_ ? feats_undistort_
                                                            : feats_down_body_);
        int size = laserCloudFullRes -> points.size();
        PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(size, 1));

        for(int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&laserCloudFullRes -> points[i],
                                &laserCloudWorld -> points[i]);
        }

        sensor_msgs::PointCloud2 laserCloudmsg;
        pcl::toROSMsg(*laserCloudWorld, laserCloudmsg);
        laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time_);
        laserCloudmsg.header.frame_id = "camera_init";
        pubLaserCloudFull_.publish(laserCloudmsg);
        publish_count_ -= PUBFRAME_PERIOD;
    }

    /**************** save map ****************/
    /* 1. make sure you have enough memories
  /* 2. noted that pcd save will influence the real-time performences **/
    if(pcd_save_en_)
    {
        int size = feats_undistort_ -> points.size();
        PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(size, 1));

        for(int i = 0; i < size; i++)
        {
            RGBpointBodyToWorld(&feats_undistort_ -> points[i],
                                &laserCloudWorld -> points[i]);
        }
        *pcl_wait_save_ += *laserCloudWorld;

        scan_wait_num_++;
        if(pcl_wait_save_ -> size() > 0 && pcd_save_interval_ > 0 &&
           scan_wait_num_ >= pcd_save_interval_)
        {
            pcd_index_++;
            string all_points_dir(string(string(ROOT_DIR) + "PCD/scans_") +
                                  to_string(pcd_index_) + string(".pcd"));
            pcl::PCDWriter pcd_writer;
            FL_INFO("SAVE", "frontend_chunk", "file=" << all_points_dir);
            pcd_writer.writeBinary(all_points_dir, *pcl_wait_save_);
            pcl_wait_save_ -> clear();
            scan_wait_num_ = 0;
        }
    }
}

void LaserMapper::publishFrameBody(
    const ros::Publisher& pubLaserCloudFull_body_)
{
    int size = feats_undistort_ -> points.size();
    PointCloudXYZI::Ptr laserCloudIMUBody(new PointCloudXYZI(size, 1));

    for(int i = 0; i < size; i++)
    {
        RGBpointBodyLidarToIMU(&feats_undistort_ -> points[i],
                               &laserCloudIMUBody -> points[i]);
    }

    sensor_msgs::PointCloud2 laserCloudmsg;
    pcl::toROSMsg(*laserCloudIMUBody, laserCloudmsg);
    laserCloudmsg.header.stamp = ros::Time().fromSec(lidar_end_time_);
    laserCloudmsg.header.frame_id = "body";
    pubLaserCloudFull_body_.publish(laserCloudmsg);
    publish_count_ -= PUBFRAME_PERIOD;
}

void LaserMapper::publishEffectWorld(
    const ros::Publisher& pubLaserCloudEffect_)
{
    PointCloudXYZI::Ptr laserCloudWorld(new PointCloudXYZI(effct_feat_num_, 1));
    for(int i = 0; i < effct_feat_num_; i++)
    {
        RGBpointBodyToWorld(&laserCloudOri_ -> points[i],
                            &laserCloudWorld -> points[i]);
    }
    sensor_msgs::PointCloud2 laserCloudFullRes3;
    pcl::toROSMsg(*laserCloudWorld, laserCloudFullRes3);
    laserCloudFullRes3.header.stamp = ros::Time().fromSec(lidar_end_time_);
    laserCloudFullRes3.header.frame_id = "camera_init";
    pubLaserCloudEffect_.publish(laserCloudFullRes3);
}

void LaserMapper::publishMap(const ros::Publisher& pubLaserCloudMap_)
{
    sensor_msgs::PointCloud2 laserCloudMap;
    pcl::toROSMsg(*featsFromMap_, laserCloudMap);
    laserCloudMap.header.stamp = ros::Time().fromSec(lidar_end_time_);
    laserCloudMap.header.frame_id = "camera_init";
    pubLaserCloudMap_.publish(laserCloudMap);
}

void LaserMapper::publishOdometry(const ros::Publisher& pubOdomAftMapped_)
{
    odomAftMapped_.header.frame_id = "camera_init";
    odomAftMapped_.child_frame_id = "body";
    odomAftMapped_.header.stamp = ros::Time().fromSec(
        lidar_end_time_); // ros::Time().fromSec(lidar_end_time);
    setPoseStamp(odomAftMapped_.pose);
    auto P = kf_.get_P();
    const bool degraded_or_isolated =
        nis_quarantine_active_ || map_write_gate_.blocks(map_write_mode_);
    for(int i = 0; i < 6; i++)
    {
        for(int j = 0; j < 6; ++j)
        {
            odomAftMapped_.pose.covariance[i * 6 + j] =
                (degraded_or_isolated && i == j) ? std::max(P(i, j), 1e3) : P(i, j);
        }
    }
    pubOdomAftMapped_.publish(odomAftMapped_);

    tf::Transform transform;
    tf::Quaternion q;
    transform.setOrigin(tf::Vector3(odomAftMapped_.pose.pose.position.x,
                                    odomAftMapped_.pose.pose.position.y,
                                    odomAftMapped_.pose.pose.position.z));
    q.setW(odomAftMapped_.pose.pose.orientation.w);
    q.setX(odomAftMapped_.pose.pose.orientation.x);
    q.setY(odomAftMapped_.pose.pose.orientation.y);
    q.setZ(odomAftMapped_.pose.pose.orientation.z);
    transform.setRotation(q);
    tf_broadcaster_.sendTransform(tf::StampedTransform(
        transform, odomAftMapped_.header.stamp, "camera_init", "body"));
}

void LaserMapper::publishHealthStatus(const ros::Time& stamp)
{
    if(pub_health_status_.getNumSubscribers() > 0)
    {
        std_msgs::Float32MultiArray health_msg;
        health_msg.data.resize(5);
        health_msg.data[0] = static_cast<float>(stamp.toSec());
        health_msg.data[1] = nis_quarantine_active_ ? 1.0f : 0.0f;
        health_msg.data[2] = static_cast<float>(map_write_gate_.state());
        health_msg.data[3] = geometry_metrics_.mu_valid ? static_cast<float>(geometry_metrics_.mu[0]) : -1.0f;
        health_msg.data[4] = static_cast<float>(effct_feat_num_);
        pub_health_status_.publish(health_msg);
    }
}

void LaserMapper::publishPath(const ros::Publisher& pubPath_)
{
    setPoseStamp(msg_body_pose_);
    msg_body_pose_.header.stamp = ros::Time().fromSec(lidar_end_time_);
    msg_body_pose_.header.frame_id = "camera_init";

    /*** if path is too large, the rvis will crash ***/
    path_publish_count_++;
    if(path_publish_count_ % 10 == 0)
    {
        path_.poses.push_back(msg_body_pose_);
        pubPath_.publish(path_);
    }
}

void LaserMapper::hShareModel(
    state_ikfom& s, esekfom::dyn_share_datastruct<double>& ekfom_data)
{
    double match_start = omp_get_wtime();
    pending_geo_stats_.valid = false;
    geometry_metrics_.valid = false;
    geometry_metrics_.mu_valid = false;
    geometry_snapshot_ = pgo::GeometrySnapshot();
    geometry_snapshot_.stamp = lidar_end_time_;
    geometry_snapshot_.frame_id = frontend_frame_id_;
    laserCloudOri_ -> resize(feats_down_size_);
    corr_normvect_ -> resize(feats_down_size_);
    total_residual_ = 0.0;

    fast_lio::MapMatchContext match_ctx;
    match_ctx.R_wi = s.rot.toRotationMatrix();
    match_ctx.t_wi = s.pos;
    match_ctx.R_il = s.offset_R_L_I.toRotationMatrix();
    match_ctx.t_il = s.offset_T_L_I;
    match_ctx.P_pose_curr = P_pose_honest_;
    match_ctx.converge = ekfom_data.converge;
    match_ctx.laser_point_cov = LASER_POINT_COV;

/** closest surface search and residual computation **/
#ifdef MP_EN
#pragma omp parallel for num_threads(MP_PROC_NUM)
#endif
    for(int i = 0; i < feats_down_size_; i++)
    {
        PointType& point_body = feats_down_body_ -> points[i];
        PointType& point_world = feats_down_world_ -> points[i];

        /* transform to world frame */
        V3D p_body(point_body.x, point_body.y, point_body.z);
        V3D p_global(s.rot * (s.offset_R_L_I * p_body + s.offset_T_L_I) + s.pos);
        point_world.x = p_global(0);
        point_world.y = p_global(1);
        point_world.z = p_global(2);
        point_world.intensity = point_body.intensity;

        const fast_lio::MapMatchResult match =
            map_backend_->matchPoint(static_cast<size_t>(i), p_body, p_global, match_ctx);
        if(match.valid)
        {
            point_selected_surf_[i] = true;
            normvec_->points[i].x = static_cast<float>(match.normal(0));
            normvec_->points[i].y = static_cast<float>(match.normal(1));
            normvec_->points[i].z = static_cast<float>(match.normal(2));
            normvec_->points[i].intensity = static_cast<float>(match.pd2);
            res_last_[i] = static_cast<float>(std::abs(match.pd2));
            point_match_weight_[i] = match.weight;
        }
        else
        {
            point_selected_surf_[i] = false;
            point_match_weight_[i] = 1.0;
        }
    }

    effct_feat_num_ = 0;
    match_is_weighted_ = (map_backend_name_ == "voxel_map");

    for(int i = 0; i < feats_down_size_; i++)
    {
        if(point_selected_surf_[i])
        {
            laserCloudOri_ -> points[effct_feat_num_] = feats_down_body_ -> points[i];
            corr_normvect_ -> points[effct_feat_num_] = normvec_ -> points[i];
            corr_match_weight_[effct_feat_num_] = point_match_weight_[i];
            total_residual_ += res_last_[i];
            effct_feat_num_++;
        }
    }

    laserCloudOri_ -> resize(effct_feat_num_);
    corr_normvect_ -> resize(effct_feat_num_);

    if(effct_feat_num_ < 1)
    {
        ekfom_data.valid = false;
        FL_WARN_EVERY(2.0, "FRONTEND", "no_matches", "matches=0");
        return;
    }

    res_mean_last_ = total_residual_ / effct_feat_num_;
    match_time_ += omp_get_wtime() - match_start;
    double solve_start_ = omp_get_wtime();

    /*** Computation of Measuremnt Jacobian matrix H and measurents vector ***/
    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num_, 12); // 23
    ekfom_data.h.resize(effct_feat_num_);
    double weight_sq_sum = 0.0;

    for(int i = 0; i < effct_feat_num_; i++)
    {
        const PointType& laser_p = laserCloudOri_ -> points[i];
        V3D point_this_be(laser_p.x, laser_p.y, laser_p.z);
        M3D point_be_crossmat;
        point_be_crossmat << SKEW_SYM_MATRX(point_this_be);
        V3D point_this = s.offset_R_L_I * point_this_be + s.offset_T_L_I;
        M3D point_crossmat;
        point_crossmat << SKEW_SYM_MATRX(point_this);

        /*** get the normal vector of closest surface/corner ***/
        const PointType& norm_p = corr_normvect_ -> points[i];
        V3D norm_vec(norm_p.x, norm_p.y, norm_p.z);

        /*** calculate the Measuremnt Jacobian matrix H ***/
        V3D C(s.rot.conjugate() * norm_vec);
        V3D A(point_crossmat * C);
        if(extrinsic_est_en_)
        {
            V3D B(point_be_crossmat * s.offset_R_L_I.conjugate() *
                  C); // s.rot.conjugate()*norm_vec);
            ekfom_data.h_x.block<1, 12>(i, 0) << norm_p.x, norm_p.y, norm_p.z,
                VEC_FROM_ARRAY(A), VEC_FROM_ARRAY(B), VEC_FROM_ARRAY(C);
        }
        else
        {
            ekfom_data.h_x.block<1, 12>(i, 0) << norm_p.x, norm_p.y, norm_p.z,
                VEC_FROM_ARRAY(A), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
        }

        /*** Measuremnt: distance to the closest surface/corner ***/
        ekfom_data.h(i) = -norm_p.intensity;

        if(match_is_weighted_)
        {
            const double w_i = corr_match_weight_[i];
            ekfom_data.h_x.row(i) *= w_i;
            ekfom_data.h(i) *= w_i;
            weight_sq_sum += w_i * w_i;
        }
    }
    /****
      [Degeneracy-Aware modification BEGIN: Degeneracy-Aware Subspace
     Projection] Intent: fix the map-bending problem when going through super
     long hallway
  */
    const bool legacy_geometry = degeneracy_params_.diagnostics_en ||
        degeneracy_params_.degeneracy_aware_subspace_projection ||
        (pgo_config_.enabled &&
         (pgo_config_.odom_covariance.enabled ||
          pgo_config_.enable_mu_gravity_gating ||
          pgo_config_.takeover.use_mu_subspace ||
          pgo_config_.takeover.enable_mu_starvation_guard ||
          dynamic_keyframe_gate_.config.use_mu_regime));
    const bool need_mu_projection = degeneracy_params_.mu_ieskf_decouple_en &&
        (degeneracy_params_.mu_pose_thresh > 0.0);
    const bool need_geometry_snapshot = pgo_config_.enabled &&
        (weak_direction_keyframes_.enabled ||
         dynamic_keyframe_gate_.config.enabled ||
         pgo_config_.takeover.enabled);
    pending_geo_stats_.valid = false;
    if(effct_feat_num_ >= 1 && (legacy_geometry || need_geometry_snapshot || need_mu_projection))
    {
        Eigen::Matrix<double, Eigen::Dynamic, 6> H_pose = ekfom_data.h_x.leftCols<6>();
        double sum_sq_dist = 0.0;
        for(int i = 0; i < effct_feat_num_; ++i)
        {
            const auto& point = laserCloudOri_ -> points[i];
            sum_sq_dist += (point.x * point.x + point.y * point.y + point.z * point.z);
        }
        double L_char = std::sqrt(sum_sq_dist / effct_feat_num_);
        L_char = std::max(L_char, 1.0);

        const Eigen::Matrix<double, 6, 6> G_pose = H_pose.transpose() * H_pose;
        const Eigen::Matrix3d R_wi = s.rot.toRotationMatrix();

        pending_geo_stats_.valid = true;
        pending_geo_stats_.legacy_geometry = legacy_geometry;
        pending_geo_stats_.effct_feat_num = effct_feat_num_;
        pending_geo_stats_.feats_down_size = feats_down_size_;
        pending_geo_stats_.geom_weight_sum =
            match_is_weighted_ ? std::max(weight_sq_sum, 1e-9)
                               : static_cast<double>(effct_feat_num_);
        pending_geo_stats_.weighted_res_sq_sum = ekfom_data.h.squaredNorm();
        pending_geo_stats_.L_char = L_char;
        pending_geo_stats_.mean_res =
            match_is_weighted_ ? res_mean_last_ : ekfom_data.h.cwiseAbs().mean();
        pending_geo_stats_.G_pose = G_pose;
        pending_geo_stats_.R_wi = R_wi;
        pending_geo_stats_.pos = s.pos;
        pending_geo_stats_.offset_R_L_I = s.offset_R_L_I.toRotationMatrix();
        pending_geo_stats_.offset_T_L_I = s.offset_T_L_I;

        if(need_mu_projection)
        {
            static bool warned_mu_pose_proj = false;
            if(!warned_mu_pose_proj)
            {
                FL_WARN("CONFIG", "mu_pose_projection_active", "warning=deprecated_jacobian_only_path");
                warned_mu_pose_proj = true;
            }
            Eigen::Matrix<double, 6, 6> P_mu = Eigen::Matrix<double, 6, 6>::Identity();
            if(degen::buildMuPoseProjector(G_pose,
                                           R_wi,
                                           P_pose_honest_,
                                           LASER_POINT_COV,
                                           degeneracy_params_.mu_pose_thresh,
                                           degeneracy_params_.mu_min_weight,
                                           P_mu))
            {
                ekfom_data.h_x.leftCols<6>() = H_pose * P_mu;
            }
        }
    }
    solve_time_ += omp_get_wtime() - solve_start_;
}

void LaserMapper::finalizeGeometryAnalysis()
{
    if(!pending_geo_stats_.valid)
        return;

    const double analysis_start = omp_get_wtime();
    const int eff_num = pending_geo_stats_.effct_feat_num;
    const double L_char = pending_geo_stats_.L_char;
    const Eigen::Matrix3d& R_wi = pending_geo_stats_.R_wi;
    const Eigen::Matrix<double, 6, 6>& G_pose = pending_geo_stats_.G_pose;

    Eigen::Matrix<double, 6, 6> T = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 6> T_mat = Eigen::Matrix<double, 6, 6>::Zero();
    T.topLeftCorner<3, 3>() = R_wi;
    T_mat.topLeftCorner<3, 3>() = R_wi;
    T.bottomRightCorner<3, 3>() = degen::I3 / L_char;
    T_mat.bottomRightCorner<3, 3>() = degen::I3;

    const double geom_norm =
        pending_geo_stats_.geom_weight_sum > 0.0
            ? pending_geo_stats_.geom_weight_sum
            : static_cast<double>(eff_num);
    Eigen::Matrix<double, 6, 6> A_meas = (T_mat.transpose() * G_pose * T_mat) / LASER_POINT_COV;
    A_meas = 0.5 * (A_meas + A_meas.transpose());
    Eigen::Matrix<double, 6, 6> A_geom = (T.transpose() * G_pose * T) / geom_norm;
    A_geom = 0.5 * (A_geom + A_geom.transpose());

    const Eigen::Matrix3d A_tt = A_geom.topLeftCorner<3, 3>();
    const Eigen::Matrix3d A_tr = A_geom.topRightCorner<3, 3>();
    const Eigen::Matrix3d A_rt = A_geom.bottomLeftCorner<3, 3>();
    const Eigen::Matrix3d A_rr = A_geom.bottomRightCorner<3, 3>();

    const Eigen::Matrix3d A_tt_red = degen::schurComplementPSD(A_tt, A_tr, A_rr);
    const Eigen::Matrix3d A_rr_red = degen::schurComplementPSD(A_rr, A_rt, A_tt);

    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 3, 3>> saes_trans(A_tt_red);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 3, 3>> saes_rot(A_rr_red);
    if(saes_trans.info() == Eigen::Success && saes_rot.info() == Eigen::Success &&
       A_meas.allFinite() && saes_trans.eigenvalues().allFinite() && saes_rot.eigenvalues().allFinite())
    {
        if(eff_num > 10)
        {
            geometry_snapshot_.valid = true;
            geometry_snapshot_.effective_points = eff_num;
            geometry_snapshot_.L_char = L_char;
            geometry_snapshot_.information_imu = A_meas;
            geometry_snapshot_.world_T_imu.linear() = R_wi;
            geometry_snapshot_.world_T_imu.translation() = pending_geo_stats_.pos;
            geometry_snapshot_.imu_T_lidar.linear() = pending_geo_stats_.offset_R_L_I;
            geometry_snapshot_.imu_T_lidar.translation() = pending_geo_stats_.offset_T_L_I;
            geometry_snapshot_.lambda_t = saes_trans.eigenvalues();
            geometry_snapshot_.lambda_r = saes_rot.eigenvalues();
            geometry_snapshot_.V_t_imu = saes_trans.eigenvectors();
            geometry_snapshot_.V_r_imu = saes_rot.eigenvectors();
            geometry_snapshot_.mean_residual_m = pending_geo_stats_.mean_res;
            geometry_snapshot_.inlier_ratio =
                static_cast<double>(eff_num) /
                static_cast<double>(std::max(1, pending_geo_stats_.feats_down_size));

            if(pgo_config_.enabled && pgo_config_.odom_covariance.enabled &&
               rel_odom_propagator_.isInitialized())
            {
                pgo::SpatialCorrInfoConfig scfg = pgo_config_.spatial_info;
                scfg.patch_azimuth_bins = pgo_config_.odom_covariance.patch_azimuth_bins;
                scfg.patch_elevation_bins = pgo_config_.odom_covariance.patch_elevation_bins;
                scfg.patch_range_base_m = pgo_config_.odom_covariance.patch_range_base_m;
                scfg.min_point_rms_m = pgo_config_.odom_covariance.min_point_rms_m;

                pgo::Matrix6 I_lidar_world = pgo::Matrix6::Zero();
                if(scfg.mode == pgo::SpatialInfoModelMode::C1_FixedAnglePatch)
                {
                    patch_key_scratch_.clear();
                    patch_key_scratch_.reserve(static_cast<std::size_t>(eff_num));
                    for(int i = 0; i < eff_num; ++i)
                    {
                        const auto& pt = laserCloudOri_->points[i];
                        if(std::isfinite(pt.x) && std::isfinite(pt.y) && std::isfinite(pt.z))
                        {
                            patch_key_scratch_.push_back(
                                pgo::RelativeOdomPropagator::sphericalPatchKey(
                                    pt.x, pt.y, pt.z,
                                    scfg.patch_azimuth_bins, scfg.patch_elevation_bins,
                                    scfg.patch_range_base_m));
                        }
                    }
                    int occupied_patches = 1;
                    if(!patch_key_scratch_.empty())
                    {
                        std::sort(patch_key_scratch_.begin(), patch_key_scratch_.end());
                        occupied_patches = static_cast<int>(
                            std::unique(patch_key_scratch_.begin(), patch_key_scratch_.end()) -
                            patch_key_scratch_.begin());
                    }
                    pending_geo_stats_.occupied_patches = occupied_patches;
                    I_lidar_world =
                        pgo::RelativeOdomPropagator::computeEmpiricalBayesFisherWorld(
                            G_pose,
                            R_wi,
                            eff_num,
                            occupied_patches,
                            pending_geo_stats_.weighted_res_sq_sum,
                            pending_geo_stats_.geom_weight_sum,
                            scfg.min_point_rms_m);
                }
                else
                {
                    // M4 (v0.7.1): Read-only side branch pairing laserCloudOri_ (p_body) with
                    // corr_normvect_ (world normal n_w & residual pd2). Zero edits to IESKF!
                    const Eigen::Vector3d t_wi = pending_geo_stats_.pos;
                    const Eigen::Matrix3d R_il = pending_geo_stats_.offset_R_L_I;
                    const Eigen::Vector3d t_il = pending_geo_stats_.offset_T_L_I;
                    const int max_m = std::min(
                        eff_num,
                        static_cast<int>(std::min(laserCloudOri_->size(), corr_normvect_->size())));
                    spatial_matches_scratch_.clear();
                    spatial_matches_scratch_.reserve(static_cast<std::size_t>(std::max(0, max_m)));
                    for(int i = 0; i < max_m; ++i)
                    {
                        const auto& pt_b = laserCloudOri_->points[i];
                        const auto& nm_w = corr_normvect_->points[i];
                        if(!std::isfinite(pt_b.x) || !std::isfinite(pt_b.y) || !std::isfinite(pt_b.z) ||
                           !std::isfinite(nm_w.x) || !std::isfinite(nm_w.y) || !std::isfinite(nm_w.z))
                            continue;
                        pgo::SpatialPointMatch sp;
                        const Eigen::Vector3d p_body(pt_b.x, pt_b.y, pt_b.z);
                        sp.r_world = R_wi * (R_il * p_body + t_il);
                        sp.p_world = sp.r_world + t_wi;
                        sp.n_world = Eigen::Vector3d(nm_w.x, nm_w.y, nm_w.z);
                        sp.residual_m = std::isfinite(nm_w.intensity) ? std::abs(nm_w.intensity) : 0.0;
                        sp.weight = match_is_weighted_ ? corr_match_weight_[i] : 1.0;
                        spatial_matches_scratch_.push_back(sp);
                    }
                    const pgo::SpatialCorrInfoResult sc_res = spatial_corr_estimator_.evaluate(
                        spatial_matches_scratch_,
                        scfg,
                        frontend_frame_id_,
                        R_wi,
                        &G_pose,
                        pending_geo_stats_.weighted_res_sq_sum,
                        pending_geo_stats_.geom_weight_sum);
                    pending_geo_stats_.occupied_patches = std::max(1, sc_res.occupied_patches);
                    I_lidar_world = sc_res.I_world;
                }
                rel_odom_propagator_.updateLidarFisher(I_lidar_world);
            }
        }
    }
    if(!pending_geo_stats_.legacy_geometry)
    {
        geometry_snapshot_.regime = pgo::classifySupervisionRegime(
            geometry_snapshot_,
            pgo_config_.structural.supervision,
            &geometry_snapshot_.meas_trust_score);
        solve_time_ += omp_get_wtime() - analysis_start;
        return;
    }

    const Eigen::Matrix<double, 6, 6>& P_pose = P_pose_honest_;
    Eigen::Matrix<double, 6, 6> A_prior =
        T_mat.transpose() * (P_pose + degen::EPS * degen::I6).inverse() * T_mat;
    A_prior = 0.5 * (A_prior + A_prior.transpose());
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> gsae(
        A_meas, A_prior);
    const Eigen::Matrix<double, 6, 1> mu = gsae.eigenvalues();
    const Eigen::Matrix<double, 6, 6> V = gsae.eigenvectors();

    geometry_metrics_.V = V;
    geometry_metrics_.Lambda_body = A_meas;
    Eigen::Map<Eigen::Matrix<double, 6, 1>>(geometry_metrics_.mu) = mu;
    if(gsae.info() == Eigen::Success && mu.allFinite() && V.allFinite() && A_prior.allFinite())
    {
        geometry_snapshot_.mu_valid = true;
        geometry_snapshot_.mu = mu;
        geometry_snapshot_.V_mu = V;
        geometry_snapshot_.A_prior_imu = A_prior;
    }
    geometry_metrics_.mu_valid = geometry_snapshot_.mu_valid;
    geometry_snapshot_.regime = pgo::classifySupervisionRegime(
        geometry_snapshot_,
        pgo_config_.structural.supervision,
        &geometry_snapshot_.meas_trust_score);

    const double lambda_t_min = saes_trans.eigenvalues()(0);
    const double lambda_r_min = saes_rot.eigenvalues()(0);
    const Eigen::Vector3d v_t_min = saes_trans.eigenvectors().col(0);
    const Eigen::Vector3d v_r_min = saes_rot.eigenvectors().col(0);

    geometry_metrics_.L_char = L_char;
    geometry_metrics_.effect_feat_num = eff_num;
    geometry_metrics_.mean_res = pending_geo_stats_.mean_res;
    if(degeneracy_params_.diagnostics_en || degeneracy_params_.debug_en)
    {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> saes(A_geom);
        g_eigenvalues_ = saes.eigenvalues();
        g_eigenvectors_ = saes.eigenvectors();
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> saes_raw(G_pose);
        for(int k = 0; k < 6; ++k)
        {
            geometry_metrics_.lambda_raw[k] = saes_raw.eigenvalues()(k);
            geometry_metrics_.lambda_norm[k] = g_eigenvalues_(k);
            geometry_metrics_.diag_norm[k] = A_geom(k, k);
        }
        geometry_metrics_.cond_norm = g_eigenvalues_(5) / std::max(g_eigenvalues_(0), 1e-12);
    }
    for(int k = 0; k < 3; ++k)
    {
        geometry_metrics_.lambda_t[k] = saes_trans.eigenvalues()(k);
        geometry_metrics_.lambda_r[k] = saes_rot.eigenvalues()(k);
    }
    geometry_metrics_.v_t_min = v_t_min;
    geometry_metrics_.v_r_min = v_r_min;

    const Eigen::Matrix3d& R_il = pending_geo_stats_.offset_R_L_I;
    geometry_metrics_.V_t = R_il.transpose() * saes_trans.eigenvectors();
    geometry_metrics_.V_r = R_il.transpose() * saes_rot.eigenvectors();

    Eigen::Vector3d e_z_world = -gravity_metrics_.grav_w.normalized();
    if(e_z_world.norm() < 0.5)
    {
        e_z_world = Eigen::Vector3d(0.0, 0.0, 1.0);
    }
    geometry_metrics_.e_z_body = R_il.transpose() * R_wi.transpose() * e_z_world;
    geometry_metrics_.valid = geometry_snapshot_.valid;
    geometry_metrics_.degenerate_trans = (lambda_t_min < degeneracy_params_.lambda_thresh_trans);
    geometry_metrics_.degenerate_rot = (lambda_r_min < degeneracy_params_.lambda_thresh_rot);

    solve_time_ += omp_get_wtime() - analysis_start;
}

/****
    [Degeneracy-Aware modification BEGIN: Degeneracy-Aware project publisher]
 */
void LaserMapper::publishDegeneracyInfo(const ros::Time& stamp,
                                        const state_ikfom& state)
{
    if(pub_eigen_values_.getNumSubscribers() > 0)
    {
        // 话题布局（启动打印一次）：
        // [0..5]   lambda_norm  归一化后的 6 个特征值
        // [6..11]  diag_norm    A_geom 对角线，即体系 x/y/z/roll/pitch/yaw
        // 的边际信息 [12..14] lambda_t     平移块 Schur 约简后的特征值（升序）
        // [15..17] lambda_r     旋转块 Schur 约简后的特征值（升序）
        // [18]     cond_norm    条件数
        // [19]     L_char       本帧特征臂长
        // [20]     mean_res     平均 |pd2| 残差
        // [21]     effct_feat_num
        std_msgs::Float32MultiArray eig_msg;
        eig_msg.data.resize(22);
        for(int i = 0; i < 6; ++i)
        {
            eig_msg.data[i] = static_cast<float>(geometry_metrics_.lambda_norm[i]);
            eig_msg.data[6 + i] = static_cast<float>(geometry_metrics_.diag_norm[i]);
        }
        for(int i = 0; i < 3; ++i)
        {
            eig_msg.data[12 + i] = static_cast<float>(geometry_metrics_.lambda_t[i]);
            eig_msg.data[15 + i] = static_cast<float>(geometry_metrics_.lambda_r[i]);
        }
        eig_msg.data[18] = static_cast<float>(geometry_metrics_.cond_norm);
        eig_msg.data[19] = static_cast<float>(geometry_metrics_.L_char);
        eig_msg.data[20] = static_cast<float>(geometry_metrics_.mean_res);
        eig_msg.data[21] = static_cast<float>(geometry_metrics_.effect_feat_num);
        pub_eigen_values_.publish(eig_msg);
    }

    if(pub_degeneracy_marker_.getNumSubscribers() > 0 &&
       geometry_metrics_.valid)
    {
        visualization_msgs::Marker marker;
        marker.header.frame_id = "camera_init"; // FAST-LIO 的世界坐标系
        marker.header.stamp = stamp;
        marker.ns = "degeneracy";
        marker.id = 0;
        marker.type = visualization_msgs::Marker::ARROW;
        marker.action = visualization_msgs::Marker::ADD;

        // 提取最小特征值对应的平移退化向量
        Eigen::Vector3d v_deg_pos =
            state.rot.toRotationMatrix() * geometry_metrics_.v_t_min;
        if(v_deg_pos.norm() > 1e-5)
        {
            v_deg_pos.normalize();
        }

        // 箭头起点：当前机器人世界坐标系位置
        geometry_msgs::Point p_start;
        p_start.x = state.pos(0);
        p_start.y = state.pos(1);
        p_start.z = state.pos(2);

        // 箭头终点：起点沿退化方向延伸 2.0 米
        geometry_msgs::Point p_end;
        const double arrow_length = 2.0;
        p_end.x = p_start.x + arrow_length * v_deg_pos(0);
        p_end.y = p_start.y + arrow_length * v_deg_pos(1);
        p_end.z = p_start.z + arrow_length * v_deg_pos(2);

        marker.points.push_back(p_start);
        marker.points.push_back(p_end);

        // 箭头线宽
        marker.scale.x = 0.08; // 轴径
        marker.scale.y = 0.16; // 箭头直径
        marker.scale.z = 0.20; // 箭头长度

        // 状态显色：严重退化显示为高亮红色，几何良好显示为绿色
        g_is_degenerate_ =
            geometry_metrics_.degenerate_trans || geometry_metrics_.degenerate_rot;
        if(g_is_degenerate_)
        {
            marker.color.r = 1.0f;
            marker.color.g = 0.0f;
            marker.color.b = 0.0f;
            marker.color.a = 0.9f;
        }
        else
        {
            marker.color.r = 0.0f;
            marker.color.g = 1.0f;
            marker.color.b = 0.0f;
            marker.color.a = 0.4f;
        }

        pub_degeneracy_marker_.publish(marker);

        // 第二支箭头：旋转块最弱轴（退化的转轴，走廊里若是 pitch 退化应指向体系
        // y）。
        visualization_msgs::Marker marker_rot = marker;
        marker_rot.id = 1;
        marker_rot.points.clear();
        Eigen::Vector3d v_deg_rot =
            state.rot.toRotationMatrix() * geometry_metrics_.v_r_min;
        if(v_deg_rot.norm() > 1e-5)
        {
            v_deg_rot.normalize();
        }
        geometry_msgs::Point p_end_rot;
        p_end_rot.x = p_start.x + arrow_length * v_deg_rot(0);
        p_end_rot.y = p_start.y + arrow_length * v_deg_rot(1);
        p_end_rot.z = p_start.z + arrow_length * v_deg_rot(2);
        marker_rot.points.push_back(p_start);
        marker_rot.points.push_back(p_end_rot);
        marker_rot.color.r = geometry_metrics_.degenerate_rot ? 1.0f : 0.0f;
        marker_rot.color.g = 0.4f;
        marker_rot.color.b = 1.0f;
        marker_rot.color.a = geometry_metrics_.degenerate_rot ? 0.9f : 0.4f;
        pub_degeneracy_marker_.publish(marker_rot);
    }
}
/****
    [Degeneracy-Aware modification END: Degeneracy-Aware project publisher]
 */

Eigen::Isometry3d LaserMapper::getCurrentOdomLidarPose() const
{
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = state_point_.rot.toRotationMatrix() *
                    state_point_.offset_R_L_I.toRotationMatrix();
    pose.translation() =
        state_point_.pos + state_point_.rot * state_point_.offset_T_L_I;
    return pose;
}

void LaserMapper::getCurrentOdomLidarPose(Eigen::Matrix3d& rot,
                                          Eigen::Vector3d& pos) const
{
    rot = state_point_.rot.toRotationMatrix() *
          state_point_.offset_R_L_I.toRotationMatrix();
    pos = state_point_.pos + state_point_.rot * state_point_.offset_T_L_I;
}

state_ikfom LaserMapper::getCurrentState() const { return state_point_; }

Eigen::Vector3d LaserMapper::getCurrentLidarVelOdom() const
{
    Eigen::Vector3d vel_imu(state_point_.vel[0], state_point_.vel[1], state_point_.vel[2]);
    if(!latest_raw_gyr_imu_.allFinite())
        return vel_imu;
    const Eigen::Vector3d bg(state_point_.bg[0], state_point_.bg[1], state_point_.bg[2]);
    const Eigen::Vector3d omega_imu = latest_raw_gyr_imu_ - bg;
    const Eigen::Matrix3d R_wi = state_point_.rot.toRotationMatrix();
    const Eigen::Vector3d t_il = state_point_.offset_T_L_I;
    return vel_imu + R_wi * omega_imu.cross(t_il);
}

void LaserMapper::evaluateNisAndUpdateQuarantine(double stamp)
{
    if(!pgo_config_.takeover.enabled)
    {
        return;
    }

    const Eigen::Isometry3d current_pose = getCurrentOdomLidarPose();
    const Eigen::Vector3d current_vel = getCurrentLidarVelOdom();
    Eigen::Matrix3d current_vel_cov = kf_.get_P().block<3, 3>(12, 12);
    current_vel_cov = 0.5 * (current_vel_cov + current_vel_cov.transpose());
    if(!current_vel_cov.allFinite())
    {
        current_vel_cov.setZero();
    }

    if(nis_quarantine_active_)
    {
        return;
    }

    if(!p_imu_ -> initialized() || !has_last_keyframe_)
    {
        return;
    }
    if(post_reset_warmup_remaining_ > 0)
    {
        --post_reset_warmup_remaining_;
        if(effct_feat_num_ <= 0)
        {
            if(nis_evidence_.observe(true, true))
            {
                nis_quarantine_active_ = true;
                const auto& safe = dynamic_keyframe_gate_.safeBias();
                quarantine_safe_bg_ = safe.valid
                    ? safe.bg
                    : Eigen::Vector3d(state_point_.bg[0], state_point_.bg[1], state_point_.bg[2]);
                quarantine_safe_ba_ = safe.valid
                    ? safe.ba
                    : Eigen::Vector3d(state_point_.ba[0], state_point_.ba[1], state_point_.ba[2]);
                FL_WARN("TAKEOVER", "quarantine", "stamp=" << stamp << " frame=" << frontend_frame_id_ << " matches=" << effct_feat_num_);
                return;
            }
        }
        else
        {
            nis_evidence_.reset();
        }
        has_prev_scan_nis_ref_ = true;
        prev_scan_nis_stamp_ = stamp;
        prev_scan_odom_pose_lidar_ = current_pose;
        prev_scan_vel_odom_ = current_vel;
        prev_scan_vel_cov_ = current_vel_cov;
        has_anchor_nis_ref_ = true;
        anchor_nis_stamp_ = stamp;
        anchor_nis_odom_pose_lidar_ = current_pose;
        anchor_nis_vel_odom_ = current_vel;
        anchor_vel_cov_ = current_vel_cov;
        return;
    }
    if(!has_prev_scan_nis_ref_ && effct_feat_num_ < pgo_config_.takeover.min_healthy_matches)
    {
        return;
    }

    Eigen::Isometry3d imu_T_lidar = Eigen::Isometry3d::Identity();
    imu_T_lidar.linear() = state_point_.offset_R_L_I.toRotationMatrix();
    imu_T_lidar.translation() = state_point_.offset_T_L_I;
    const Eigen::Vector3d grav_odom(
        state_point_.grav[0], state_point_.grav[1], state_point_.grav[2]);
    const auto& safe = dynamic_keyframe_gate_.safeBias();
    const Eigen::Vector3d safe_bg = safe.valid
        ? safe.bg
        : Eigen::Vector3d(state_point_.bg[0], state_point_.bg[1], state_point_.bg[2]);
    const Eigen::Vector3d safe_ba = safe.valid
        ? safe.ba
        : Eigen::Vector3d(state_point_.ba[0], state_point_.ba[1], state_point_.ba[2]);
    const auto pim_params = pgo::makeLidarPreintegrationParams(
        grav_odom, imu_T_lidar, pgo_config_.takeover);
    const gtsam::imuBias::ConstantBias bias_hat(safe_ba, safe_bg);

    const Eigen::Matrix3d R_wi = state_point_.rot.toRotationMatrix();
    Eigen::Matrix<double, 6, 6> world_to_imu_pose = Eigen::Matrix<double, 6, 6>::Zero();
    world_to_imu_pose.topLeftCorner<3, 3>() = R_wi.transpose();
    world_to_imu_pose.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity();
    const pgo::Matrix6 J_pose_to_lidar = pgo::imuToLidarJacobian(imu_T_lidar) * world_to_imu_pose;
    pgo::Matrix6 sigma_frontend_lidar = J_pose_to_lidar * P_pose_post_ * J_pose_to_lidar.transpose();
    sigma_frontend_lidar = 0.5 * (sigma_frontend_lidar + sigma_frontend_lidar.transpose());
    if(!sigma_frontend_lidar.allFinite())
    {
        sigma_frontend_lidar.setZero();
    }

    auto runNisWindow = [&](double ref_stamp,
                            const Eigen::Isometry3d& ref_pose,
                            const Eigen::Vector3d& ref_vel,
                            const Eigen::Matrix3d& ref_vel_cov,
                            const char* window_name) -> bool
    {
        if(!(stamp > ref_stamp + 1e-4))
            return false;
        const auto imu_slice = raw_sensor_window_.extractImu(ref_stamp, stamp);
        if(!pgo::hasCompleteImuInterval(imu_slice, ref_stamp, stamp))
        {
            FL_WARN_EVERY(2.0, "TAKEOVER", "incomplete_imu_skipped", "window=" << window_name << " reference_stamp=" << ref_stamp << " stamp=" << stamp);
            return false;
        }
        const auto pim = pgo::integrateImuInterval(
            imu_slice, ref_stamp, stamp, pim_params, bias_hat);
        const gtsam::Pose3 ref_p3(gtsam::Rot3(ref_pose.linear()), ref_pose.translation());
        const gtsam::NavState pred_nav =
            pim.predict(gtsam::NavState(ref_p3, ref_vel), bias_hat);
        Eigen::Isometry3d pred_pose = Eigen::Isometry3d::Identity();
        pred_pose.matrix() = pred_nav.pose().matrix();
        const Eigen::Isometry3d delta_imu = ref_pose.inverse() * pred_pose;
        const Eigen::Isometry3d delta_front = ref_pose.inverse() * current_pose;

        pgo::Matrix6 sigma_imu = pim.preintMeasCov().topLeftCorner<6, 6>() + sigma_frontend_lidar;
        const double dt = stamp - ref_stamp;
        Eigen::Matrix3d vel_pos_cov = Eigen::Matrix3d::Identity() *
            (pgo_config_.takeover.vel_prior_sigma * pgo_config_.takeover.vel_prior_sigma * dt * dt);
        if(pgo_config_.takeover.use_mu_subspace || pgo_config_.takeover.post_reset_warmup_scans > 0)
        {
            Eigen::Matrix3d state_vel_lidar =
                ref_pose.linear().transpose() * ref_vel_cov * ref_pose.linear();
            state_vel_lidar = 0.5 * (state_vel_lidar + state_vel_lidar.transpose());
            if(state_vel_lidar.allFinite())
            {
                vel_pos_cov += state_vel_lidar * (dt * dt);
            }
        }
        // Account for frontend bias estimation uncertainty over the window dt.
        const Eigen::Matrix3d cov_bg = kf_.get_P().block<3, 3>(15, 15);
        const Eigen::Matrix3d cov_ba = kf_.get_P().block<3, 3>(18, 18);
        const Eigen::Matrix3d R_li = imu_T_lidar.linear().transpose();
        if(cov_bg.allFinite())
        {
            const Eigen::Matrix3d rot_bg_cov = (dt * dt) * (R_li * cov_bg * R_li.transpose());
            sigma_imu.topLeftCorner<3, 3>() += 0.5 * (rot_bg_cov + rot_bg_cov.transpose());
        }
        if(cov_ba.allFinite())
        {
            const double half_dt2 = 0.5 * dt * dt;
            const Eigen::Matrix3d pos_ba_cov = (half_dt2 * half_dt2) * (R_li * cov_ba * R_li.transpose());
            vel_pos_cov += 0.5 * (pos_ba_cov + pos_ba_cov.transpose());
        }
        sigma_imu.bottomRightCorner<3, 3>() += vel_pos_cov;

        const auto nis = pgo::evaluateSubspaceNis(
            delta_imu, sigma_imu, delta_front,
            geometry_snapshot_, effct_feat_num_, pgo_config_.takeover);
        if(nis.triggered)
        {
            FL_DETAIL("TAKEOVER", "nis_evidence", "window=" << window_name << " stamp=" << stamp
                            << " gamma=" << nis.gamma_subspace
                            << " full6=" << nis.gamma_full6
                            << " dof=" << nis.dof
                            << " matches=" << effct_feat_num_
                            << " mu_min=" << nis.mu_min
                            << " mu_starved=" << nis.mu_starved
                            );
            return true;
        }
        return false;
    };

    // A bounded rolling anchor cannot outlive retained IMU history. Do not turn
    // deliberate cache eviction into evidence of a sensor outage.
    if(has_anchor_nis_ref_ && pgo::QuarantineEvidence::anchorExpired(stamp, anchor_nis_stamp_))
    {
        has_anchor_nis_ref_ = false;
    }
    const bool anomaly = (has_prev_scan_nis_ref_ &&
        runNisWindow(prev_scan_nis_stamp_, prev_scan_odom_pose_lidar_, prev_scan_vel_odom_, prev_scan_vel_cov_, "step")) ||
        (has_anchor_nis_ref_ && runNisWindow(anchor_nis_stamp_, anchor_nis_odom_pose_lidar_, anchor_nis_vel_odom_, anchor_vel_cov_, "anchor"));
    if(anomaly)
    {
        if(nis_evidence_.observe(true, effct_feat_num_ < pgo_config_.takeover.min_healthy_matches))
        {
            nis_quarantine_active_ = true;
            quarantine_safe_bg_ = safe_bg;
            quarantine_safe_ba_ = safe_ba;
            FL_WARN("TAKEOVER", "quarantine", "stamp=" << stamp << " frame=" << frontend_frame_id_ << " matches=" << effct_feat_num_);
            return;
        }
        nis_quarantine_active_ = false;
    }
    else
    {
        nis_evidence_.observe(false, false);
    }

    has_prev_scan_nis_ref_ = true;
    prev_scan_nis_stamp_ = stamp;
    prev_scan_odom_pose_lidar_ = current_pose;
    prev_scan_vel_odom_ = current_vel;
    prev_scan_vel_cov_ = current_vel_cov;

    const bool refresh_anchor = !has_anchor_nis_ref_ ||
        ((stamp - anchor_nis_stamp_) >= 0.8 && !dynamic_keyframe_gate_.inDegenerateRegime());
    if(refresh_anchor)
    {
        has_anchor_nis_ref_ = true;
        anchor_nis_stamp_ = stamp;
        anchor_nis_odom_pose_lidar_ = current_pose;
        anchor_nis_vel_odom_ = current_vel;
        anchor_vel_cov_ = current_vel_cov;
    }
}

void LaserMapper::applyPendingBackendReset()
{
    if(!pgo_backend_)
        return;
    pgo::FrontendResetCommand cmd;
    if(!pgo_backend_->popPendingReset(cmd))
        return;

    Eigen::Isometry3d imu_T_lidar = Eigen::Isometry3d::Identity();
    imu_T_lidar.linear() = state_point_.offset_R_L_I.toRotationMatrix();
    imu_T_lidar.translation() = state_point_.offset_T_L_I;

    Eigen::Isometry3d map_T_lidar = cmd.map_T_lidar;
    Eigen::Vector3d vel_map = cmd.vel_map;
    const double target_stamp = Measures_.lidar_beg_time;
    if(pending_reset_first_seen_stamp_ < 0.0)
    {
        pending_reset_first_seen_stamp_ = target_stamp;
    }
    if(target_stamp > cmd.stamp + 1e-4)
    {
        const auto imu_gap = raw_sensor_window_.extractImu(cmd.stamp, target_stamp);
        if(!pgo::hasCompleteImuInterval(imu_gap, cmd.stamp, target_stamp))
        {
            const double defer_elapsed = target_stamp - pending_reset_first_seen_stamp_;
            if(defer_elapsed < pgo_config_.takeover.max_reset_defer_sec)
            {
                FL_ERROR_EVERY(2.0, "RECOVERY", "reset_deferred", "reason=incomplete_imu action=retain_quarantine");
                return;
            }
            const double gap_dt = std::clamp(target_stamp - cmd.stamp, 0.0, 2.0);
            if(!imu_gap.empty())
            {
                const auto params = pgo::makeLidarPreintegrationParams(
                    cmd.gravity_map, imu_T_lidar, pgo_config_.takeover);
                const gtsam::imuBias::ConstantBias safe_bias(cmd.safe_ba, cmd.safe_bg);
                const auto pim = pgo::integrateImuInterval(
                    imu_gap, cmd.stamp, cmd.stamp + gap_dt, params, safe_bias);
                const gtsam::Pose3 p0(gtsam::Rot3(map_T_lidar.linear()), map_T_lidar.translation());
                const gtsam::NavState prop = pim.predict(gtsam::NavState(p0, vel_map), safe_bias);
                map_T_lidar.matrix() = prop.pose().matrix();
                vel_map = prop.v();
            }
            else
            {
                map_T_lidar.translation() += vel_map * gap_dt;
            }
            FL_WARN("RECOVERY", "reset_forced_fallback", "reason=incomplete_imu_timeout gap_s=" << (target_stamp - cmd.stamp));
        }
        else
        {
            const auto params = pgo::makeLidarPreintegrationParams(
                cmd.gravity_map, imu_T_lidar, pgo_config_.takeover);
            const gtsam::imuBias::ConstantBias safe_bias(cmd.safe_ba, cmd.safe_bg);
            const auto pim = pgo::integrateImuInterval(
                imu_gap, cmd.stamp, target_stamp, params, safe_bias);
            const gtsam::Pose3 p0(gtsam::Rot3(map_T_lidar.linear()), map_T_lidar.translation());
            const gtsam::NavState prop = pim.predict(gtsam::NavState(p0, vel_map), safe_bias);
            map_T_lidar.matrix() = prop.pose().matrix();
            vel_map = prop.v();
        }
    }
    pending_reset_first_seen_stamp_ = -1.0;

    Eigen::Isometry3d map_T_odom = Eigen::Isometry3d::Identity();
    if(cmd.branch == pgo::RecoveryBranch::BranchAHotReset)
    {
        pgo_backend_->getMapToOdom(map_T_odom);
    }
    const Eigen::Isometry3d odom_T_map = map_T_odom.inverse();
    const Eigen::Isometry3d odom_T_lidar = odom_T_map * map_T_lidar;
    const Eigen::Isometry3d odom_T_imu = odom_T_lidar * imu_T_lidar.inverse();
    const Eigen::Vector3d lidar_vel_odom = odom_T_map.linear() * vel_map;
    const Eigen::Vector3d omega_reset = latest_raw_gyr_imu_.allFinite()
        ? Eigen::Vector3d(latest_raw_gyr_imu_ - cmd.safe_bg)
        : Eigen::Vector3d::Zero();
    const Eigen::Vector3d vel_odom =
        lidar_vel_odom - odom_T_imu.linear() * omega_reset.cross(imu_T_lidar.translation());
    const Eigen::Vector3d grav_odom = odom_T_map.linear() * cmd.gravity_map;

    state_ikfom reset_x = kf_.get_x();
    reset_x.pos = odom_T_imu.translation();
    reset_x.rot = SO3(odom_T_imu.linear());
    reset_x.vel = vel_odom;
    reset_x.bg = cmd.safe_bg;
    reset_x.ba = cmd.safe_ba;
    reset_x.grav = S2(grav_odom);
    kf_.change_x(reset_x);

    esekfom::esekf<state_ikfom, 12, input_ikfom>::cov P_reset =
        esekfom::esekf<state_ikfom, 12, input_ikfom>::cov::Identity();
    if(pgo_config_.takeover.post_reset_warmup_scans > 0)
    {
        P_reset.block<3, 3>(0, 0) *= 0.04;
        P_reset.block<3, 3>(3, 3) *= 0.01;
        P_reset.block<3, 3>(12, 12) *= 4.0;
        P_reset.block<3, 3>(15, 15) *= 0.0001;
        P_reset.block<3, 3>(18, 18) *= 0.00001;
        P_reset.block<2, 2>(21, 21) *= 0.0000001;
    }
    else
    {
        P_reset.block<6, 6>(0, 0) *= 0.01;
        P_reset.block<3, 3>(12, 12) *= 0.05;
        P_reset.block<3, 3>(15, 15) *= 0.0001;
        P_reset.block<3, 3>(18, 18) *= 0.001;
        P_reset.block<2, 2>(21, 21) *= 0.00001;
    }
    kf_.change_P(P_reset);
    state_point_ = kf_.get_x();
    pos_lid_ = state_point_.pos + state_point_.rot * state_point_.offset_T_L_I;

    PointVector clean_odom_pts;
    if(cmd.clean_map_points)
    {
        clean_odom_pts.reserve(cmd.clean_map_points->size());
        for(const PointType& pt : cmd.clean_map_points->points)
        {
            if(!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z))
                continue;
            const Eigen::Vector3d p_odom =
                odom_T_map * Eigen::Vector3d(pt.x, pt.y, pt.z);
            PointType out_pt = pt;
            out_pt.x = static_cast<float>(p_odom.x());
            out_pt.y = static_cast<float>(p_odom.y());
            out_pt.z = static_cast<float>(p_odom.z());
            clean_odom_pts.push_back(out_pt);
        }
    }
    map_backend_->reset(clean_odom_pts);
    const double reset_imu_stamp = std::max(target_stamp, cmd.stamp);
    p_imu_->resetAfterTakeover(
        reset_imu_stamp, grav_odom, reset_x.rot.toRotationMatrix(), cmd.safe_ba, cmd.safe_bg);

    if(cmd.branch == pgo::RecoveryBranch::BranchBNewSession)
    {
        path_.poses.clear();
        gravity_metrics_.g_ref_init = false;
        gravity_metrics_.grav_tilt_deg = 0.0;
        gravity_metrics_.grav_tilt_dir = 0.0;
    }
    nis_quarantine_active_ = false;
    nis_evidence_.reset();
    quarantine_safe_bg_.setZero();
    quarantine_safe_ba_.setZero();
    has_prev_scan_nis_ref_ = false;
    has_anchor_nis_ref_ = false;
    prev_scan_vel_cov_.setZero();
    anchor_vel_cov_.setZero();
    has_prev_imu_vel_ = false;
    prev_imu_vel_cov_.setZero();
    post_reset_warmup_remaining_ = std::max(0, pgo_config_.takeover.post_reset_warmup_scans);
    interval_covariance_ = pgo::IntervalCovariance();
    in_flight_interval_covariance_ = pgo::IntervalCovariance();
    dynamic_keyframe_gate_.reset();
    spatial_corr_estimator_.reset();
    last_keyframe_stamp_ = cmd.stamp;
    last_keyframe_odom_pose_lidar_ = odom_T_map * cmd.map_T_lidar;
    const Eigen::Matrix3d R_wi_rst = state_point_.rot.toRotationMatrix();
    rel_odom_propagator_.resetAtKeyframeFull(
        cmd.stamp,
        last_keyframe_odom_pose_lidar_,
        R_wi_rst,
        pgo::RelativeOdomPropagator::extractFull15Prior(kf_.get_P(), R_wi_rst));
    has_last_keyframe_ = true;
    keyframe_in_flight_ = false;
    pgo_backend_->acknowledgeFrontendReset(cmd.session_id);
    FL_INFO("RECOVERY", "reset_applied", "branch="
                    << static_cast<int>(cmd.branch)
                    << " session=" << cmd.session_id
                    << " ikdtree_points=" << clean_odom_pts.size());
}

void LaserMapper::submitKeyframeIfNeeded(double stamp, bool ieskf_committed)
{
    if(keyframe_in_flight_)
    {
        bool accepted = false;
        if(!pgo_backend_ -> getFrameResult(pending_frame_id_, accepted))
        {
            return;
        }
        keyframe_in_flight_ = false;
        if(accepted && !pending_keyframe_merge_)
        {
            has_last_keyframe_ = true;
            last_keyframe_stamp_ = pending_keyframe_stamp_;
            last_keyframe_odom_pose_lidar_ = pending_keyframe_pose_;
            dynamic_keyframe_gate_.notifyAcceptedNode(pending_keyframe_stamp_, pending_keyframe_action_);
            weak_direction_keyframes_.recordAccepted({pending_keyframe_geometry_, pending_keyframe_stamp_, pending_frame_id_, pending_keyframe_points_});
            in_flight_interval_covariance_ = pgo::IntervalCovariance();
        }
        else
        {
            interval_covariance_.mergeFrom(in_flight_interval_covariance_, pgo_config_.odom_covariance);
            if(in_flight_interval_covariance_.corr_summary.valid)
            {
                rel_odom_propagator_.prependDroppedIntervalCorrelated(
                    in_flight_interval_covariance_.corr_summary);
            }
            else if(in_flight_interval_covariance_.has_propagated_lidar_cov)
            {
                rel_odom_propagator_.prependDroppedInterval(
                    in_flight_interval_covariance_.propagated_cov_lidar,
                    in_flight_interval_covariance_.start_pose_lidar,
                    in_flight_interval_covariance_.end_pose_lidar);
            }
            in_flight_interval_covariance_ = pgo::IntervalCovariance();
        }
    }
    const bool starvation_imu_fallback =
        starvation_retry_en_ && !ieskf_committed && !nis_quarantine_active_ &&
        integrity_monitor_.allowsCoastingKeyframe() &&
        has_last_keyframe_ &&
        (stamp - last_keyframe_stamp_ >= std::max(0.2, std::min(0.5, pgo_config_.keyframe_max_interval)));
    if(!pgo_backend_ || !pgo_config_.enabled ||
       (!ieskf_committed && !nis_quarantine_active_ && !starvation_imu_fallback) ||
       (!nis_quarantine_active_ && !starvation_imu_fallback && feats_undistort_ -> empty()))
        return;

    const Eigen::Isometry3d pose = getCurrentOdomLidarPose();
    const pgo::KeyframeObservation observation{geometry_snapshot_, stamp, frontend_frame_id_, feats_down_size_};
    bool merge_into_latest = false;
    bool request_multi_frame_links = false;
    pgo::DynamicKeyframeDecision dyn_decision{};
    pgo::WeakDirectionKeyframes::Decision c1_decision{};

    if(starvation_imu_fallback)
    {
        // Bypass skip gates to maintain continuous pure-IMU keyframe trajectory during starvation.
    }
    else if(dynamic_keyframe_gate_.config.enabled)
    {
        if(nis_quarantine_active_)
        {
            if(has_last_keyframe_ && (stamp - last_keyframe_stamp_ < 0.20))
                return;
        }
        else
        {
            pgo::Matrix6 sigma_graph = pgo::Matrix6::Zero();
            const bool has_sigma = pgo_backend_->getLatestMarginalCovariance(sigma_graph);
            Eigen::Isometry3d imu_T_lidar = Eigen::Isometry3d::Identity();
            imu_T_lidar.linear() = state_point_.offset_R_L_I.toRotationMatrix();
            imu_T_lidar.translation() = state_point_.offset_T_L_I;
            const pgo::Matrix6 step_cov = pgo::odomCovariance(
                interval_covariance_, stamp, frontend_frame_id_,
                state_point_.rot.toRotationMatrix(), imu_T_lidar, pgo_config_.odom_covariance);
            dyn_decision = dynamic_keyframe_gate_.evaluate(
                has_last_keyframe_, last_keyframe_odom_pose_lidar_, last_keyframe_stamp_,
                pose, stamp, geometry_snapshot_, sigma_graph, has_sigma, step_cov,
                state_point_.bg, state_point_.ba);
            if(dyn_decision.action == pgo::KeyframeAction::Skip)
            {
                return;
            }
            merge_into_latest = (dyn_decision.action == pgo::KeyframeAction::MergeToLatest);
            request_multi_frame_links = dyn_decision.high_leverage_links;
        }
    }
    else
    {
        if(!nis_quarantine_active_)
        {
            double unused_lam = 0.0;
            double unused_rate = 0.0;
            dynamic_keyframe_gate_.updateScanMetrics(
                geometry_snapshot_, state_point_.bg, state_point_.ba, unused_lam, unused_rate);
        }
        pgo::KeyframeMotion motion{};
        if(has_last_keyframe_)
        {
            const Eigen::Isometry3d delta = last_keyframe_odom_pose_lidar_.inverse() * pose;
            motion = {delta.translation().norm(), Eigen::AngleAxisd(delta.linear()).angle() * degen::kRad2Deg,
                      stamp - last_keyframe_stamp_};
        }
        c1_decision = weak_direction_keyframes_.decide(has_last_keyframe_, motion,
            {pgo_config_.keyframe_distance, pgo_config_.keyframe_angle_deg, pgo_config_.keyframe_max_interval},
            observation);
        if(nis_quarantine_active_)
        {
            if(has_last_keyframe_ && (stamp - last_keyframe_stamp_ < 0.20))
                return;
        }
        else if(c1_decision.reason == pgo::WeakDirectionKeyframes::Reason::Skip)
        {
            return;
        }
    }

    tmp_keyframe_.reset();
    tmp_keyframe_.stamp = stamp;
    tmp_keyframe_.odom_pose_lidar = pose;
    tmp_keyframe_.merge_into_latest = merge_into_latest;
    tmp_keyframe_.request_multi_frame_links = request_multi_frame_links;
    tmp_keyframe_.starvation_imu_fallback = starvation_imu_fallback;
    tmp_keyframe_.action = dynamic_keyframe_gate_.config.enabled
        ? dyn_decision.action
        : pgo::KeyframeAction::InsertNormal;
    tmp_keyframe_.in_degenerate_regime = dynamic_keyframe_gate_.inDegenerateRegime();
    tmp_keyframe_.frontend_frame_id = frontend_frame_id_;
    tmp_keyframe_.geometry = geometry_snapshot_;
    tmp_keyframe_.interval = interval_covariance_;
    tmp_keyframe_.imu_T_lidar.linear() = state_point_.offset_R_L_I.toRotationMatrix();
    tmp_keyframe_.imu_T_lidar.translation() = state_point_.offset_T_L_I;
    tmp_keyframe_.degen_valid = geometry_snapshot_.valid;
    tmp_keyframe_.quarantined = nis_quarantine_active_;
    tmp_keyframe_.vel_odom = getCurrentLidarVelOdom();
    const auto& safe_b = dynamic_keyframe_gate_.safeBias();
    tmp_keyframe_.safe_bg = nis_quarantine_active_
        ? quarantine_safe_bg_
        : (safe_b.valid ? safe_b.bg : Eigen::Vector3d(state_point_.bg[0], state_point_.bg[1], state_point_.bg[2]));
    tmp_keyframe_.safe_ba = nis_quarantine_active_
        ? quarantine_safe_ba_
        : (safe_b.valid ? safe_b.ba : Eigen::Vector3d(state_point_.ba[0], state_point_.ba[1], state_point_.ba[2]));
    tmp_keyframe_.gravity_odom = Eigen::Vector3d(state_point_.grav[0], state_point_.grav[1], state_point_.grav[2]);
    if(nis_quarantine_active_)
    {
        tmp_keyframe_.raw_imu_interval = raw_sensor_window_.extractImu(
            has_last_keyframe_ ? last_keyframe_stamp_ : (stamp - 0.1), stamp);
        tmp_keyframe_.raw_scan = current_raw_scan_;
    }
    if(tmp_keyframe_.degen_valid)
    {
        tmp_keyframe_.lambda_t = geometry_snapshot_.lambda_t;
        tmp_keyframe_.lambda_r = geometry_snapshot_.lambda_r;
        tmp_keyframe_.V_t_lidar = geometry_snapshot_.imu_T_lidar.linear().transpose() * geometry_snapshot_.V_t_imu;
        tmp_keyframe_.V_r_lidar = geometry_snapshot_.imu_T_lidar.linear().transpose() * geometry_snapshot_.V_r_imu;
    }
    auto& gravity = tmp_keyframe_.gravity;
    gravity.stamp = stamp;
    gravity.frame_id = frontend_frame_id_;
    gravity.samples = Measures_.imu.size();
    gravity.acc_norm_mean = gravity_metrics_.acc_norm_mean;
    gravity.acc_norm_std = gravity_metrics_.acc_norm_std;
    gravity.gyr_norm_max = gravity_metrics_.gyr_norm_max;
    {
        const Eigen::Vector3d v_curr(state_point_.vel[0], state_point_.vel[1], state_point_.vel[2]);
        const double dt_vel = stamp - prev_imu_vel_stamp_;
        if(has_prev_imu_vel_ && std::isfinite(dt_vel) && dt_vel >= 0.02 && dt_vel <= 0.50 &&
           v_curr.allFinite() && prev_imu_vel_world_.allFinite())
        {
            const Eigen::Vector3d a_world = (v_curr - prev_imu_vel_world_) / dt_vel;
            const Eigen::Quaterniond q_curr =
                Eigen::Quaterniond(state_point_.rot.toRotationMatrix()).normalized();
            const Eigen::Quaterniond q_prev = prev_imu_rot_world_.normalized();
            const Eigen::Quaterniond q_mid = q_prev.slerp(0.5, q_curr).normalized();
            const Eigen::Vector3d a_lidar =
                state_point_.offset_R_L_I.conjugate() * (q_mid.conjugate() * a_world);
            Eigen::Matrix3d P_v_curr = kf_.get_P().block<3, 3>(12, 12);
            P_v_curr = 0.5 * (P_v_curr + P_v_curr.transpose());
            double a_sigma = 0.0;
            if(P_v_curr.allFinite() && prev_imu_vel_cov_.allFinite())
            {
                const double v_diff_var =
                    std::max(0.0, (P_v_curr.trace() + prev_imu_vel_cov_.trace()) / 3.0);
                a_sigma = std::min(10.0, std::sqrt(v_diff_var) / dt_vel);
            }
            if(a_world.allFinite() && a_lidar.allFinite() && std::isfinite(a_sigma))
            {
                gravity.kinematics_valid = true;
                gravity.speed_mps = 0.5 * (v_curr.norm() + prev_imu_vel_world_.norm());
                gravity.scan_dt_sec = dt_vel;
                gravity.lin_acc_world = a_world;
                gravity.lin_acc_lidar = a_lidar;
                gravity.lin_acc_sigma_mps2 = a_sigma;
            }
        }
    }
    if(!Measures_.imu.empty())
    {
        gravity.first_imu_stamp = Measures_.imu.front() -> header.stamp.toSec();
        gravity.last_imu_stamp = Measures_.imu.back() -> header.stamp.toSec();
        Eigen::Vector3d mean_acc_imu = Eigen::Vector3d::Zero();
        double max_corrected_gyr = 0.0;
        bool finite_imu = true;
            for(const auto& imu : Measures_.imu)
            {
                const Eigen::Vector3d acc(imu -> linear_acceleration.x,
                                          imu -> linear_acceleration.y,
                                          imu -> linear_acceleration.z);
                const Eigen::Vector3d gyr(imu -> angular_velocity.x,
                                          imu -> angular_velocity.y,
                                          imu -> angular_velocity.z);
                finite_imu = finite_imu && acc.allFinite() && gyr.allFinite() &&
                             std::isfinite(imu -> header.stamp.toSec());
                mean_acc_imu += acc;
                max_corrected_gyr = std::max(max_corrected_gyr, (gyr - gravity_metrics_.bg).norm());
            }
        mean_acc_imu /= Measures_.imu.size();
        const double mean_acc_norm = p_imu_ -> get_mean_acc().norm();
        const double acc_scale = mean_acc_norm > 1e-6 ? G_m_s2 / mean_acc_norm : 1.0;
        gravity.acceleration_lidar = state_point_.offset_R_L_I.conjugate() *
                                     (mean_acc_imu * acc_scale - gravity_metrics_.ba);
        gravity.raw_acceleration_lidar = state_point_.offset_R_L_I.conjugate() *
                                         (mean_acc_imu * acc_scale);
        gravity.raw_acc_valid = finite_imu && std::isfinite(mean_acc_norm) && mean_acc_norm > 1e-6 &&
                                gravity.raw_acceleration_lidar.allFinite() &&
                                gravity.raw_acceleration_lidar.norm() > 1e-6;
        gravity.gyr_norm_max = max_corrected_gyr;
        gravity.valid = finite_imu && std::isfinite(mean_acc_norm) && mean_acc_norm > 1e-6 &&
                        std::abs(gravity_metrics_.timestamp - stamp) < 1e-6 &&
                        gravity.acceleration_lidar.allFinite() && gravity.acceleration_lidar.norm() > 1e-6;
    }
    tmp_keyframe_.acc_steady = gravity.valid && gravity_metrics_.quiet;
    tmp_keyframe_.acc_filtered_lidar = gravity.acceleration_lidar;
    if(starvation_imu_fallback)
    {
        // Pure-IMU fallback keyframe: empty cloud ensures structural priors & loops skip it safely.
        tmp_keyframe_.cloud_lidar.reset(new PointCloudXYZI());
    }
    else if(pgo_config_.keyframe_voxel_leaf > 0.0)
    {
        tmp_keyframe_.cloud_lidar =
            pgo::voxelSelect(feats_undistort_, pgo_config_.keyframe_voxel_leaf);
    }
    else
    {
        tmp_keyframe_.cloud_lidar.reset(new PointCloudXYZI());
        *tmp_keyframe_.cloud_lidar = *feats_undistort_;
    }
    if(tmp_keyframe_.cloud_lidar -> empty() && !nis_quarantine_active_ && !starvation_imu_fallback)
        return;

    pending_frame_id_ = tmp_keyframe_.frontend_frame_id;
    pending_keyframe_stamp_ = stamp;
    pending_keyframe_pose_ = pose;
    pending_keyframe_action_ = tmp_keyframe_.action;
    pending_keyframe_merge_ = merge_into_latest;
    pending_keyframe_geometry_ = geometry_snapshot_;
    pending_keyframe_points_ = feats_down_size_;
    // The queue owns this cloud; no later scan may overwrite its storage.
    if(!pgo_backend_ -> enqueueKeyframe(std::move(tmp_keyframe_)))
    {
        return;
    }
    in_flight_interval_covariance_ = interval_covariance_;
    interval_covariance_ = pgo::IntervalCovariance();
    {
        const Eigen::Matrix3d R_wi_kf = state_point_.rot.toRotationMatrix();
        rel_odom_propagator_.resetAtKeyframeFull(
            stamp, pose, R_wi_kf,
            pgo::RelativeOdomPropagator::extractFull15Prior(kf_.get_P(), R_wi_kf));
    }
    keyframe_in_flight_ = true;
}

void LaserMapper::updateIntegrityAndLog(double stamp, bool ieskf_committed, bool cloud_empty)
{
    if(!integrity_config_.enabled)
        return;

    Eigen::Isometry3d map_to_odom = Eigen::Isometry3d::Identity();
    if(pgo_backend_ && pgo_config_.enabled)
    {
        (void)pgo_backend_->getMapToOdom(map_to_odom);
    }

    Eigen::Isometry3d odom_T_imu = Eigen::Isometry3d::Identity();
    odom_T_imu.linear() = state_point_.rot.toRotationMatrix();
    odom_T_imu.translation() = state_point_.pos;
    Eigen::Isometry3d map_T_imu = map_to_odom * odom_T_imu;

    Eigen::Isometry3d imu_T_lidar = Eigen::Isometry3d::Identity();
    imu_T_lidar.linear() = state_point_.offset_R_L_I.toRotationMatrix();
    imu_T_lidar.translation() = state_point_.offset_T_L_I;

    pgo::IntegrityObservation obs;
    obs.stamp = stamp;
    obs.frame_id = frontend_frame_id_;
    obs.ieskf_committed = ieskf_committed;
    obs.cloud_empty = cloud_empty;
    obs.effective_matches = effct_feat_num_;
    obs.pos_world = map_T_imu.translation();
    obs.rot_world_imu = map_T_imu.linear();
    obs.vel_world = map_to_odom.linear() *
                    Eigen::Vector3d(state_point_.vel[0], state_point_.vel[1], state_point_.vel[2]);
    obs.grav_world = map_to_odom.linear() *
                     Eigen::Vector3d(state_point_.grav[0], state_point_.grav[1], state_point_.grav[2]);
    obs.geometry = geometry_snapshot_;
    obs.residual_rms_m = geometry_snapshot_.valid ? geometry_snapshot_.mean_residual_m : 0.0;
    obs.trust_score = (ieskf_committed && !cloud_empty)
        ? (geometry_snapshot_.valid ? geometry_snapshot_.meas_trust_score : 1.0)
        : 0.0;
    obs.quarantined = nis_quarantine_active_;

    // Causal local operational covariance (IESKF + M1.5 delta since last KF, NOT global open-loop drift).
    const Eigen::Matrix3d R_ml = map_T_imu.linear() * imu_T_lidar.linear();
    Eigen::Matrix3d P_local_map =
        map_to_odom.linear() * kf_.get_P().block<3, 3>(0, 0) * map_to_odom.linear().transpose();
    Eigen::Matrix3d P_delta_map = Eigen::Matrix3d::Zero();
    if(rel_odom_propagator_.isInitialized())
    {
        pgo::Matrix6 delta_cov = pgo::Matrix6::Zero();
        const Eigen::Isometry3d curr_odom_lidar = getCurrentOdomLidarPose();
        if(rel_odom_propagator_.terminalLidarRightCovariance(
               state_point_.rot.toRotationMatrix(), imu_T_lidar, curr_odom_lidar, delta_cov) &&
           delta_cov.allFinite())
        {
            P_delta_map = R_ml * delta_cov.bottomRightCorner<3, 3>() * R_ml.transpose();
        }
    }
    P_local_map += P_delta_map;
    obs.local_pos_cov_world = 0.5 * (P_local_map + P_local_map.transpose());

    // Causal 3x3 global map-frame IMU position covariance:
    // PGO marginal (rotated + lever-arm) + M1.5 delta since last KF, else IESKF P_pos.
    pgo::Matrix6 sigma_graph = pgo::Matrix6::Zero();
    if(pgo_backend_ && pgo_config_.enabled && pgo_backend_->getLatestMarginalCovariance(sigma_graph) &&
       sigma_graph.allFinite())
    {
        Eigen::Matrix3d P_rot = sigma_graph.topLeftCorner<3, 3>();
        Eigen::Matrix3d P_pos_l = sigma_graph.bottomRightCorner<3, 3>();
        // Right-local LiDAR tangent -> IMU center lever-arm: t_li = -R_il^T * t_il
        const Eigen::Vector3d t_li = -imu_T_lidar.linear().transpose() * imu_T_lidar.translation();
        Eigen::Matrix3d skew_t;
        skew_t << 0.0, -t_li.z(), t_li.y(),
                  t_li.z(), 0.0, -t_li.x(),
                  -t_li.y(), t_li.x(), 0.0;
        Eigen::Matrix3d P_imu_map =
            R_ml * (P_pos_l + skew_t * P_rot * skew_t.transpose()) * R_ml.transpose() + P_delta_map;
        obs.pos_cov_world = 0.5 * (P_imu_map + P_imu_map.transpose());
    }
    else
    {
        obs.pos_cov_world = obs.local_pos_cov_world;
    }

    const pgo::IntegrityReport rep = integrity_monitor_.update(obs);

    if(integrity_log_.is_open())
    {
        integrity_log_ << std::setprecision(15) << rep.stamp << ','
                       << rep.frame_id << ','
                       << static_cast<int>(rep.state) << ','
                       << (rep.trusted ? 1 : 0) << ','
                       << (rep.ieskf_committed ? 1 : 0) << ','
                       << (rep.cloud_empty ? 1 : 0) << ','
                       << rep.effective_matches << ','
                       << rep.coasting_s << ','
                       << rep.speed_mps << ','
                       << rep.mu_min << ','
                       << rep.lam_t0 << ','
                       << rep.trust_score << ','
                       << rep.sigma_weak_m << ','
                       << rep.sigma_vert_m << ','
                       << rep.sigma_along_m << ','
                       << rep.sigma_lat_m << ','
                       << rep.sigma_3d_m << ','
                       << rep.pl_weak_m << ','
                       << rep.pl_vert_m << ','
                       << rep.pl_along_m << ','
                       << rep.pl_lat_m << ','
                       << rep.pl_3d_m << ','
                       << rep.u_weak_world.x() << ',' << rep.u_weak_world.y() << ',' << rep.u_weak_world.z() << ','
                       << rep.u_along_world.x() << ',' << rep.u_along_world.y() << ',' << rep.u_along_world.z() << ','
                       << rep.pos_world.x() << ',' << rep.pos_world.y() << ',' << rep.pos_world.z() << ','
                       << rep.reason << ','
                       << rep.pl_local_3d_m << '\n';
    }
    if(pubIntegrityStatus_.getNumSubscribers() > 0)
    {
        std_msgs::Float64MultiArray msg;
        msg.data = {
            rep.stamp,
            static_cast<double>(static_cast<int>(rep.state)),
            rep.trusted ? 1.0 : 0.0,
            rep.coasting_s,
            rep.pl_weak_m,
            rep.pl_vert_m,
            rep.pl_along_m,
            rep.pl_lat_m,
            rep.pl_3d_m,
            rep.speed_mps
        };
        pubIntegrityStatus_.publish(msg);
    }
}

void LaserMapper::writeIntegritySummary()
{
    if(integrity_summary_written_ || diagnostics_directory_.empty() || !integrity_config_.enabled)
        return;
    integrity_summary_written_ = true;
    const auto& s = integrity_monitor_.summary();
    std::ofstream out;
    if(diagnostic::open(out, diagnostics_directory_ + "/integrity_summary.csv"))
    {
        out << "total_scans,nominal,degraded,coasting,unavailable,recovering,"
               "trusted_ratio,first_degraded_t,first_unavail_t,outage_total_s,"
               "recovery_episodes,recovery_successes,k_alpha,alert_limit_m\n"
            << s.total_scans << ','
            << s.state_counts[0] << ',' << s.state_counts[1] << ','
            << s.state_counts[2] << ',' << s.state_counts[3] << ','
            << s.state_counts[4] << ','
            << s.trusted_ratio << ','
            << std::setprecision(15) << s.first_degraded_t << ','
            << s.first_unavail_t << ','
            << s.outage_total_s << ','
            << s.recovery_episodes << ','
            << s.recovery_successes << ','
            << integrity_config_.k_alpha << ','
            << integrity_config_.alert_limit_m << '\n';
        diagnostic::check(out, "integrity_summary.csv", true);
    }
}

void LaserMapper::publishPgoResults(const ros::Time& stamp)
{
    if(!pgo_backend_ || !pgo_config_.enabled)
        return;

    Eigen::Isometry3d map_to_odom;
    std::size_t pub_graph_version = 0;
    double pub_latest_kf_stamp = 0.0;
    if(!pgo_backend_ -> getMapToOdomMeta(map_to_odom, pub_graph_version, pub_latest_kf_stamp))
        return;
    const Eigen::Quaterniond rotation(map_to_odom.linear());
    tf::Transform transform;
    transform.setOrigin(tf::Vector3(map_to_odom.translation().x(),
                                    map_to_odom.translation().y(),
                                    map_to_odom.translation().z()));
    transform.setRotation(
        tf::Quaternion(rotation.x(), rotation.y(), rotation.z(), rotation.w()));
    tf_broadcaster_.sendTransform(
        tf::StampedTransform(transform, stamp, "map", "camera_init"));

    Eigen::Isometry3d pose = map_to_odom * getCurrentOdomLidarPose();
    Eigen::Vector3d blind_vel = Eigen::Vector3d::Zero();
    Eigen::Matrix3d blind_cov = Eigen::Matrix3d::Zero();
    if(pgo_backend_->getBlindFlightState(pose, blind_vel, blind_cov))
    {
        // Keep PGO odometry smoothly on backend IMU blind-flight pose during frontend divergence
    }
    const Eigen::Quaterniond orientation(pose.linear());
    if(online_published_log_.is_open())
    {
        const double pub_latency_s =
            (pub_latest_kf_stamp > 0.0) ? (stamp.toSec() - pub_latest_kf_stamp) : 0.0;
        const auto& irep = integrity_monitor_.latestReport();
        online_published_log_ << std::setprecision(15) << stamp.toSec() << ','
                              << pose.translation().x() << ',' << pose.translation().y() << ','
                              << pose.translation().z() << ','
                              << orientation.x() << ',' << orientation.y() << ','
                              << orientation.z() << ',' << orientation.w() << ','
                              << pub_graph_version << ',' << pub_latency_s << ','
                              << static_cast<int>(irep.state) << ','
                              << (irep.trusted ? 1 : 0) << ','
                              << irep.pl_3d_m << '\n';
    }
    nav_msgs::Odometry odometry;
    odometry.header.stamp = stamp;
    odometry.header.frame_id = "map";
    odometry.child_frame_id = "lidar";
    odometry.pose.pose.position.x = pose.translation().x();
    odometry.pose.pose.position.y = pose.translation().y();
    odometry.pose.pose.position.z = pose.translation().z();
    odometry.pose.pose.orientation.x = orientation.x();
    odometry.pose.pose.orientation.y = orientation.y();
    odometry.pose.pose.orientation.z = orientation.z();
    odometry.pose.pose.orientation.w = orientation.w();
    pubPgoOdom_.publish(odometry);

    if(pgo_backend_ -> getGraphVersion() == last_pgo_published_version_ ||
       stamp.toSec() - last_pgo_publish_stamp_ < std::max(0.0, pgo_publish_interval_))
        return;
    PgoSnapshot snapshot;
    if(!pgo_backend_ -> getSnapShot(snapshot))
        return;

    pgo_path_.header.stamp = stamp;
    pgo_path_.header.frame_id = "map";
    pgo_path_.poses.clear();
    PointCloudXYZI::Ptr global_map(new PointCloudXYZI());
    const bool build_map = pgo_config_.publish_global_map;
    for(std::size_t i = 0; i < snapshot.optimized_poses.size(); ++i)
    {
        const auto& optimized_pose = snapshot.optimized_poses[i];
        geometry_msgs::PoseStamped entry;
        entry.header.frame_id = "map";
        entry.header.stamp.fromSec(snapshot.keyframes[i].stamp);
        entry.pose.position.x = optimized_pose.translation().x();
        entry.pose.position.y = optimized_pose.translation().y();
        entry.pose.position.z = optimized_pose.translation().z();
        const Eigen::Quaterniond q(optimized_pose.linear());
        entry.pose.orientation.x = q.x();
        entry.pose.orientation.y = q.y();
        entry.pose.orientation.z = q.z();
        entry.pose.orientation.w = q.w();
        pgo_path_.poses.push_back(entry);
    }
    pubPgoPath_.publish(pgo_path_);
    if(build_map)
    {
        global_map = pgo::buildGlobalMap(snapshot, pgo_config_.global_map_voxel_leaf);
        sensor_msgs::PointCloud2 message;
        pcl::toROSMsg(*global_map, message);
        message.header = pgo_path_.header;
        pubPgoMap_.publish(message);
    }
    if(pgo_publication_log_.is_open())
    {
        pgo_publication_log_ << snapshot.version << ',' << stamp.toSec() << ','
                             << snapshot.keyframes.size() << ',' << build_map << ','
                             << global_map->size() << '\n';
        diagnostic::check(pgo_publication_log_, "pgo_publications.csv", true);
    }

    visualization_msgs::MarkerArray markers;
    visualization_msgs::Marker links;
    links.header = pgo_path_.header;
    links.ns = "pgo_loop_constraints";
    links.id = 0;
    links.type = visualization_msgs::Marker::LINE_LIST;
    links.action = visualization_msgs::Marker::ADD;
    links.pose.orientation.w = 1.0;
    links.scale.x = 0.1;
    links.color.r = 1.0;
    links.color.g = 0.5;
    links.color.a = 1.0;
    for(const auto& loop : snapshot.loop_constraints)
    {
        if(loop.source_id >= snapshot.optimized_poses.size() ||
           loop.target_id >= snapshot.optimized_poses.size())
            continue;
        for(const auto id : {loop.source_id, loop.target_id})
        {
            geometry_msgs::Point point;
            const auto& position = snapshot.optimized_poses[id].translation();
            point.x = position.x();
            point.y = position.y();
            point.z = position.z();
            links.points.push_back(point);
        }
    }
    markers.markers.push_back(links);
    pubLoopMarkers_.publish(markers);
    last_pgo_published_version_ = snapshot.version;
    last_pgo_publish_stamp_ = stamp.toSec();
}

void LaserMapper::run()
{
    /*** variables definition ***/
    int effect_feat_num = 0, frame_num = 0;
    double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0,
                           aver_time_match = 0, aver_time_incre = 0,
                           aver_time_solve = 0, aver_time_const_H_time = 0;
    bool flg_EKF_converged, EKF_stop_flg = 0;

    // Wall time keeps shutdown responsive when rosbag stops publishing /clock.
    ros::WallRate rate(5000);

    if(pgo_config_.enabled)
    {
        pgo_backend_ -> start();
        FL_INFO("PGO", "started", "enabled=1");
    }
    const bool inspect_writes = map_write_mode_ != map_protection::Mode::Off;
    const bool enforce_writes = map_write_mode_ == map_protection::Mode::Enforce;
    const auto observe_scan = [this, inspect_writes](int matched, int points, bool finite_pose) {
        if(!inspect_writes) return;
        const auto previous = map_write_gate_.state();
        map_write_gate_.observe(lidar_end_time_, matched, points, finite_pose);
        const auto next = map_write_gate_.state();
        if(map_write_gate_.blocks(map_write_mode_) && previous != next)
            FL_WARN("MAP", "write_held", "stamp=" << lidar_end_time_ << " state="
                            << static_cast<int>(next) << " localization_verified=0");
    };
    while(ros::ok())
    {
        if(pending_signal_)
        {
            FL_INFO("SYSTEM", "shutdown_requested", "signal=" << static_cast<int>(pending_signal_));
            requestExit();
        }
        if(flg_exit_)
            break;
        ros::spinOnce();
        if(syncPackages(Measures_))
        {
            if(flg_first_scan_)
            {
                first_lidar_time_ = Measures_.lidar_beg_time;
                p_imu_ -> first_lidar_time = first_lidar_time_;
                flg_first_scan_ = false;
                logMapWrite("first_scan", 0, 0, false, 0, 0);
                continue;
            }

            double t0, t1, t2, t3, t4, t5, match_start, solve_start, svd_time;

            match_time_ = 0;
            kdtree_search_time_ = 0.0;
            solve_time_ = 0;
            solve_const_H_time_ = 0;
            svd_time = 0;
            t0 = omp_get_wtime();

            if(!Measures_.imu.empty())
            {
                const auto& last_imu_msg = Measures_.imu.back();
                latest_raw_gyr_imu_ << last_imu_msg->angular_velocity.x,
                                       last_imu_msg->angular_velocity.y,
                                       last_imu_msg->angular_velocity.z;
            }
            if(pgo_config_.takeover.enabled && p_imu_ -> initialized())
            {
                const double mean_acc_norm = p_imu_ -> get_mean_acc().norm();
                const double acc_scale = mean_acc_norm > 1e-6 ? G_m_s2 / mean_acc_norm : 1.0;
                auto cache_imu = [&](const sensor_msgs::Imu::ConstPtr& imu_msg)
                {
                    pgo::RawImuSample sample;
                    sample.stamp = imu_msg -> header.stamp.toSec();
                    sample.acc << imu_msg -> linear_acceleration.x,
                                  imu_msg -> linear_acceleration.y,
                                  imu_msg -> linear_acceleration.z;
                    sample.acc *= acc_scale;
                    sample.gyr << imu_msg -> angular_velocity.x,
                                  imu_msg -> angular_velocity.y,
                                  imu_msg -> angular_velocity.z;
                    raw_sensor_window_.pushImu(sample);
                };
                for(const auto& imu_msg : Measures_.imu)
                {
                    cache_imu(imu_msg);
                }
                if(Measures_.imu_after_end)
                {
                    cache_imu(Measures_.imu_after_end);
                }
                current_raw_scan_.beg_stamp = Measures_.lidar_beg_time;
                current_raw_scan_.end_stamp = Measures_.lidar_end_time;
                current_raw_scan_.frame_id = frontend_frame_id_ + 1;
                current_raw_scan_.raw_cloud.reset(new PointCloudXYZI(*Measures_.lidar));
                raw_sensor_window_.pushScan(current_raw_scan_);
                applyPendingBackendReset();
            }

            pgo::RelativeOdomPropagator* active_odom_prop =
                (pgo_config_.enabled && pgo_config_.odom_covariance.enabled)
                    ? &rel_odom_propagator_
                    : nullptr;
            p_imu_ -> Process(Measures_, kf_, feats_undistort_, active_odom_prop);
            state_point_ = kf_.get_x();
            if(active_odom_prop && p_imu_->initialized() && !rel_odom_propagator_.isInitialized())
            {
                const Eigen::Matrix3d R_wi_init = state_point_.rot.toRotationMatrix();
                rel_odom_propagator_.resetAtKeyframeFull(
                    lidar_end_time_,
                    getCurrentOdomLidarPose(),
                    R_wi_init,
                    pgo::RelativeOdomPropagator::extractFull15Prior(kf_.get_P(), R_wi_init));
            }
            pos_lid_ =
                state_point_.pos + state_point_.rot * state_point_.offset_T_L_I;
            const V3D predicted_lidar_pos = pos_lid_;
            const bool finite_prediction = !inspect_writes || (predicted_lidar_pos.allFinite() &&
                state_point_.rot.coeffs().allFinite() && state_point_.offset_R_L_I.coeffs().allFinite());
            bool crop_called = false;
            if(inspect_writes) kdtree_delete_counter_ = 0;

            if(feats_undistort_ -> empty() || (feats_undistort_ == NULL))
            {
                if(Measures_.imu.empty())
                    ++skipped_empty_imu_scans_;
                if(map_seeded_) observe_scan(0, 0, finite_prediction);
                logMapWrite("empty", 0, 0, false, 0, 0);
                FL_WARN_EVERY(2.0, "LIDAR", "scan_skipped", "reason=empty_cloud");
                effct_feat_num_ = 0;
                geometry_snapshot_ = pgo::GeometrySnapshot();
                geometry_snapshot_.stamp = lidar_end_time_;
                geometry_snapshot_.frame_id = frontend_frame_id_;
                if(pgo_config_.takeover.enabled || starvation_retry_en_)
                {
                    evaluateNisAndUpdateQuarantine(lidar_end_time_);
                    updateIntervalWorstMetrics();
                }
                updateIntegrityAndLog(lidar_end_time_, false, true);
                if(pgo_config_.takeover.enabled || starvation_retry_en_)
                {
                    submitKeyframeIfNeeded(lidar_end_time_, false);
                }
                publishPgoResults(ros::Time().fromSec(lidar_end_time_));
                continue;
            }

            flg_EKF_inited_ =
                (Measures_.lidar_beg_time - first_lidar_time_) < INIT_TIME ? false
                                                                           : true;
            /*** Segment the map in lidar FOV ***/
            const bool defer_crop = enforce_writes || pgo_config_.takeover.enabled;
            if(!defer_crop)
            {
                laserMapFovSegment(predicted_lidar_pos);
                crop_called = true;
            }

            /*** downsample the feature points in a scan ***/
            downSizeFilterSurf_.setInputCloud(feats_undistort_);
            downSizeFilterSurf_.filter(*feats_down_body_);
            t1 = omp_get_wtime();
            feats_down_size_ = feats_down_body_ -> points.size();
            /*** initialize the frontend map backend ***/
            if(!map_backend_->isInitialized())
            {
                if(inspect_writes && (!finite_prediction || !std::isfinite(lidar_end_time_) || map_seeded_))
                    observe_scan(0, 0, false);
                int seeded_points = 0;
                if(feats_down_size_ > 5 && !map_write_gate_.blocks(map_write_mode_))
                {
                    if(enforce_writes)
                    {
                        laserMapFovSegment(predicted_lidar_pos);
                        crop_called = true;
                    }
                    feats_down_world_ -> resize(feats_down_size_);
                    for(int i = 0; i < feats_down_size_; i++)
                    {
                        pointBodyToWorld(&(feats_down_body_ -> points[i]),
                                         &(feats_down_world_ -> points[i]));
                    }
                    fast_lio::MapInsertContext boot_ctx;
                    boot_ctx.R_wi = state_point_.rot.toRotationMatrix();
                    boot_ctx.t_wi = state_point_.pos;
                    boot_ctx.R_il = state_point_.offset_R_L_I.toRotationMatrix();
                    boot_ctx.t_il = state_point_.offset_T_L_I;
                    boot_ctx.P_pose_post = Eigen::Matrix<double, 6, 6>::Zero();
                    boot_ctx.dense_body = feats_undistort_.get();
                    boot_ctx.frame_id = static_cast<uint32_t>(frontend_frame_id_);
                    boot_ctx.ekf_inited = flg_EKF_inited_;
                    map_backend_->initialize(*feats_down_body_, *feats_down_world_, boot_ctx);
                    if(inspect_writes) map_seeded_ = true;
                    seeded_points = feats_down_size_;
                }
                logMapWrite("bootstrap", feats_down_size_, 0, crop_called, seeded_points, 0);
                continue;
            }
            int featsFromMapNum = static_cast<int>(map_backend_->validCount());
            kdtree_size_st_ = static_cast<int>(map_backend_->totalSize());

            // cout<<"[ mapping ]: In num: "<<feats_undistort->points.size()<<"
            // downsamp "<<feats_down_size<<" Map num: "<<featsFromMapNum<<"effect
            // num:"<<effct_feat_num<<endl;

            /*** ICP and iterated Kalman filter update ***/
            if(feats_down_size_ < 5 && starvation_fine_retry_en_ && feats_undistort_->size() >= 5)
            {
                ++starvation_retry_count_;
                downSizeFilterStarvation_.setInputCloud(feats_undistort_);
                downSizeFilterStarvation_.filter(*feats_down_retry_body_);
                if(static_cast<int>(feats_down_retry_body_->points.size()) >= 5)
                {
                    feats_down_body_.swap(feats_down_retry_body_);
                    feats_down_size_ = static_cast<int>(feats_down_body_->points.size());
                }
            }
            if(feats_down_size_ < 5)
            {
                ++skipped_sparse_scans_;
                observe_scan(0, feats_down_size_, finite_prediction);
                logMapWrite("too_few", feats_down_size_, 0, crop_called, 0, 0);
                FL_WARN_EVERY(2.0, "LIDAR", "scan_skipped", "reason=insufficient_points points=" << feats_down_size_);
                effct_feat_num_ = 0;
                geometry_snapshot_ = pgo::GeometrySnapshot();
                geometry_snapshot_.stamp = lidar_end_time_;
                geometry_snapshot_.frame_id = frontend_frame_id_;
                if(pgo_config_.takeover.enabled || starvation_retry_en_)
                {
                    evaluateNisAndUpdateQuarantine(lidar_end_time_);
                    updateIntervalWorstMetrics();
                }
                updateIntegrityAndLog(lidar_end_time_, false, false);
                if(pgo_config_.takeover.enabled || starvation_retry_en_)
                {
                    submitKeyframeIfNeeded(lidar_end_time_, false);
                }
                publishPgoResults(ros::Time().fromSec(lidar_end_time_));
                continue;
            }

            res_last_.resize(feats_down_size_, 0.0f);
            point_selected_surf_.resize(feats_down_size_, true);
            point_match_weight_.resize(feats_down_size_, 1.0);
            corr_match_weight_.resize(feats_down_size_, 1.0);
            normvec_ -> resize(feats_down_size_);
            feats_down_world_ -> resize(feats_down_size_);

            V3D ext_euler = SO3ToEuler(state_point_.offset_R_L_I);
            fout_pre_ << setw(20) << Measures_.lidar_beg_time - first_lidar_time_
                      << " " << euler_cur_.transpose() << " "
                      << state_point_.pos.transpose() << " " << ext_euler.transpose()
                      << " " << state_point_.offset_T_L_I.transpose() << " "
                      << state_point_.vel.transpose() << " "
                      << state_point_.bg.transpose() << " "
                      << state_point_.ba.transpose() << " " << state_point_.grav
                      << endl;

            if(0) // If you need to see map point, change to "if(1)"
            {
                map_backend_->extractMapPoints(*featsFromMap_);
            }

            map_backend_->prepareMatchBatch(static_cast<size_t>(feats_down_size_));
            int rematch_num = 0;
            bool nearest_search_en = true; //

            t2 = omp_get_wtime();

            /****
          [Degeneracy-Aware modification BEGIN: Degeneracy-Aware project]
          退化方向收紧先验，等价于给这些方向加一条「别动」的伪量测。
          必须在 update 之前做，所以使用的是上一帧算出来的 μ——几何的变化
          远慢于帧率，一帧的滞后可以接受。
       */
            typedef esekfom::esekf<state_ikfom, 12, input_ikfom>::cov cov23;
            P_pose_honest_ = kf_.get_P().block<6, 6>(0, 0);
            bool prior_tightened = false;
            if(degeneracy_params_.mu_ieskf_decouple_en && geometry_snapshot_.mu_valid &&
               degeneracy_params_.mu_bias_thresh > 0.0)
            {
                cov23 P_tight = kf_.get_P();
                if(degen::tightenBiasPriorByMu(geometry_snapshot_.mu,
                                               geometry_snapshot_.V_mu,
                                               geometry_snapshot_.L_char,
                                               degeneracy_params_.mu_bias_thresh,
                                               degeneracy_params_.mu_min_weight,
                                               P_tight))
                {
                    kf_.change_P(P_tight);
                    prior_tightened = true;
                }
            }
            /*** iterated state estimation ***/
            double t_update_start = omp_get_wtime();
            double solve_H_time = 0;
            ++frontend_frame_id_;
            geometry_metrics_.valid = false;
            geometry_metrics_.mu_valid = false;
            geometry_snapshot_ = pgo::GeometrySnapshot();
            geometry_snapshot_.stamp = lidar_end_time_;
            geometry_snapshot_.frame_id = frontend_frame_id_;
            pending_geo_stats_.valid = false;
            state_ikfom x_pred_backup = kf_.get_x();
            cov23 P_pred_backup = kf_.get_P();
            bool ieskf_committed = false;
            kf_.update_iterated_dyn_share_modified(LASER_POINT_COV, solve_H_time, &ieskf_committed);
            if(starvation_fine_retry_en_ &&
               !ieskf_committed &&
               feats_undistort_->size() >= 15)
            {
                ++starvation_retry_count_;
                state_ikfom x_init = kf_.get_x();
                cov23 P_init = kf_.get_P();
                const bool init_committed = ieskf_committed;
                const int init_eff_num = effct_feat_num_;
                const int init_down_size = feats_down_size_;
                const auto init_pending_geo = pending_geo_stats_;
                const auto init_point_selected = point_selected_surf_;
                const std::vector<float> init_res_last = res_last_;
                const std::vector<double> init_point_weight = point_match_weight_;
                const std::vector<double> init_corr_weight = corr_match_weight_;
                const PointCloudXYZI init_normvec = *normvec_;
                downSizeFilterStarvation_.setInputCloud(feats_undistort_);
                downSizeFilterStarvation_.filter(*feats_down_retry_body_);
                const int retry_down_size = static_cast<int>(feats_down_retry_body_->points.size());
                if(retry_down_size > init_down_size)
                {
                    feats_down_body_.swap(feats_down_retry_body_);
                    feats_down_size_ = retry_down_size;
                    res_last_.resize(feats_down_size_, 0.0f);
                    point_selected_surf_.resize(feats_down_size_, true);
                    point_match_weight_.resize(feats_down_size_, 1.0);
                    corr_match_weight_.resize(feats_down_size_, 1.0);
                    normvec_->resize(feats_down_size_);
                    feats_down_world_->resize(feats_down_size_);
                    map_backend_->prepareMatchBatch(static_cast<size_t>(feats_down_size_));
                    kf_.change_x(x_pred_backup);
                    kf_.change_P(P_pred_backup);
                    pending_geo_stats_.valid = false;
                    bool retry_committed = false;
                    double retry_solve_time = 0.0;
                    kf_.update_iterated_dyn_share_modified(LASER_POINT_COV, retry_solve_time, &retry_committed);
                    solve_H_time += retry_solve_time;
                    if(retry_committed &&
                       effct_feat_num_ >= starvation_accept_min_matches_)
                    {
                        ieskf_committed = true;
                        ++starvation_retry_recovered_;
                    }
                    else
                    {
                        feats_down_body_.swap(feats_down_retry_body_);
                        feats_down_size_ = init_down_size;
                        res_last_ = init_res_last;
                        point_selected_surf_ = init_point_selected;
                        point_match_weight_ = init_point_weight;
                        corr_match_weight_ = init_corr_weight;
                        *normvec_ = init_normvec;
                        feats_down_world_->resize(feats_down_size_);
                        map_backend_->prepareMatchBatch(static_cast<size_t>(feats_down_size_));
                        kf_.change_x(x_init);
                        kf_.change_P(P_init);
                        ieskf_committed = init_committed;
                        effct_feat_num_ = init_eff_num;
                        pending_geo_stats_ = init_pending_geo;
                    }
                }
            }
            if(ieskf_committed)
            {
                finalizeGeometryAnalysis();
            }
            else
            {
                pending_geo_stats_.valid = false;
                geometry_metrics_.valid = false;
                geometry_metrics_.mu_valid = false;
                geometry_snapshot_.valid = false;
                geometry_snapshot_.mu_valid = false;
            }
            P_pose_post_ = kf_.get_P().block<6, 6>(0, 0);
            if(frontend_update_log_.is_open())
            {
                // state_point_ still holds the IMU prediction for this scan end.
                const auto write_state = [this](const state_ikfom& state) {
                    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
                    pose.linear() = state.rot.toRotationMatrix();
                    pose.translation() = state.pos;
                    diagnostic::pose(frontend_update_log_, pose);
                    const auto write_vector = [this](const auto& vector) {
                        for(int axis = 0; axis < 3; ++axis)
                            frontend_update_log_ << ',' << vector[axis];
                    };
                    write_vector(state.vel);
                    write_vector(state.bg);
                    write_vector(state.ba);
                };
                frontend_update_log_ << lidar_end_time_ << ',' << frontend_frame_id_
                    << ',' << Measures_.lidar_beg_time << ',' << Measures_.imu.size()
                    << ',' << feats_undistort_->size() << ',' << feats_down_size_
                    << ',' << effct_feat_num_ << ',' << geometry_metrics_.valid
                    << ',' << geometry_metrics_.mu_valid << ',' << prior_tightened;
                write_state(state_point_);
                write_state(kf_.get_x());
                frontend_update_log_ << '\n';
                diagnostic::check(frontend_update_log_, "frontend_update.csv");
            }
            state_point_ = kf_.get_x();
            euler_cur_ = SO3ToEuler(state_point_.rot);
            pos_lid_ =
                state_point_.pos + state_point_.rot * state_point_.offset_T_L_I;
            geoQuat_.x = state_point_.rot.coeffs()[0];
            geoQuat_.y = state_point_.rot.coeffs()[1];
            geoQuat_.z = state_point_.rot.coeffs()[2];
            geoQuat_.w = state_point_.rot.coeffs()[3];

            double t_update_end = omp_get_wtime();

            /******* Evaluate current-frame faults BEFORE publishing odom/health *******/
            evaluateNisAndUpdateQuarantine(lidar_end_time_);
            if(inspect_writes)
                observe_scan(effct_feat_num_, feats_down_size_, finite_prediction && pos_lid_.allFinite() &&
                    state_point_.rot.coeffs().allFinite() && state_point_.offset_R_L_I.coeffs().allFinite());

            /******* Publish odometry & health *******/
            publishOdometry(pubOdomAftMapped_);
            publishHealthStatus(ros::Time().fromSec(lidar_end_time_));
            ++processed_scans_;

            /****
          [Degeneracy-Aware modification BEGIN: Degeneracy-Aware project]
       */
            geometry_metrics_.timestamp = lidar_end_time_;
            gravity_metrics_.quiet = false;
            gravity_metrics_.timestamp = lidar_end_time_;
            if((pgo_config_.enabled && pgo_config_.enable_gravity_factors) || degeneracy_params_.diagnostics_en)
            {
                const double mean_acc_norm = p_imu_ -> get_mean_acc().norm();
                const double accs = mean_acc_norm > 1e-6 ? G_m_s2 / mean_acc_norm : 1.0;
                degen::analyzeGravity(Measures_.imu, state_point_, accs,
                                      degeneracy_params_, gravity_metrics_);
            }
            if(degeneracy_params_.diagnostics_en)
            {
                {

                    const V3D cur_pos = state_point_.pos;
                    if(!traj_initialized_)
                    {
                        traj_last_pos_ = cur_pos;
                        traj_initialized_ = true;
                    }
                    const V3D d = cur_pos - traj_last_pos_;
                    const double d_arc = std::hypot(d.x(), d.y());
                    traj_arc_len_ += d_arc;
                    traj_last_pos_ = cur_pos;

                    traj_metrics_.arc_len = traj_arc_len_;
                    traj_metrics_.z = cur_pos.z();

                    const double WIN_ARC = 10.0;
                    traj_window_.emplace_back(traj_arc_len_, cur_pos.z());
                    while(traj_window_.size() > 2 &&
                          (traj_arc_len_ - traj_window_.front().first > WIN_ARC))
                    {
                        traj_window_.pop_front();
                    }
                    if(traj_window_.size() >= 3)
                    {
                        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
                        const int n = traj_window_.size();
                        for(const auto& q : traj_window_)
                        {
                            sx += q.first;
                            sy += q.second;
                            sxx += q.first * q.first;
                            sxy += q.first * q.second;
                        }
                        const double den = n * sxx - sx * sx;
                        ;
                        traj_metrics_.dz_darc =
                            (std::fabs(den) > 1e-9) ? (n * sxy - sx * sy) / den : 0.0;
                    }

                    // 低动态窗口只负责刷新 pitch 估计；积分必须对全部弧长做。
                    // 若把积分也关进 if 里，z_pred 会按 quiet 占空比等比例少算
                    // （占空比 1/3 就只有真值的 1/3），闭环判据失去意义。
                    if(gravity_metrics_.quiet)
                    {
                        traj_pitch_hold_rad_ =
                            gravity_metrics_.att_res_pitch / degen::kRad2Deg;
                    }
                    traj_z_pred_ += std::sin(traj_pitch_hold_rad_) * d_arc;
                    traj_metrics_.z_pred = traj_z_pred_;

                    // 地面真水平时位移 d 垂直于真重力，估计器里的 dz 就全由重力
                    // 估计的倾斜决定：dz_grav = (d.x*g.x + d.y*g.y) / (-g.z)。
                    // 与前端状态同源，仅用于关联诊断，不能作为独立地面真值。
                    {
                        const V3D& g = gravity_metrics_.grav_w;
                        const double gz = -g.z();
                        if(std::fabs(gz) > 1e-6)
                        {
                            traj_z_grav_ += (d.x() * g.x() + d.y() * g.y()) / gz;
                        }
                    }
                    traj_metrics_.z_grav = traj_z_grav_;
                };

                // 一帧一行 CSV + 终端彩色摘要（终端由 debug_en 单独控制）
                degeneracy_logger_.write(geometry_metrics_, gravity_metrics_,
                                         traj_metrics_, frontend_frame_id_, state_point_);
                degen::printConsole(geometry_metrics_, gravity_metrics_, traj_metrics_,
                                    degeneracy_params_);
            }
            updateIntervalWorstMetrics();
            updateIntegrityAndLog(lidar_end_time_, ieskf_committed, false);
            submitKeyframeIfNeeded(lidar_end_time_, ieskf_committed);
            {
                const Eigen::Vector3d v_now(state_point_.vel[0], state_point_.vel[1], state_point_.vel[2]);
                const Eigen::Quaterniond q_now =
                    Eigen::Quaterniond(state_point_.rot.toRotationMatrix()).normalized();
                Eigen::Matrix3d P_v_now = kf_.get_P().block<3, 3>(12, 12);
                P_v_now = 0.5 * (P_v_now + P_v_now.transpose());
                if(std::isfinite(lidar_end_time_) && v_now.allFinite() && q_now.coeffs().allFinite())
                {
                    has_prev_imu_vel_ = true;
                    prev_imu_vel_stamp_ = lidar_end_time_;
                    prev_imu_vel_world_ = v_now;
                    prev_imu_rot_world_ = q_now;
                    prev_imu_vel_cov_ = P_v_now.allFinite() ? P_v_now : Eigen::Matrix3d::Zero();
                }
            }
            publishPgoResults(ros::Time().fromSec(lidar_end_time_));
            publishDegeneracyInfo(ros::Time().fromSec(lidar_end_time_), state_point_);
            /****
          [Degeneracy-Aware modification END: Degeneracy-Aware project
         publisher]
       */

            /*** add the feature points to map kdtree ***/
            t3 = omp_get_wtime();
            const bool resumed = map_write_gate_.state() == map_protection::State::RecoveryCandidate &&
                                 tryResumeMapWrites();
            int incremental_ops = 0;
            if(map_protection::canCommitMapAndKeyframe(
                   ieskf_committed, map_write_gate_.blocks(map_write_mode_), nis_quarantine_active_))
            {
                // Gate the first isolated scan's crop too; matching has already read the old tree.
                if(defer_crop && !resumed)
                {
                    laserMapFovSegment(predicted_lidar_pos);
                    crop_called = true;
                }
                incremental_ops = mapIncremental();
            }
            else
            {
                add_point_size_ = 0;
                kdtree_incremental_time_ = kdtree_delete_time_ = 0.0;
            }
            t5 = omp_get_wtime();
            logMapWrite("update", feats_down_size_, effct_feat_num_, crop_called, 0, incremental_ops);

            /******* Publish points *******/
            if(path_en_)
                publishPath(pubPath_);
            if(scan_pub_en_ || pcd_save_en_)
                publishFrameWorld(pubLaserCloudFull_);
            if(scan_pub_en_ && scan_body_pub_en_)
                publishFrameBody(pubLaserCloudFull_body_);
            // publish_effect_world(pubLaserCloudEffect);
            // publish_map(pubLaserCloudMap);

            /*** Debug variables ***/
            if(runtime_pos_log_)
            {
                frame_num++;
                kdtree_size_end_ = static_cast<int>(map_backend_->totalSize());
                aver_time_consu = aver_time_consu * (frame_num - 1) / frame_num +
                                  (t5 - t0) / frame_num;
                aver_time_icp = aver_time_icp * (frame_num - 1) / frame_num +
                                (t_update_end - t_update_start) / frame_num;
                aver_time_match = aver_time_match * (frame_num - 1) / frame_num +
                                  (match_time_) / frame_num;
                aver_time_incre = aver_time_incre * (frame_num - 1) / frame_num +
                                  (kdtree_incremental_time_) / frame_num;
                aver_time_solve = aver_time_solve * (frame_num - 1) / frame_num +
                                  (solve_time_ + solve_H_time) / frame_num;
                aver_time_const_H_time =
                    aver_time_const_H_time * (frame_num - 1) / frame_num +
                    solve_time_ / frame_num;
                ensureTimingCapacity(time_log_counter_);
                T1_[time_log_counter_] = Measures_.lidar_beg_time;
                s_plot_[time_log_counter_] = t5 - t0;
                s_plot2_[time_log_counter_] = feats_undistort_ -> points.size();
                s_plot3_[time_log_counter_] = kdtree_incremental_time_;
                s_plot4_[time_log_counter_] = kdtree_search_time_;
                s_plot5_[time_log_counter_] = kdtree_delete_counter_;
                s_plot6_[time_log_counter_] = kdtree_delete_time_;
                s_plot7_[time_log_counter_] = kdtree_size_st_;
                s_plot8_[time_log_counter_] = kdtree_size_end_;
                s_plot9_[time_log_counter_] = aver_time_consu;
                s_plot10_[time_log_counter_] = add_point_size_;
                time_log_counter_++;
                FL_DETAIL("PERF", "frontend", "frame=" << frontend_frame_id_ << " preprocess_ms=" << (t1 - t0) * 1000.0 << " match_ms=" << aver_time_match * 1000.0 << " solve_ms=" << aver_time_solve * 1000.0 << " map_ms=" << (t5 - t3) * 1000.0 << " total_ms=" << aver_time_consu * 1000.0);
                ext_euler = SO3ToEuler(state_point_.offset_R_L_I);
                fout_out_ << setw(20) << Measures_.lidar_beg_time - first_lidar_time_
                          << " " << euler_cur_.transpose() << " "
                          << state_point_.pos.transpose() << " "
                          << ext_euler.transpose() << " "
                          << state_point_.offset_T_L_I.transpose() << " "
                          << state_point_.vel.transpose() << " "
                          << state_point_.bg.transpose() << " "
                          << state_point_.ba.transpose() << " " << state_point_.grav
                          << " " << feats_undistort_ -> points.size() << endl;
                dumpLioStateToLog(fp_pos_log_);
            }
        }

        rate.sleep();
    }

    if(pgo_backend_)
        pgo_backend_ -> stop();
    FL_INFO("FRONTEND", "integrity",
            "input_scans=" << input_lidar_scans_
            << " processed_scans=" << processed_scans_
            << " skipped_empty_imu=" << skipped_empty_imu_scans_
            << " skipped_sparse=" << skipped_sparse_scans_
            << " starvation_retries=" << starvation_retry_count_
            << " starvation_recovered=" << starvation_retry_recovered_);
    std::cerr << "[FASTLIO][FRONTEND] event=integrity"
              << " input_scans=" << input_lidar_scans_
              << " processed_scans=" << processed_scans_
              << " skipped_empty_imu=" << skipped_empty_imu_scans_
              << " skipped_sparse=" << skipped_sparse_scans_
              << " starvation_retries=" << starvation_retry_count_
              << " starvation_recovered=" << starvation_retry_recovered_
              << std::endl;
    publishPgoResults(ros::Time().fromSec(lidar_end_time_));
    saveOutputs();
}

void LaserMapper::updateIntervalWorstMetrics(void)
{
    if(!pgo_config_.enabled || !pgo_config_.odom_covariance.enabled)
    {
        return;
    }
    interval_covariance_.add(geometry_snapshot_, lidar_end_time_, frontend_frame_id_, pgo_config_.odom_covariance);
    if(rel_odom_propagator_.isInitialized())
    {
        Eigen::Isometry3d imu_T_lidar = Eigen::Isometry3d::Identity();
        imu_T_lidar.linear() = state_point_.offset_R_L_I.toRotationMatrix();
        imu_T_lidar.translation() = state_point_.offset_T_L_I;
        const Eigen::Isometry3d curr_pose_lidar = getCurrentOdomLidarPose();
        pgo::CorrelatedOdomSummary corr_summary;
        const bool have_summary = rel_odom_propagator_.terminalCorrelatedSummary(
            state_point_.rot.toRotationMatrix(), imu_T_lidar, curr_pose_lidar, corr_summary);
        pgo::Matrix6 cov_lidar = pgo::Matrix6::Zero();
        if(rel_odom_propagator_.terminalLidarRightCovariance(
               state_point_.rot.toRotationMatrix(), imu_T_lidar, curr_pose_lidar, cov_lidar))
        {
            interval_covariance_.setPropagatedLidarCovariance(
                cov_lidar,
                rel_odom_propagator_.effectiveStartPoseLidar(),
                curr_pose_lidar,
                lidar_end_time_,
                frontend_frame_id_,
                have_summary ? &corr_summary : nullptr);
        }
    }
}

void LaserMapper::saveOutputs()
{
    if(outputs_saved_)
        return;
    outputs_saved_ = true;
    if(pgo_pcd_save_en_)
    {
        if(!pgo_backend_ || !pgo_config_.enabled)
        {
            FL_WARN("SAVE", "skipped", "source=pgo reason=backend_disabled");
        }
        else
        {
            try
            {
                PgoSnapshot snapshot;
                if(!pgo_backend_ -> getSnapShot(snapshot))
                {
                    FL_WARN("SAVE", "skipped", "source=pgo reason=no_snapshot");
                }
                else
                {
                    const std::size_t points = pgo::saveGlobalMapPcd(snapshot, pgo_config_.global_map_voxel_leaf, pgo_pcd_save_path_);
                    FL_INFO("SAVE", "completed", "source=pgo file=" << pgo_pcd_save_path_ << " batch=" << snapshot.version << " keyframes=" << snapshot.keyframes.size() << " points=" << points << " coordinate_frame=map");
                }
            }
            catch(const std::exception& error)
            {
                FL_ERROR("SAVE", "failed", "source=pgo file=" << pgo_pcd_save_path_ << " reason=" << error.what());
            }
        }
    }
    /**************** save map ****************/
    /* 1. make sure you have enough memories
  /* 2. pcd save will largely influence the real-time performences **/
    if(pcl_wait_save_ -> size() > 0 && pcd_save_en_)
    {
        string file_name = string("scans.pcd");
        string all_points_dir(root_dir_ + "PCD/" + file_name);
        pcl::PCDWriter pcd_writer;
        FL_INFO("SAVE", "frontend_map", "file=" << all_points_dir);
        pcd_writer.writeBinary(all_points_dir, *pcl_wait_save_);
    }

    fout_out_.close();
    fout_pre_.close();
    degeneracy_logger_.close();
    diagnostic::check(frontend_update_log_, "frontend_update.csv", true);
    if(frontend_update_log_.is_open()) frontend_update_log_.close();
    diagnostic::check(map_write_log_, "map_write.csv", true);
    map_write_log_.close();
    pgo_publication_log_.close();
    if(online_published_log_.is_open())
    {
        diagnostic::check(online_published_log_, "online_published_poses.csv", true);
        online_published_log_.close();
    }
    if(integrity_log_.is_open())
    {
        diagnostic::check(integrity_log_, "integrity_log.csv", true);
        integrity_log_.close();
    }
    writeIntegritySummary();

    if(runtime_pos_log_)
    {
        vector<double> t, s_vec, s_vec2, s_vec3, s_vec4, s_vec5, s_vec6, s_vec7;
        FILE* fp2;
        string log_dir = root_dir_ + "/Log/fast_lio_time_log.csv";
        fp2 = fopen(log_dir.c_str(), "w");
        if(!fp2)
        {
            FL_ERROR("DIAGNOSTICS", "open_failed", "file=" << log_dir);
            return;
        }
        fprintf(fp2, "time_stamp, total time, scan point size, incremental time, "
                     "search time, delete size, delete time, tree size st, tree "
                     "size end, add point size, preprocess time\n");
        for(int i = 0; i < time_log_counter_; i++)
        {
            fprintf(fp2, "%0.8f,%0.8f,%d,%0.8f,%0.8f,%d,%0.8f,%d,%d,%d,%0.8f\n",
                    T1_[i], s_plot_[i], int(s_plot2_[i]), s_plot3_[i], s_plot4_[i],
                    int(s_plot5_[i]), s_plot6_[i], int(s_plot7_[i]), int(s_plot8_[i]),
                    int(s_plot10_[i]), s_plot11_[i]);
            t.push_back(T1_[i]);
            s_vec.push_back(s_plot9_[i]);
            s_vec2.push_back(s_plot3_[i] + s_plot6_[i]);
            s_vec3.push_back(s_plot4_[i]);
            s_vec5.push_back(s_plot_[i]);
        }
        fclose(fp2);
    }
}
