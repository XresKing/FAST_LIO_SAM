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
#include "IMU_Processing.hpp"
#include "pgo_measurements.hpp"
#include <Eigen/src/Core/Matrix.h>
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
    if(pgo_backend_)
        pgo_backend_ -> stop();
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
    nh_.param<bool>("pcd_save/pcd_save_en", pcd_save_en_, false);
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

    nh_.param<bool>("pgo_backend/enable", pgo_config_.enabled, false);
    nh_.param<double>("pgo_backend/keyframe_distance",
                      pgo_config_.keyframe_distance, 1.0);
    nh_.param<double>("pgo_backend/keyframe_angle_deg",
                      pgo_config_.keyframe_angle_deg, 10.0);
    nh_.param<double>("pgo_backend/keyframe_max_interval",
                      pgo_config_.keyframe_max_interval, 2.0);
    nh_.param<double>("pgo_backend/keyframe_voxel_leaf",
                      pgo_config_.keyframe_voxel_leaf, 0.4);
    nh_.param<bool>("pgo_backend/enable_loop_factors",
                    pgo_config_.enable_loop_factors, false);
    nh_.param<int>("pgo_backend/loop_min_index_gap",
                   pgo_config_.loop_min_index_gap, 50);
    nh_.param<int>("pgo_backend/loop_candidate_num",
                   pgo_config_.loop_candidate_num, 5);
    nh_.param<int>("pgo_backend/loop_submap_half_width",
                   pgo_config_.loop_submap_half_width, 10);
    nh_.param<double>("pgo_backend/loop_min_time_gap",
                      pgo_config_.loop_min_time_gap, 30.0);
    nh_.param<double>("pgo_backend/loop_search_radius",
                      pgo_config_.loop_search_radius, 15.0);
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
    nh_.param<double>("pgo_backend/gicp_voxel_leaf", pgo_config_.gicp_voxel_leaf,
                      0.3);
    nh_.param<bool>("pgo_backend/publish_global_map",
                    pgo_config_.publish_global_map, false);
    nh_.param<double>("pgo_backend/global_map_voxel_lear",
                      pgo_config_.global_map_voxel_lear, 0.1);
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
    if(!pgo_config_.odom_covariance.valid())
    {
        ROS_WARN("[PGO] Invalid covariance configuration; using fixed baseline noise.");
        pgo_config_.odom_covariance = pgo::CovarianceConfig();
    }
    ROS_INFO_STREAM(
        ANSI_COLOR_GREEN
        << "Degeneracy-Aware: subspace_projection="
        << (degeneracy_params_.degeneracy_aware_subspace_projection ? "ON"
                                                                    : "OFF")
        << ", diagnostics=" << (degeneracy_params_.diagnostics_en ? "ON" : "OFF")
        << ", lambda_thresh=" << degeneracy_params_.lambda_thresh
        << " (trans=" << degeneracy_params_.lambda_thresh_trans
        << ", rot=" << degeneracy_params_.lambda_thresh_rot << ")"
        << ", lambda_safe_norm=" << degeneracy_params_.lambda_safe_norm
        << ", mu_thresh=" << degeneracy_params_.mu_thresh << ", legacy_h_atten="
        << (degeneracy_params_.legacy_h_attenuation_en ? "ON" : "OFF")
        << ", debug=" << (degeneracy_params_.debug_en ? "ON" : "OFF")
        << ANSI_COLOR_RESET);
    if(degeneracy_params_.diagnostics_en)
    {
        ROS_INFO_STREAM(ANSI_COLOR_CYAN
                        << "/fast_lio/eigenvalues layout: [0..5]lambda_norm "
                           "[6..11]diag_norm(x,y,z,roll,pitch,yaw) "
                        << "[12..14]lambda_t [15..17]lambda_r [18]cond [19]L_char "
                           "[20]mean_res [21]n_feat"
                        << ANSI_COLOR_RESET);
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
    cout << "p_pre->lidar_type " << p_pre_ -> lidar_type << endl;

    path_.header.stamp = ros::Time::now();
    path_.header.frame_id = "camera_init";

    fov_deg_actual_ = (fov_deg_ + 10.0) > 179.9 ? 179.9 : (fov_deg_ + 10.0);
    half_fov_cos_ = cos((fov_deg_actual_)*0.5 * PI_M / 180.0);

    featsArray_.reset(new PointCloudXYZI());

    downSizeFilterSurf_.setLeafSize(filter_size_surf_min_, filter_size_surf_min_,
                                    filter_size_surf_min_);
    downSizeFilterMap_.setLeafSize(filter_size_map_min_, filter_size_map_min_,
                                   filter_size_map_min_);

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

    ROS_INFO("\033[32m" "=================================================\n" "\033[0m");
    ROS_INFO("\033[32m" "           [PGO] Backend started\n" "\033[0m");
    ROS_INFO("\033[32m" "=================================================\n" "\033[0m");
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
        cout << "~~~~" << ROOT_DIR << " file opened" << endl;
    else
        cout << "~~~~" << ROOT_DIR << " doesn't exist" << endl;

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
            ROS_ERROR_STREAM("[diagnostics] Cannot create run directory: " << error.message());
            diagnostics_directory_.clear();
        }
        else
        {
            pgo_config_.diagnostics_directory = diagnostics_directory_;
            if(diagnostic::open(pgo_publication_log_, diagnostics_directory_ + "/pgo_publications.csv"))
                pgo_publication_log_ << "batch,stamp,keyframes,map_published,map_points\n";
            const std::string csv = degeneracy_params_.path_to_logs.empty()
                ? diagnostics_directory_ + "/degeneracy_log.csv" : degeneracy_params_.path_to_logs;
            degeneracy_logger_.open(csv);
            std::ofstream metadata;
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
                         << "\nhistory=all_nodes_each_successful_batch; final_batch=last_successful_batch_after_drain"
                         << "\nmap_topic=/pgo/map; map_frame=map; map_version=published_graph_version"
                         << "\nfrontend_pcd=" << root_dir_ << "PCD/scans.pcd"
                         << "\nfrontend_pcd_frame=camera_init; pcd_is_not_optimized_map\n";
                // Capture loaded parameters (including launch overrides), plus resolved
                // defaults and sanitized backend values used by this process below.
                for(const char* key : {"common", "mapping", "preprocess", "publish", "pcd_save",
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
                LOG_EFFECTIVE(pgo_config_.keyframe_voxel_leaf);
                LOG_EFFECTIVE(pgo_config_.enable_loop_factors);
                LOG_EFFECTIVE(pgo_config_.loop_min_index_gap);
                LOG_EFFECTIVE(pgo_config_.loop_candidate_num);
                LOG_EFFECTIVE(pgo_config_.loop_submap_half_width);
                LOG_EFFECTIVE(pgo_config_.loop_min_time_gap);
                LOG_EFFECTIVE(pgo_config_.loop_search_radius);
                LOG_EFFECTIVE(pgo_config_.icp_max_iterations);
                LOG_EFFECTIVE(pgo_config_.icp_min_inliers);
                LOG_EFFECTIVE(pgo_config_.icp_min_inlier_ratio);
                LOG_EFFECTIVE(pgo_config_.icp_max_correspondence);
                LOG_EFFECTIVE(pgo_config_.icp_fitness_threshold);
                LOG_EFFECTIVE(pgo_config_.gicp_voxel_leaf);
                LOG_EFFECTIVE(pgo_config_.publish_global_map);
                LOG_EFFECTIVE(pgo_config_.global_map_voxel_lear);
                LOG_EFFECTIVE(pgo_config_.enable_gravity_factors);
                LOG_EFFECTIVE(pgo_config_.gravity_factor_sigma_deg);
                LOG_EFFECTIVE(pgo_config_.odom_covariance.enabled);
                LOG_EFFECTIVE(pgo_config_.odom_covariance.rotation_sigma);
                LOG_EFFECTIVE(pgo_config_.odom_covariance.translation_sigma);
                LOG_EFFECTIVE(pgo_config_.odom_covariance.lambda_floor);
                LOG_EFFECTIVE(pgo_config_.odom_covariance.max_inflation);
                LOG_EFFECTIVE(pgo_config_.gravity_max_imu_age);
                LOG_EFFECTIVE(pgo_config_.gravity_max_acc_norm_error);
                LOG_EFFECTIVE(pgo_config_.gravity_max_acc_std);
                LOG_EFFECTIVE(pgo_config_.gravity_max_gyr_norm);
                LOG_EFFECTIVE(num_max_iterations_);
                LOG_EFFECTIVE(filter_size_surf_min_);
                LOG_EFFECTIVE(filter_size_map_min_);
                LOG_EFFECTIVE(cube_len_);
                LOG_EFFECTIVE(time_sync_en_);
                LOG_EFFECTIVE(time_diff_lidar_to_imu_);
                LOG_EFFECTIVE(extrinsic_est_en_);
                LOG_EFFECTIVE(degeneracy_params_.diagnostics_en);
                LOG_EFFECTIVE(degeneracy_params_.degeneracy_aware_subspace_projection);
                LOG_EFFECTIVE(degeneracy_params_.lambda_thresh_trans);
                LOG_EFFECTIVE(degeneracy_params_.lambda_thresh_rot);
                LOG_EFFECTIVE(degeneracy_params_.lambda_safe_norm);
                LOG_EFFECTIVE(degeneracy_params_.mu_thresh);
                LOG_EFFECTIVE(degeneracy_params_.legacy_h_attenuation_en);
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
            ROS_INFO_STREAM("[diagnostics] Run directory: " << diagnostics_directory_);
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
    if(pgo_config_.enabled)
    {
        pubPgoOdom_ = nh.advertise<nav_msgs::Odometry>("/pgo/odometry", 100);
        pubPgoPath_ = nh.advertise<nav_msgs::Path>("/pgo/path", 1, true);
        pubPgoMap_ = nh.advertise<sensor_msgs::PointCloud2>("/pgo/map", 1, true);
        pubLoopMarkers_ = nh.advertise<visualization_msgs::MarkerArray>(
            "/pgo/loop_markers", 1, true);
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

void LaserMapper::pointsCacheCollect()
{
    PointVector points_history;
    ikdtree_.acquire_removed_points(points_history);
    // for (const auto &point : points_history) featsArray_->push_back(point);
}

void LaserMapper::laserMapFovSegment()
{
    cub_needrm_.clear();
    kdtree_delete_counter_ = 0;
    kdtree_delete_time_ = 0.0;
    pointBodyToWorld(XAxisPoint_body_, XAxisPoint_world_);
    V3D pos_LiD = pos_lid_;
    if(!Localmap_Initialized_)
    {
        for(int i = 0; i < 3; i++)
        {
            LocalMap_Points_.vertex_min[i] = pos_LiD(i) - cube_len_ / 2.0;
            LocalMap_Points_.vertex_max[i] = pos_LiD(i) + cube_len_ / 2.0;
        }
        Localmap_Initialized_ = true;
        return;
    }
    float dist_to_map_edge[3][2];
    bool need_move = false;
    for(int i = 0; i < 3; i++)
    {
        dist_to_map_edge[i][0] = fabs(pos_LiD(i) - LocalMap_Points_.vertex_min[i]);
        dist_to_map_edge[i][1] = fabs(pos_LiD(i) - LocalMap_Points_.vertex_max[i]);
        if(dist_to_map_edge[i][0] <= mov_threshold_ * det_range_ ||
           dist_to_map_edge[i][1] <= mov_threshold_ * det_range_)
            need_move = true;
    }
    if(!need_move)
        return;
    BoxPointType New_LocalMap_Points, tmp_boxpoints;
    New_LocalMap_Points = LocalMap_Points_;
    float mov_dist =
        max((cube_len_ - 2.0 * mov_threshold_ * det_range_) * 0.5 * 0.9,
            double(det_range_ * (mov_threshold_ - 1)));
    for(int i = 0; i < 3; i++)
    {
        tmp_boxpoints = LocalMap_Points_;
        if(dist_to_map_edge[i][0] <= mov_threshold_ * det_range_)
        {
            New_LocalMap_Points.vertex_max[i] -= mov_dist;
            New_LocalMap_Points.vertex_min[i] -= mov_dist;
            tmp_boxpoints.vertex_min[i] = LocalMap_Points_.vertex_max[i] - mov_dist;
            cub_needrm_.push_back(tmp_boxpoints);
        }
        else if(dist_to_map_edge[i][1] <= mov_threshold_ * det_range_)
        {
            New_LocalMap_Points.vertex_max[i] += mov_dist;
            New_LocalMap_Points.vertex_min[i] += mov_dist;
            tmp_boxpoints.vertex_max[i] = LocalMap_Points_.vertex_min[i] + mov_dist;
            cub_needrm_.push_back(tmp_boxpoints);
        }
    }
    LocalMap_Points_ = New_LocalMap_Points;

    pointsCacheCollect();
    double delete_begin = omp_get_wtime();
    if(cub_needrm_.size() > 0)
        kdtree_delete_counter_ = ikdtree_.Delete_Point_Boxes(cub_needrm_);
    kdtree_delete_time_ = omp_get_wtime() - delete_begin;
}

void LaserMapper::standardPclCallback(
    const sensor_msgs::PointCloud2::ConstPtr& msg)
{
    mtx_buffer_.lock();
    scan_count_++;
    double preprocess_start_time = omp_get_wtime();
    sensor_msgs::PointCloud2::ConstPtr input = msg;
    if(geode_negative_point_time_en_)
    {
        sensor_msgs::PointCloud2 normalized = *msg;
        double min_offset = std::numeric_limits<double>::infinity();
        sensor_msgs::PointCloud2ConstIterator<float> time_it(*msg, "time");
        const auto time_end = time_it.end();
        for(; time_it != time_end; ++time_it)
            if(std::isfinite(*time_it))
                min_offset = std::min(min_offset, static_cast<double>(*time_it));
        if(!std::isfinite(min_offset))
        {
            ROS_ERROR_THROTTLE(5.0, "GEODE point-time normalization found no finite times");
            mtx_buffer_.unlock();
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
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer_.clear();
    }

    PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
    p_pre_ -> process(input, ptr);
    lidar_buffer_.push_back(ptr);
    time_buffer_.push_back(input -> header.stamp.toSec());
    last_timestamp_lidar_ = input -> header.stamp.toSec();
    ensureTimingCapacity(scan_count_);
    s_plot11_[scan_count_] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer_.unlock();
    sig_buffer_.notify_all();
}

void LaserMapper::livoxPclCallback(
    const livox_ros_driver2::CustomMsg::ConstPtr& msg)
{
    mtx_buffer_.lock();
    double preprocess_start_time = omp_get_wtime();
    scan_count_++;
    if(msg -> header.stamp.toSec() < last_timestamp_lidar_)
    {
        ROS_ERROR("lidar loop back, clear buffer");
        lidar_buffer_.clear();
    }
    last_timestamp_lidar_ = msg -> header.stamp.toSec();

    if(!time_sync_en_ &&
       abs(last_timestamp_imu_ - last_timestamp_lidar_) > 10.0 &&
       !imu_buffer_.empty() && !lidar_buffer_.empty())
    {
        printf("IMU and LiDAR not Synced, IMU time: %lf, lidar header time: %lf \n",
               last_timestamp_imu_, last_timestamp_lidar_);
    }

    if(time_sync_en_ && !timediff_set_flg_ &&
       abs(last_timestamp_lidar_ - last_timestamp_imu_) > 1 &&
       !imu_buffer_.empty())
    {
        timediff_set_flg_ = true;
        timediff_lidar_wrt_imu_ = last_timestamp_lidar_ + 0.1 - last_timestamp_imu_;
        printf("Self sync IMU and LiDAR, time diff is %.10lf \n",
               timediff_lidar_wrt_imu_);
    }

    PointCloudXYZI::Ptr ptr(new PointCloudXYZI());
    p_pre_ -> process(msg, ptr);
    lidar_buffer_.push_back(ptr);
    time_buffer_.push_back(last_timestamp_lidar_);

    ensureTimingCapacity(scan_count_);
    s_plot11_[scan_count_] = omp_get_wtime() - preprocess_start_time;
    mtx_buffer_.unlock();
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

    mtx_buffer_.lock();

    if(timestamp < last_timestamp_imu_)
    {
        ROS_WARN("imu loop back, clear buffer");
        imu_buffer_.clear();
    }

    last_timestamp_imu_ = timestamp;

    imu_buffer_.push_back(msg);
    mtx_buffer_.unlock();
    sig_buffer_.notify_all();
}

bool LaserMapper::syncPackages(MeasureGroup& meas)
{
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
            ROS_WARN("Too few input point cloud!\n");
        }
        else if(meas.lidar -> points.back().curvature / double(1000) <
                0.5 * lidar_mean_scantime_)
        {
            lidar_end_time_ = meas.lidar_beg_time + lidar_mean_scantime_;
        }
        else
        {
            scan_num_++;
            lidar_end_time_ = meas.lidar_beg_time +
                              meas.lidar -> points.back().curvature / double(1000);
            lidar_mean_scantime_ +=
                (meas.lidar -> points.back().curvature / double(1000) -
                 lidar_mean_scantime_) /
                scan_num_;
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
    double imu_time = imu_buffer_.front() -> header.stamp.toSec();
    meas.imu.clear();
    while((!imu_buffer_.empty()) && (imu_time < lidar_end_time_))
    {
        imu_time = imu_buffer_.front() -> header.stamp.toSec();
        if(imu_time > lidar_end_time_)
            break;
        meas.imu.push_back(imu_buffer_.front());
        imu_buffer_.pop_front();
    }

    lidar_buffer_.pop_front();
    time_buffer_.pop_front();
    lidar_pushed_ = false;
    return true;
}

void LaserMapper::mapIncremental()
{
    PointVector PointToAdd;
    PointVector PointNoNeedDownsample;
    PointToAdd.reserve(feats_down_size_);
    PointNoNeedDownsample.reserve(feats_down_size_);
    for(int i = 0; i < feats_down_size_; i++)
    {
        /* transform to world frame */
        pointBodyToWorld(&(feats_down_body_ -> points[i]),
                         &(feats_down_world_ -> points[i]));
        /* decide if need add to map */
        if(!Nearest_Points_[i].empty() && flg_EKF_inited_)
        {
            const PointVector& points_near = Nearest_Points_[i];
            bool need_add = true;
            BoxPointType Box_of_Point;
            PointType downsample_result, mid_point;
            mid_point.x =
                floor(feats_down_world_ -> points[i].x / filter_size_map_min_) *
                    filter_size_map_min_ +
                0.5 * filter_size_map_min_;
            mid_point.y =
                floor(feats_down_world_ -> points[i].y / filter_size_map_min_) *
                    filter_size_map_min_ +
                0.5 * filter_size_map_min_;
            mid_point.z =
                floor(feats_down_world_ -> points[i].z / filter_size_map_min_) *
                    filter_size_map_min_ +
                0.5 * filter_size_map_min_;
            float dist = calc_dist(feats_down_world_ -> points[i], mid_point);
            if(fabs(points_near[0].x - mid_point.x) > 0.5 * filter_size_map_min_ &&
               fabs(points_near[0].y - mid_point.y) > 0.5 * filter_size_map_min_ &&
               fabs(points_near[0].z - mid_point.z) > 0.5 * filter_size_map_min_)
            {
                PointNoNeedDownsample.push_back(feats_down_world_ -> points[i]);
                continue;
            }
            for(int readd_i = 0; readd_i < NUM_MATCH_POINTS; readd_i++)
            {
                if(points_near.size() < NUM_MATCH_POINTS)
                    break;
                if(calc_dist(points_near[readd_i], mid_point) < dist)
                {
                    need_add = false;
                    break;
                }
            }
            if(need_add)
                PointToAdd.push_back(feats_down_world_ -> points[i]);
        }
        else
        {
            PointToAdd.push_back(feats_down_world_ -> points[i]);
        }
    }

    double st_time = omp_get_wtime();
    add_point_size_ = ikdtree_.Add_Points(PointToAdd, true);
    ikdtree_.Add_Points(PointNoNeedDownsample, false);
    add_point_size_ = PointToAdd.size() + PointNoNeedDownsample.size();
    kdtree_incremental_time_ = omp_get_wtime() - st_time;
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
            cout << "current scan saved to /PCD/" << all_points_dir << endl;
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
    pubOdomAftMapped_.publish(odomAftMapped_);
    auto P = kf_.get_P();
    for(int i = 0; i < 6; i++)
    {
        int k = i < 3 ? i + 3 : i - 3;
        odomAftMapped_.pose.covariance[i * 6 + 0] = P(k, 3);
        odomAftMapped_.pose.covariance[i * 6 + 1] = P(k, 4);
        odomAftMapped_.pose.covariance[i * 6 + 2] = P(k, 5);
        odomAftMapped_.pose.covariance[i * 6 + 3] = P(k, 0);
        odomAftMapped_.pose.covariance[i * 6 + 4] = P(k, 1);
        odomAftMapped_.pose.covariance[i * 6 + 5] = P(k, 2);
    }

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
    geometry_metrics_.valid = false;
    geometry_metrics_.mu_valid = false;
    geometry_snapshot_ = pgo::GeometrySnapshot();
    geometry_snapshot_.stamp = lidar_end_time_;
    geometry_snapshot_.frame_id = frontend_frame_id_;
    laserCloudOri_ -> resize(feats_down_size_);
    corr_normvect_ -> resize(feats_down_size_);
    total_residual_ = 0.0;

/** closest surface search and residual computation **/
#ifdef MP_EN
    omp_set_num_threads(MP_PROC_NUM);
#pragma omp parallel for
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

        vector<float> pointSearchSqDis(NUM_MATCH_POINTS);

        auto& points_near = Nearest_Points_[i];

        if(ekfom_data.converge)
        {
            /** Find the closest surfaces in the map **/
            ikdtree_.Nearest_Search(point_world, NUM_MATCH_POINTS, points_near,
                                    pointSearchSqDis);
            point_selected_surf_[i] =
                points_near.size() < NUM_MATCH_POINTS
                    ? false
                    : pointSearchSqDis[NUM_MATCH_POINTS - 1] > 5 ? false : true;
        }

        if(!point_selected_surf_[i])
            continue;

        VF(4)
        pabcd;
        point_selected_surf_[i] = false;
        if(esti_plane(pabcd, points_near, 0.1f))
        {
            float pd2 = pabcd(0) * point_world.x + pabcd(1) * point_world.y +
                        pabcd(2) * point_world.z + pabcd(3);
            float s = 1 - 0.9 * fabs(pd2) / sqrt(p_body.norm());

            if(s > 0.9)
            {
                point_selected_surf_[i] = true;
                normvec_ -> points[i].x = pabcd(0);
                normvec_ -> points[i].y = pabcd(1);
                normvec_ -> points[i].z = pabcd(2);
                normvec_ -> points[i].intensity = pd2;
                res_last_[i] = abs(pd2);
            }
        }
    }

    effct_feat_num_ = 0;

    for(int i = 0; i < feats_down_size_; i++)
    {
        if(point_selected_surf_[i])
        {
            laserCloudOri_ -> points[effct_feat_num_] = feats_down_body_ -> points[i];
            corr_normvect_ -> points[effct_feat_num_] = normvec_ -> points[i];
            total_residual_ += res_last_[i];
            effct_feat_num_++;
        }
    }

    laserCloudOri_ -> resize(effct_feat_num_);
    corr_normvect_ -> resize(effct_feat_num_);

    if(effct_feat_num_ < 1)
    {
        ekfom_data.valid = false;
        ROS_WARN("No Effective Points! \n");
        return;
    }

    res_mean_last_ = total_residual_ / effct_feat_num_;
    match_time_ += omp_get_wtime() - match_start;
    double solve_start_ = omp_get_wtime();

    /*** Computation of Measuremnt Jacobian matrix H and measurents vector ***/
    ekfom_data.h_x = MatrixXd::Zero(effct_feat_num_, 12); // 23
    ekfom_data.h.resize(effct_feat_num_);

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
    }
    /****
      [Degeneracy-Aware modification BEGIN: Degeneracy-Aware Subspace
     Projection] Intent: fix the map-bending problem when going through super
     long hallway
  */
    if(effct_feat_num_ > 10 && (degeneracy_params_.diagnostics_en || degeneracy_params_.degeneracy_aware_subspace_projection ||
                              (pgo_config_.enabled && pgo_config_.odom_covariance.enabled)))
    {
        // 原始 6 列：0-2 世界系平移（单位法向量），
        //           3-5 体系旋转（[p]x R^T n，米）
        Eigen::Matrix<double, Eigen::Dynamic, 6> H_pose = ekfom_data.h_x.leftCols<6>();
        const Eigen::Matrix<double, 6, 6>& P_pose = P_pose_honest_;

        // 坐标系统一到body(IMU)系
        Eigen::Matrix3d R_wi = s.rot.toRotationMatrix();

        // calculate Lchar as intented
        double sum_sq_dist = 0.0;
        for(int i = 0; i < effct_feat_num_; ++i)
        {
            const auto& point = laserCloudOri_ -> points[i];
            sum_sq_dist += (point.x * point.x + point.y * point.y + point.z * point.z);
        }
        double L_char = std::sqrt(sum_sq_dist / effct_feat_num_);
        L_char = std::max(L_char, 1.0);

        // T满足 H_u = H_pose * T：
        // 平移列右乘 R_wi 转到体系，旋转列除以 L_char 消掉米的单位。
        // const Eigen::Matrix3d I3          = Eigen::Matrix3d::Identity();

        Eigen::Matrix<double, 6, 6> T = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, 6> T_mat = Eigen::Matrix<double, 6, 6>::Zero();
        T.topLeftCorner<3, 3>() = R_wi;
        T_mat.topLeftCorner<3, 3>() = R_wi;
        T.bottomRightCorner<3, 3>() = degen::I3 / L_char;
        T_mat.bottomRightCorner<3, 3>() = degen::I3;

        Eigen::Matrix<double, Eigen::Dynamic, 6> H_u = H_pose * T;
        Eigen::Matrix<double, Eigen::Dynamic, 6> H_u_meas = H_pose * T_mat;
        Eigen::Matrix<double, 6, 6> A_prior =
            T_mat.transpose() * (P_pose + degen::EPS * degen::I6).inverse() * T_mat;
        A_prior = 0.5 * (A_prior + A_prior.transpose());

        // 每个元属于0～1， 平均每个点在自由度上提供多少信息
        Eigen::Matrix<double, 6, 6> A_meas =
            ((H_u_meas.transpose() * H_u_meas) / LASER_POINT_COV);
        Eigen::Matrix<double, 6, 6> A_geom =
            ((H_u.transpose() * H_u) / effct_feat_num_);
        Eigen::Matrix3d A_tt = A_geom.topLeftCorner<3, 3>();
        Eigen::Matrix3d A_tr = A_geom.topRightCorner<3, 3>();
        Eigen::Matrix3d A_rt = A_geom.bottomLeftCorner<3, 3>();
        Eigen::Matrix3d A_rr = A_geom.bottomRightCorner<3, 3>();

        Eigen::Matrix3d A_tt_damped = A_tt + degen::EPS * degen::I3;
        Eigen::Matrix3d A_rr_damped = A_rr + degen::EPS * degen::I3;
        bool tt_invertible = std::abs(A_tt_damped.determinant()) > 1e-8;
        bool rr_invertible = std::abs(A_rr_damped.determinant()) > 1e-8;

        Eigen::Matrix3d A_tt_red =
            rr_invertible
                ? Eigen::Matrix3d(A_tt - (A_tr * A_rr_damped.inverse() * A_rt))
                : A_tt;
        Eigen::Matrix3d A_rr_red =
            tt_invertible
                ? Eigen::Matrix3d(A_rr - (A_rt * A_tt_damped.inverse() * A_tr))
                : A_rr;

        // do SVD on A
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 3, 3>> saes_trans(
            A_tt_red);
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 3, 3>> saes_rot(
            A_rr_red);
        if(saes_trans.info() == Eigen::Success && saes_rot.info() == Eigen::Success &&
           A_meas.allFinite() && saes_trans.eigenvalues().allFinite() && saes_rot.eigenvalues().allFinite())
        {
            geometry_snapshot_.valid = true;
            geometry_snapshot_.effective_points = effct_feat_num_;
            geometry_snapshot_.L_char = L_char;
            geometry_snapshot_.information_imu = 0.5 * (A_meas + A_meas.transpose());
            geometry_snapshot_.world_T_imu.linear() = R_wi;
            geometry_snapshot_.world_T_imu.translation() = s.pos;
            geometry_snapshot_.imu_T_lidar.linear() = s.offset_R_L_I.toRotationMatrix();
            geometry_snapshot_.imu_T_lidar.translation() = s.offset_T_L_I;
            geometry_snapshot_.lambda_t = saes_trans.eigenvalues();
            geometry_snapshot_.lambda_r = saes_rot.eigenvalues();
            geometry_snapshot_.V_t_imu = saes_trans.eigenvectors();
            geometry_snapshot_.V_r_imu = saes_rot.eigenvectors();
        }
        // 广义特征问题 A_meas·v = mu·A_prior·v。
        // mu_k =「本帧 LiDAR 在第 k 个模态上的信息 / 先验已有的信息」，
        // 无量纲、不依赖场景标定，mu<1 即该方向上 LiDAR 不如先验可信。
        // Eigen 的归一化是 V^T·A_prior·V = I（已实测确认），于是
        //     P_prior(统一基) = A_prior^-1 = V·V^T，
        // 把第 k 个模态的先验方差乘 s_k^2，等价于 P <- (V·S·V^-1)·P·(V·S·V^-1)^T。
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> gsae(
            A_meas, A_prior);
        const Eigen::Matrix<double, 6, 1> mu = gsae.eigenvalues(); // 升序
        const Eigen::Matrix<double, 6, 6> V = gsae.eigenvectors();

        geometry_metrics_.V = V;
        geometry_metrics_.Lambda_body = A_meas;
        Eigen::Map<Eigen::Matrix<double, 6, 1>>(geometry_metrics_.mu) = mu;

        // 收紧先验用的相似变换在这里算好：R_wi 用的是本帧的姿态，
        // main 里只负责套用，不必再重建一次基。
        {
            const double mu_th = std::max(degeneracy_params_.mu_thresh, 1e-12);
            Eigen::Matrix<double, 6, 1> s_diag = Eigen::Matrix<double, 6, 1>::Ones();
            bool need_tighten = false;
            for(int k = 0; k < 6; ++k)
            {
                if(mu(k) < mu_th)
                {
                    // 收紧幅度随 mu 低于门限的程度平滑增大（mu=mu_th 时 s=1，不跳变）。
                    // 注意收紧本身没有不动点：它会进一步压低 mu，所以只能用一次就
                    // 还原（见 main 里的 M^-1 还原），不能让它在 P 上逐帧累积。
                    s_diag(k) = std::sqrt(std::max(mu(k), 0.0) / mu_th);
                    s_diag(k) = std::max(s_diag(k), 1e-2); // 数值下限，保证 M 可逆
                    need_tighten = true;
                }
            }
            if(need_tighten)
            {
                const Eigen::Matrix<double, 6, 6> M_u =
                    V * s_diag.asDiagonal() * V.inverse();
                // 统一基（平移在体系）转回 h_x 的基（平移在世界系）
                Eigen::Matrix<double, 6, 6> T_mat_inv =
                    Eigen::Matrix<double, 6, 6>::Zero();
                T_mat_inv.topLeftCorner<3, 3>() = R_wi.transpose();
                T_mat_inv.bottomRightCorner<3, 3>() = degen::I3;
                geometry_metrics_.M_prior = T_mat * M_u * T_mat_inv;
            }
            else
            {
                geometry_metrics_.M_prior = degen::I6;
            }
        }
        geometry_metrics_.mu_valid = true;

        double lambda_t_min = saes_trans.eigenvalues()(0);
        double lambda_r_min = saes_rot.eigenvalues()(0);
        Eigen::Vector3d v_t_min = saes_trans.eigenvectors().col(0);
        Eigen::Vector3d v_r_min = saes_rot.eigenvectors().col(0);

        // 0～1，实测一般性的走廊特侦值在0.04左右
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> saes(A_geom);
        g_eigenvalues_ = saes.eigenvalues();
        g_eigenvectors_ = saes.eigenvectors();

        // 另外保留一份未归一化的特征值作对照
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> saes_raw(
            H_pose.transpose() * H_pose);

        // 把所有雷霆数据都存到雷霆大结构体里
        geometry_metrics_.L_char = L_char;
        geometry_metrics_.effect_feat_num = effct_feat_num_;
        geometry_metrics_.mean_res = ekfom_data.h.cwiseAbs().mean();
        for(int k = 0; k < 6; ++k)
        {
            geometry_metrics_.lambda_raw[k] = saes_raw.eigenvalues()(k);
            geometry_metrics_.lambda_norm[k] = g_eigenvalues_(k);
            geometry_metrics_.diag_norm[k] = A_geom(k, k);
        }
        geometry_metrics_.cond_norm = g_eigenvalues_(5) / std::max(g_eigenvalues_(0), 1e-12);
        for(int k = 0; k < 3; ++k)
        {
            geometry_metrics_.lambda_t[k] = saes_trans.eigenvalues()(k);
            geometry_metrics_.lambda_r[k] = saes_rot.eigenvalues()(k);
        }

        // 存档
        geometry_metrics_.v_t_min = v_t_min;
        geometry_metrics_.v_r_min = v_r_min;

        const Eigen::Matrix3d R_il = s.offset_R_L_I.toRotationMatrix();
        geometry_metrics_.V_t = R_il.transpose() * saes_trans.eigenvectors();
        geometry_metrics_.V_r = R_il.transpose() * saes_rot.eigenvectors();

        Eigen::Vector3d e_z_world = -gravity_metrics_.grav_w.normalized();
        if(e_z_world.norm() < 0.5)
        {
            e_z_world = Eigen::Vector3d(0.0, 0.0, 1.0);
        }
        geometry_metrics_.e_z_body = R_il.transpose() * R_wi.transpose() * e_z_world;
        geometry_metrics_.valid = geometry_snapshot_.valid;

        // 弱方向沿走廊轴，前进方向 = IMU 体系 x。
        geometry_metrics_.degenrate_trans =
            (lambda_t_min < degeneracy_params_.lambda_thresh_trans) &&
            (std::abs(v_t_min.x()) > 0.85);
        geometry_metrics_.degenrate_rot =
            (lambda_r_min < degeneracy_params_.lambda_thresh_rot) &&
            (std::abs(v_r_min.x()) > 0.85);

        // 旧路线：直接衰减 H 的 pose 列。默认关闭——残差没变而 H 缩了 s 倍时，
        // 修正量 dx ~ s/(s^2*lambda + (P^-1)) ，先验松的方向反而 ∝ 1/s 被放大，
        // 而走廊里退化方向恰恰就是先验最松的方向。保留代码只为可复现对比。
        if(degeneracy_params_.legacy_h_attenuation_en)
        {
            // lamda下限
            const double LAMBDA_SAFE = degeneracy_params_.lambda_safe_norm;
            bool need_regularization = false;

            for(int k = 0; k < 6; ++k)
            {
                if(g_eigenvalues_(k) < LAMBDA_SAFE)
                {
                    need_regularization = true;
                    break;
                }
            }

            // H_new = V * sqrt(Lambda_damped) * V^T
            if(need_regularization)
            {
                Eigen::Matrix<double, 6, 6> S_scale =
                    Eigen::Matrix<double, 6, 6>::Identity();
                for(int k = 0; k < 6; ++k)
                {
                    if(g_eigenvalues_(k) < LAMBDA_SAFE)
                    {
                        double scale =
                            std::sqrt(std::max(g_eigenvalues_(k), 1e-4) / LAMBDA_SAFE);
                        S_scale -= (1.0 - scale) * g_eigenvectors_.col(k) *
                                   g_eigenvectors_.col(k).transpose();
                    }
                }

                // S_scale ，T * S_scale * T^-1
                Eigen::Matrix<double, 6, 6> T_inv = Eigen::Matrix<double, 6, 6>::Zero();
                T_inv.topLeftCorner<3, 3>() = R_wi.transpose();
                T_inv.bottomRightCorner<3, 3>() = degen::I3 * L_char;

                ekfom_data.h_x.leftCols<6>() = H_pose * (T * S_scale * T_inv);
            }
        }
    }
    /****
      [Degeneracy-Aware modification END: Degeneracy-Aware Subspace Projection]
   */
    solve_time_ += omp_get_wtime() - solve_start_;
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
            geometry_metrics_.degenrate_trans || geometry_metrics_.degenrate_rot;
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
        marker_rot.color.r = geometry_metrics_.degenrate_rot ? 1.0f : 0.0f;
        marker_rot.color.g = 0.4f;
        marker_rot.color.b = 1.0f;
        marker_rot.color.a = geometry_metrics_.degenrate_rot ? 0.9f : 0.4f;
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

void LaserMapper::submitKeyframeIfNeeded(double stamp)
{
    if(!pgo_backend_ || !pgo_config_.enabled || feats_undistort_ -> empty())
        return;

    const Eigen::Isometry3d pose = getCurrentOdomLidarPose();
    if(has_last_keyframe_)
    {
        const Eigen::Isometry3d delta = last_keyframe_odom_pose_lidar_.inverse() * pose;
        const double angle_deg = Eigen::AngleAxisd(delta.linear()).angle() * degen::kRad2Deg;

        if(delta.translation().norm() < pgo_config_.keyframe_distance &&
           angle_deg < pgo_config_.keyframe_angle_deg &&
           stamp - last_keyframe_stamp_ < pgo_config_.keyframe_max_interval
          )
            return;
    }

    tmp_keyframe_.reset();
    tmp_keyframe_.stamp = stamp;
    tmp_keyframe_.odom_pose_lidar = pose;
    tmp_keyframe_.frontend_frame_id = frontend_frame_id_;
    tmp_keyframe_.geometry = geometry_snapshot_;
    tmp_keyframe_.interval = interval_covariance_;
    tmp_keyframe_.imu_T_lidar.linear() = state_point_.offset_R_L_I.toRotationMatrix();
    tmp_keyframe_.imu_T_lidar.translation() = state_point_.offset_T_L_I;
    tmp_keyframe_.degen_valid = geometry_snapshot_.valid;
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
        gravity.gyr_norm_max = max_corrected_gyr;
        gravity.valid = finite_imu && std::isfinite(mean_acc_norm) && mean_acc_norm > 1e-6 &&
                        std::abs(gravity_metrics_.timestamp - stamp) < 1e-6 &&
                        gravity.acceleration_lidar.allFinite() && gravity.acceleration_lidar.norm() > 1e-6;
    }
    tmp_keyframe_.acc_steady = gravity.valid && gravity_metrics_.quiet;
    tmp_keyframe_.acc_filtered_lidar = gravity.acceleration_lidar;
    tmp_keyframe_.cloud_lidar.reset(new PointCloudXYZI());
    if(pgo_config_.keyframe_voxel_leaf > 0.0)
    {
        pcl::VoxelGrid<PointType> filter;
        const float leaf = pgo_config_.keyframe_voxel_leaf;
        filter.setLeafSize(leaf, leaf, leaf);
        filter.setInputCloud(feats_undistort_);
        filter.filter(*tmp_keyframe_.cloud_lidar);
    }
    else
    {
        *tmp_keyframe_.cloud_lidar = *feats_undistort_;
    }
    if(tmp_keyframe_.cloud_lidar -> empty())
        return;

    // The queue owns this cloud; no later scan may overwrite its storage.
    if(!pgo_backend_ -> enqueueKeyframe(std::move(tmp_keyframe_)))
    {
        return;
    }
    interval_covariance_ = pgo::IntervalCovariance();
    has_last_keyframe_ = true;
    last_keyframe_stamp_ = stamp;
    last_keyframe_odom_pose_lidar_ = pose;
}

void LaserMapper::publishPgoResults(const ros::Time& stamp)
{
    if(!pgo_backend_ || !pgo_config_.enabled)
        return;

    Eigen::Isometry3d map_to_odom;
    if(!pgo_backend_ -> getMapToOdom(map_to_odom))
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

    const Eigen::Isometry3d pose = map_to_odom * getCurrentOdomLidarPose();
    const Eigen::Quaterniond orientation(pose.linear());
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

    if(pgo_backend_ -> getGraphVersion() == last_pgo_published_version_)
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
        if(build_map && snapshot.keyframes[i].cloud_lidar)
        {
            for(const auto& point : snapshot.keyframes[i].cloud_lidar -> points)
            {
                PointType world = point;
                const Eigen::Vector3d xyz =
                    optimized_pose * Eigen::Vector3d(point.x, point.y, point.z);
                world.x = xyz.x();
                world.y = xyz.y();
                world.z = xyz.z();
                global_map -> push_back(world);
            }
        }
    }
    pubPgoPath_.publish(pgo_path_);
    if(build_map)
    {
        if(pgo_config_.global_map_voxel_lear > 0.0 && !global_map -> empty())
        {
            pcl::VoxelGrid<PointType> filter;
            const float leaf = pgo_config_.global_map_voxel_lear;
            filter.setLeafSize(leaf, leaf, leaf);
            filter.setInputCloud(global_map);
            PointCloudXYZI filtered;
            filter.filter(filtered);
            global_map -> swap(filtered);
        }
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
}

void LaserMapper::run()
{
    /*** variables definition ***/
    int effect_feat_num = 0, frame_num = 0;
    double deltaT, deltaR, aver_time_consu = 0, aver_time_icp = 0,
                           aver_time_match = 0, aver_time_incre = 0,
                           aver_time_solve = 0, aver_time_const_H_time = 0;
    bool flg_EKF_converged, EKF_stop_flg = 0;

    ros::Rate rate(5000);

    if(pgo_config_.enabled)
    {
        pgo_backend_ -> start();
    }
    while(ros::ok())
    {
        if(pending_signal_)
        {
            ROS_WARN("catch sig %d", static_cast<int>(pending_signal_));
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
                continue;
            }

            double t0, t1, t2, t3, t4, t5, match_start, solve_start, svd_time;

            match_time_ = 0;
            kdtree_search_time_ = 0.0;
            solve_time_ = 0;
            solve_const_H_time_ = 0;
            svd_time = 0;
            t0 = omp_get_wtime();

            p_imu_ -> Process(Measures_, kf_, feats_undistort_);
            state_point_ = kf_.get_x();
            pos_lid_ =
                state_point_.pos + state_point_.rot * state_point_.offset_T_L_I;

            if(feats_undistort_ -> empty() || (feats_undistort_ == NULL))
            {
                ROS_WARN("No point, skip this scan!\n");
                continue;
            }

            flg_EKF_inited_ =
                (Measures_.lidar_beg_time - first_lidar_time_) < INIT_TIME ? false
                                                                           : true;
            /*** Segment the map in lidar FOV ***/
            laserMapFovSegment();

            /*** downsample the feature points in a scan ***/
            downSizeFilterSurf_.setInputCloud(feats_undistort_);
            downSizeFilterSurf_.filter(*feats_down_body_);
            t1 = omp_get_wtime();
            feats_down_size_ = feats_down_body_ -> points.size();
            /*** initialize the map kdtree ***/
            if(ikdtree_.Root_Node == nullptr)
            {
                if(feats_down_size_ > 5)
                {
                    ikdtree_.set_downsample_param(filter_size_map_min_);
                    feats_down_world_ -> resize(feats_down_size_);
                    for(int i = 0; i < feats_down_size_; i++)
                    {
                        pointBodyToWorld(&(feats_down_body_ -> points[i]),
                                         &(feats_down_world_ -> points[i]));
                    }
                    ikdtree_.Build(feats_down_world_ -> points);
                }
                continue;
            }
            int featsFromMapNum = ikdtree_.validnum();
            kdtree_size_st_ = ikdtree_.size();

            // cout<<"[ mapping ]: In num: "<<feats_undistort->points.size()<<"
            // downsamp "<<feats_down_size<<" Map num: "<<featsFromMapNum<<"effect
            // num:"<<effct_feat_num<<endl;

            /*** ICP and iterated Kalman filter update ***/
            if(feats_down_size_ < 5)
            {
                ROS_WARN("No point, skip this scan!\n");
                continue;
            }

            res_last_.resize(feats_down_size_, 0.0f);
            point_selected_surf_.resize(feats_down_size_, true);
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
                PointVector().swap(ikdtree_.PCL_Storage);
                ikdtree_.flatten(ikdtree_.Root_Node, ikdtree_.PCL_Storage, NOT_RECORD);
                featsFromMap_ -> clear();
                featsFromMap_ -> points = ikdtree_.PCL_Storage;
            }

            pointSearchInd_surf_.resize(feats_down_size_);
            Nearest_Points_.resize(feats_down_size_);
            int rematch_num = 0;
            bool nearest_search_en = true; //

            t2 = omp_get_wtime();

            /****
          [Degeneracy-Aware modification BEGIN: Degeneracy-Aware project]
          退化方向收紧先验，等价于给这些方向加一条「别动」的伪量测。
          必须在 update 之前做，所以 M_prior 用的是上一帧算出来的——几何的变化
          远慢于帧率，一帧的滞后可以接受。
       */
            typedef esekfom::esekf<state_ikfom, 12, input_ikfom>::cov cov23;
            // 诚实先验先存一份，h_share_model 里算 mu 用它，不用被收紧过的 P
            P_pose_honest_ = kf_.get_P().block<6, 6>(0, 0);

            // 合同变换 diag(M, I17)：左上块、互协方差一起变。
            // 互协方差必须跟着变，否则 P 失去一致性，下一次传播就开始乱。
            auto congruence6 = [](cov23& P, const Eigen::Matrix<double, 6, 6>& M) {
                P.block<6, 6>(0, 0) = M * P.block<6, 6>(0, 0) * M.transpose();
                P.block<6, 17>(0, 6) = M * P.block<6, 17>(0, 6);
                P.block<17, 6>(6, 0) = P.block<6, 17>(0, 6).transpose();
            };

            // M_prior 是上一帧算出来的（必须在 update 之前用，而 mu 是 update
            // 过程中才算出来的）。几何的变化远慢于帧率，一帧的滞后可以接受。
            Eigen::Matrix<double, 6, 6> M_applied = degen::I6;
            bool prior_tightened = false;
            if(degeneracy_params_.degeneracy_aware_subspace_projection &&
               geometry_metrics_.mu_valid &&
               !geometry_metrics_.M_prior.isIdentity(1e-9))
            {
                M_applied = geometry_metrics_.M_prior;
                prior_tightened = true;
                cov23 P = kf_.get_P();
                congruence6(P, M_applied);
                kf_.change_P(P);
            }
            /****
         [Degeneracy-Aware modification END: Degeneracy-Aware project]
      */
            /*** iterated state estimation ***/
            double t_update_start = omp_get_wtime();
            double solve_H_time = 0;
            ++frontend_frame_id_;
            // The previous-frame M_prior has already been applied above.
            geometry_metrics_.valid = false;
            geometry_metrics_.mu_valid = false;
            geometry_snapshot_ = pgo::GeometrySnapshot();
            geometry_snapshot_.stamp = lidar_end_time_;
            geometry_snapshot_.frame_id = frontend_frame_id_;
            kf_.update_iterated_dyn_share_modified(LASER_POINT_COV, solve_H_time);

            // 收紧只为了这一次 update 压低退化方向上的增益，用完立刻按 M^-1 撑回去。
            // 不还原的话 P 会逐帧越缩越小（收紧压低 mu -> 下一帧收得更狠）。
            // 还原后的后验与不收紧时几乎完全一致（退化方向上量测本来就没贡献信息），
            // 唯一留下的差别正是我们想要的：状态在退化方向上没被推动。
            if(prior_tightened)
            {
                cov23 P = kf_.get_P();
                congruence6(P, M_applied.inverse());
                kf_.change_P(P);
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

            /******* Publish odometry *******/
            publishOdometry(pubOdomAftMapped_);

            /****
          [Degeneracy-Aware modification BEGIN: Degeneracy-Aware project]
       */
            if(geometry_metrics_.valid && geometry_metrics_.degenrate_trans)
            {
                ROS_WARN_THROTTLE(1.0, "X Direction(march direction) may have been degenerated: lambda_t_min=%.4f",
                                  geometry_metrics_.lambda_t[0]);
            }
            if(geometry_metrics_.valid && geometry_metrics_.degenrate_rot)
            {
                ROS_WARN_THROTTLE(1.0, "Y pitch may have been degenerated: lambda_r_min=%.4f",
                                  geometry_metrics_.lambda_r[0]);
            }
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
            submitKeyframeIfNeeded(lidar_end_time_);
            publishPgoResults(ros::Time().fromSec(lidar_end_time_));
            publishDegeneracyInfo(ros::Time().fromSec(lidar_end_time_), state_point_);
            /****
          [Degeneracy-Aware modification END: Degeneracy-Aware project
         publisher]
       */

            /*** add the feature points to map kdtree ***/
            t3 = omp_get_wtime();
            mapIncremental();
            t5 = omp_get_wtime();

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
                kdtree_size_end_ = ikdtree_.size();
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
                printf("[ mapping ]: time: IMU + Map + Input Downsample: %0.6f ave "
                       "match: %0.6f ave solve: %0.6f  ave ICP: %0.6f  map incre: "
                       "%0.6f ave total: %0.6f icp: %0.6f construct H: %0.6f \n",
                       t1 - t0, aver_time_match, aver_time_solve, t3 - t1, t5 - t3,
                       aver_time_consu, aver_time_icp, aver_time_const_H_time);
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
}

void LaserMapper::saveOutputs()
{
    if(outputs_saved_)
        return;
    outputs_saved_ = true;
    /**************** save map ****************/
    /* 1. make sure you have enough memories
  /* 2. pcd save will largely influence the real-time performences **/
    if(pcl_wait_save_ -> size() > 0 && pcd_save_en_)
    {
        string file_name = string("scans.pcd");
        string all_points_dir(root_dir_ + "PCD/" + file_name);
        pcl::PCDWriter pcd_writer;
        cout << "current scan saved to /PCD/" << file_name << endl;
        pcd_writer.writeBinary(all_points_dir, *pcl_wait_save_);
    }

    fout_out_.close();
    fout_pre_.close();
    degeneracy_logger_.close();
    pgo_publication_log_.close();

    if(runtime_pos_log_)
    {
        vector<double> t, s_vec, s_vec2, s_vec3, s_vec4, s_vec5, s_vec6, s_vec7;
        FILE* fp2;
        string log_dir = root_dir_ + "/Log/fast_lio_time_log.csv";
        fp2 = fopen(log_dir.c_str(), "w");
        if(!fp2)
        {
            ROS_ERROR_STREAM("Cannot open timing log: " << log_dir);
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
