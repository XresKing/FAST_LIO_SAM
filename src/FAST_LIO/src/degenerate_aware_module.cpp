#include "degenerate_aware_module.hpp"
#include "console_log.hpp"
#include "diagnostic_io.hpp"
#include "common_lib.h"
#include <ros/ros.h>
#include <cmath>
#include <cstdio>
#include <iomanip>

void degen::analyzeGravity(const std::deque<sensor_msgs::Imu::ConstPtr> &imu, 
                           const state_ikfom &s, 
                           double acc_scale, 
                           const Params &param, 
                           GravityMetrics &out)
{
    out.ba     = Eigen::Vector3d(s.ba[0], s.ba[1], s.ba[2]);
    out.bg     = Eigen::Vector3d(s.bg[0], s.bg[1], s.bg[2]);
    out.grav_w = Eigen::Vector3d(s.grav[0], s.grav[1], s.grav[2]);

    // World系的倾角，每一帧计算
    if(!out.g_ref_init && out.grav_w.norm() > 1e-6)
    {
        out.g_ref = out.grav_w.normalized();
        out.g_ref_init = true;
    }

    if(out.g_ref_init)
    {
        Eigen::Vector3d gn = out.grav_w.normalized();
        // 超绝防止NaN错误
        double c = std::max(-1.0, std::min(1.0, gn.dot(out.g_ref)));
        out.grav_tilt_deg = std::acos(c) * degen::kRad2Deg;
        Eigen::Vector3d axis = out.g_ref.cross(gn);
        out.grav_tilt_dir = std::atan2(axis.y(), axis.x()) * degen::kRad2Deg;
    }

    if(imu.empty())
    {
        out.quiet = false;
        return;
    }
    const int N = imu.size();
    Eigen::Vector3d a_sum = Eigen::Vector3d::Zero();
    double n_sum = 0.0, n2_sum = 0.0, gyr_max = 0.0;
    for(const auto& m : imu)
    {
        Eigen::Vector3d a(m -> linear_acceleration.x,
                          m -> linear_acceleration.y,
                          m -> linear_acceleration.z);
        // 必须扣掉 ba 再判静止：走廊数据 |ba| 峰值 0.465 m/s^2，已超过
        // acc_quiet_thresh 本身，不扣的话最需要静止窗口时它恰好失效。
        a = a * acc_scale - out.ba;
        a_sum += a;
        double an = a.norm();
        n_sum += an;
        n2_sum += an * an;

        Eigen::Vector3d w(m -> angular_velocity.x,
                          m -> angular_velocity.y,
                          m -> angular_velocity.z);
        gyr_max = std::max(gyr_max, (w - out.bg).norm());
    }

    out.acc_norm_mean = n_sum / N;
    out.acc_norm_std  = std::sqrt(std::max(0.0,
                                    n2_sum / N - out.acc_norm_mean * out.acc_norm_mean));
    out.gyr_norm_max  = gyr_max;

    out.quiet         = std::fabs(out.acc_norm_mean - G_m_s2) < param.acc_quiet_thresh
                     && out.acc_norm_std < param.acc_std_thresh
                     && out.gyr_norm_max < param.gyr_quiet_thresh;
    if(!out.quiet)
        return;

    // 姿态残差
    Eigen::Vector3d g_meas_b = -(a_sum / N).normalized();
    Eigen::Vector3d g_pred_b = (s.rot.conjugate() * out.grav_w).normalized();

    double c = std::max(-1.0, std::min(1.0, g_meas_b.dot(g_pred_b)));
    out.att_res_deg = std::acos(c) * degen::kRad2Deg;
    
    Eigen::Vector3d e = g_pred_b.cross(g_meas_b);
    out.att_res_roll  = std::asin(std::max(-1.0, std::min(1.0, e.x()))) * degen::kRad2Deg;
    out.att_res_pitch = std::asin(std::max(-1.0, std::min(1.0, e.y()))) * degen::kRad2Deg; 
}
/****
    [Degeneracy-Aware modification BEGIN: CSV logger & console print]
 */

degen::Logger::~Logger()
{
    close();
}

bool degen::Logger::open(const std::string &path)
{
    if (fout_.is_open()) return true;

    const std::string file = path.empty()
                           ? (std::string(ROOT_DIR) + "Log/degeneracy_log.csv")
                           : path;
    fout_.open(file.c_str(), std::ios::out | std::ios::trunc);
    if (!fout_.is_open())
    {
        FL_ERROR("DIAGNOSTICS", "open_failed", "file=" << file);
        return false;
    }
    rows_ = 0;
    fout_ << std::fixed;
    writeHeader();
    FL_INFO("DIAGNOSTICS", "csv_opened", "file=" << file);
    return true;
}

void degen::Logger::close()
{
    if (fout_.is_open())
    {
        fout_.flush();
        fout_.close();
    }
}

// 表头与 write() 必须逐列对应，改一处就要改另一处
void degen::Logger::writeHeader()
{
    fout_ << "t,n_feat,L_char,mean_res,"
          << "lam_n0,lam_n1,lam_n2,lam_n3,lam_n4,lam_n5,"
          << "diag_x,diag_y,diag_z,diag_roll,diag_pitch,diag_yaw,"
          << "cond_norm,"
          << "lam_t0,lam_t1,lam_t2,lam_r0,lam_r1,lam_r2,"
          << "vt_x,vt_y,vt_z,vr_x,vr_y,vr_z,"
          << "degen_trans,degen_rot,"
          << "quiet,acc_mean,acc_std,gyr_max,"
          << "att_res_deg,att_res_roll,att_res_pitch,"
          << "grav_tilt_deg,grav_tilt_dir,grav_x,grav_y,grav_z,"
          << "ba_x,ba_y,ba_z,bg_x,bg_y,bg_z,"
          << "arc_len,z,dz_darc,z_pred,z_grav,"
          << "mu0,mu1,mu2,mu3,mu4,mu5,frame_id,geometry_valid,mu_valid,att_res_valid";
    diagnostic::poseHeader(fout_, "odom_imu_");
    diagnostic::poseHeader(fout_, "odom_lidar_");
    diagnostic::poseHeader(fout_, "imu_T_lidar_");
    fout_ << '\n';
    fout_.flush();
}

void degen::Logger::write(const GeometryMetrics &geo,
                          const GravityMetrics &grav,
                          const TrajMetrics &traj, std::uint64_t frame_id,
                          const state_ikfom& state)
{
    if (!fout_.is_open()) return;

    // 几何块无效时（点数不足）几何列一律写 0，不能沿用上一帧的残值：
    // 那样离线画图会看到一条假的平线。重力/轨迹列照常记录。
    // n_feat=0 即是该帧几何无效的标志。
    const bool gv = geo.valid;
    fout_ << std::setprecision(6) << geo.timestamp << ','
          << (gv ? geo.effect_feat_num : 0) << ','
          << (gv ? geo.L_char : 0.0) << ',' << (gv ? geo.mean_res : 0.0);

    for (int i = 0; i < 6; ++i) fout_ << ',' << (gv ? geo.lambda_norm[i] : 0.0);
    for (int i = 0; i < 6; ++i) fout_ << ',' << (gv ? geo.diag_norm[i] : 0.0);
    fout_ << ',' << (gv ? geo.cond_norm : 0.0);
    for (int i = 0; i < 3; ++i) fout_ << ',' << (gv ? geo.lambda_t[i] : 0.0);
    for (int i = 0; i < 3; ++i) fout_ << ',' << (gv ? geo.lambda_r[i] : 0.0);
    for (int i = 0; i < 3; ++i) fout_ << ',' << (gv ? geo.v_t_min(i) : 0.0);
    for (int i = 0; i < 3; ++i) fout_ << ',' << (gv ? geo.v_r_min(i) : 0.0);
    fout_ << ',' << (gv && geo.degenerate_trans ? 1 : 0)
          << ',' << (gv && geo.degenerate_rot   ? 1 : 0);

    fout_ << ',' << (grav.quiet ? 1 : 0)
          << ',' << grav.acc_norm_mean
          << ',' << grav.acc_norm_std
          << ',' << grav.gyr_norm_max
          << ',' << grav.att_res_deg
          << ',' << grav.att_res_roll
          << ',' << grav.att_res_pitch
          << ',' << grav.grav_tilt_deg
          << ',' << grav.grav_tilt_dir;
    for (int i = 0; i < 3; ++i) fout_ << ',' << grav.grav_w(i);
    for (int i = 0; i < 3; ++i) fout_ << ',' << grav.ba(i);
    for (int i = 0; i < 3; ++i) fout_ << ',' << grav.bg(i);

    fout_ << ',' << traj.arc_len
          << ',' << traj.z
          << ',' << traj.dz_darc
          << ',' << traj.z_pred
          << ',' << traj.z_grav;
    
    for (int i = 0; i < 6; ++i) fout_ << ',' << geo.mu[i];

    Eigen::Isometry3d odom_imu = Eigen::Isometry3d::Identity();
    odom_imu.linear() = state.rot.toRotationMatrix();
    odom_imu.translation() = state.pos;
    Eigen::Isometry3d imu_lidar = Eigen::Isometry3d::Identity();
    imu_lidar.linear() = state.offset_R_L_I.toRotationMatrix();
    imu_lidar.translation() = state.offset_T_L_I;
    fout_ << ',' << frame_id << ',' << gv << ',' << geo.mu_valid << ',' << grav.quiet
          << std::setprecision(9);
    diagnostic::pose(fout_, odom_imu);
    diagnostic::pose(fout_, odom_imu * imu_lidar);
    diagnostic::pose(fout_, imu_lidar);

    fout_ << '\n';

    // 不每帧 flush，攒够一批再落盘；析构和 close() 会补最后一次
    diagnostic::check(fout_, "degeneracy_log.csv", ++rows_ % 20 == 0);
}

void degen::printConsole(const GeometryMetrics &geo,
                         const GravityMetrics &grav,
                         const TrajMetrics &traj,
                         const Params &param)
{
    if(!param.debug_en) return;
    static fastlio_log::RateGate summary_gate;
    static fastlio_log::RateGate warning_gate;
    static int previous_state = -1;
    const int state = geo.valid ? (geo.degenerate_trans ? 1 : 0) + (geo.degenerate_rot ? 2 : 0) : 4;
    const double now = ros::WallTime::now().toSec();
    // Transitions are emitted once; repeated degradation is reminded at low rate.
    if(warning_gate.ready(now, 5.0, state != previous_state))
    {
        if(state != 0)
        {
            FL_WARN("STATUS", "geometry_degraded", "valid=" << geo.valid << " translation=" << geo.degenerate_trans << " rotation=" << geo.degenerate_rot);
        }
        else if(previous_state > 0)
        {
            FL_INFO("STATUS", "geometry_recovered", "valid=1");
        }
    }
    previous_state = state;
    if(!summary_gate.ready(now, fastlio_log::status_interval.load())) return;
    FL_INFO("STATUS", "summary", "stamp=" << geo.timestamp << " matches=" << geo.effect_feat_num << " geometry_valid=" << geo.valid << " lambda_t=" << geo.lambda_t[0] << " lambda_r=" << geo.lambda_r[0] << " residual_m=" << geo.mean_res << " gravity_quiet=" << grav.quiet << " tilt_deg=" << grav.grav_tilt_deg << " arc_m=" << traj.arc_len << " z_m=" << traj.z);
    FL_DETAIL("STATUS", "geometry_detail", "length_m=" << geo.L_char << " condition=" << geo.cond_norm << " weak_translation_x=" << geo.v_t_min.x() << " weak_translation_y=" << geo.v_t_min.y() << " weak_translation_z=" << geo.v_t_min.z() << " acceleration=" << grav.acc_norm_mean << " gyro_norm=" << grav.gyr_norm_max);
}

/****
    [Degeneracy-Aware modification END: CSV logger & console print]
 */
