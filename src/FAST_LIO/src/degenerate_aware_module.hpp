#ifndef DEGENERATE_AWARE_MODULE_HPP_
#define DEGENERATE_AWARE_MODULE_HPP_

#include <Eigen/Dense>
#include <algorithm>
#include <string>
#include <fstream>
#include <cstdint>
#include <sensor_msgs/Imu.h>
#include <use-ikfom.hpp>
#include <deque>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>


#define ANSI_COLOR_RESET   "\033[0m"
#define ANSI_COLOR_RED     "\033[31m"
#define ANSI_COLOR_GREEN   "\033[32m"
#define ANSI_COLOR_YELLOW  "\033[33m"
#define ANSI_COLOR_BLUE    "\033[34m"
#define ANSI_COLOR_MAGENTA "\033[35m"
#define ANSI_COLOR_CYAN    "\033[36m"
#define ANSI_COLOR_BOLD    "\033[1m"

namespace degen {
    constexpr double kRad2Deg = 180.0 / 3.14159265358979323846; // 57.29577951308232
    constexpr double EPS = 1e-9;
    const Eigen::Matrix3d I3 = Eigen::Matrix3d::Identity();
    const Eigen::Matrix<double, 6, 6> I6 = Eigen::Matrix<double, 6, 6>::Identity();

    // Spectral Moore-Penrose Schur complement S = A - B C^+ B^T projected onto PSD cone.
    // Avoids discontinuous jumps when C is rank-deficient or near-singular.
    inline Eigen::Matrix3d schurComplementPSD(const Eigen::Matrix3d& A,
                                              const Eigen::Matrix3d& B,
                                              const Eigen::Matrix3d& C)
    {
        const Eigen::Matrix3d A_sym = 0.5 * (A + A.transpose());
        const Eigen::Matrix3d C_sym = 0.5 * (C + C.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es_c(C_sym);
        Eigen::Matrix3d C_pinv = Eigen::Matrix3d::Zero();
        if(es_c.info() == Eigen::Success && es_c.eigenvalues().allFinite() &&
           es_c.eigenvectors().allFinite())
        {
            const double lam_max = std::max(0.0, es_c.eigenvalues().maxCoeff());
            const double tol = std::max(1e-8, 1e-6 * lam_max);
            Eigen::Vector3d inv_vals = Eigen::Vector3d::Zero();
            for(int k = 0; k < 3; ++k)
            {
                const double lam = es_c.eigenvalues()(k);
                if(lam > tol)
                    inv_vals(k) = 1.0 / lam;
            }
            C_pinv = es_c.eigenvectors() * inv_vals.asDiagonal() * es_c.eigenvectors().transpose();
        }
        Eigen::Matrix3d S = A_sym - B * C_pinv * B.transpose();
        S = 0.5 * (S + S.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es_s(S);
        if(es_s.info() != Eigen::Success || !es_s.eigenvalues().allFinite() ||
           !es_s.eigenvectors().allFinite())
        {
            return Eigen::Matrix3d::Zero();
        }
        const Eigen::Vector3d clamped = es_s.eigenvalues().cwiseMax(0.0);
        return es_s.eigenvectors() * clamped.asDiagonal() * es_s.eigenvectors().transpose();
    }

    struct Params {
        bool degeneracy_aware_subspace_projection;
        bool diagnostics_en;
        bool debug_en;            // 终端彩色打印开关，只影响终端，不影响 CSV
        std::string path_to_logs; // 显式 CSV 路径；空则由 mapper 分配运行目录

        // 平移与旋转的最小特征值量纲不可比，必须分开标定。
        // 走廊实测：lam_t 两总体只差 1.8x（没真退化），lam_r 差 6.2x。
        double lambda_thresh;       // 二者未配置时的回退值
        double lambda_thresh_trans;
        double lambda_thresh_rot;
        double lambda_safe_norm;  // 该值必须用诊断数据标定后再启用投影。

        double acc_quiet_thresh;
        double acc_std_thresh;
        double gyr_quiet_thresh;

        double mu_thresh;          // 退化判据：mu < mu_thresh 视为该方向退化
        bool   legacy_h_attenuation_en; // 旧的 H 列衰减路线，默认关（见方案 2.1）
        bool   mu_ieskf_decouple_en; // Phase 3: mu-门控零空间状态与偏置解耦闭环
        double mu_pose_thresh;       // 零空间保护 pos/rot 的 mu 门限 (0=关闭)
        double mu_min_weight;        // 退化轴残余权重下限 [0, 1] (in-loop projector)
        double mu_bias_thresh;       // 零空间保护 bias/gravity 的 mu 门限
        double mu_vel_thresh;        // 零空间保护 vel 的 mu 门限 (0=关闭)

        Params(){
            degeneracy_aware_subspace_projection = false;
            diagnostics_en                       = false;
            debug_en                             = false;
            path_to_logs                         = "";
            lambda_thresh                        = 0.02;
            lambda_thresh_trans                  = 0.075;
            lambda_thresh_rot                    = 0.046;
            lambda_safe_norm                     = 0.05;
            acc_quiet_thresh                     = 0.35;
            acc_std_thresh                       = 0.25;
            gyr_quiet_thresh                     = 0.15;
            mu_thresh                            = 0.3;
            legacy_h_attenuation_en              = false;
            mu_ieskf_decouple_en                 = false;
            mu_pose_thresh                       = 0.0;
            mu_min_weight                        = 0.02;
            mu_bias_thresh                       = 0.0;
            mu_vel_thresh                        = 0.0;
        };
    };

    struct TrajMetrics
    {
        double arc_len          = 0.0; // 累积弧长
        double z                = 0.0; // 当前高度
        double dz_darc          = 0.0; // 滑窗最小斜率
        double z_pred           = 0.0; // 预测高度（pitch 残差积分，依赖低动态窗口）
        double z_grav           = 0.0; // 重力倾角在航向上的投影积分，每帧都有效
    };

    struct GeometryMetrics {
        double timestamp        = 0.0;
        double L_char           = 0.0;
        double mean_res         = 0.0;    // 平均|pd2|残差

        double lambda_raw[6]    = {0.0};
        double lambda_norm[6]   = {0.0};
        double cond_norm        = 1.0;

        double diag_norm[6]     = {0.0};

        double lambda_t[3]      = {0.0};
        double lambda_r[3]      = {0.0};

        // 信息增益比 mu_k = 本帧 LiDAR 在第 k 个模态上的信息 / 先验已有的信息。
        // 无量纲、不随场景标定；mu < 1 表示这个方向上 LiDAR 还不如先验知道得多。
        bool   mu_valid         = false;
        double mu[6]            = {0.0};   // 升序
        Eigen::Matrix<double, 6, 6> V           = Eigen::Matrix<double, 6, 6>::Identity();  // 广义特征向量（统一基，V^T A_prior V = I）
        Eigen::Matrix<double, 6, 6> Lambda_body = Eigen::Matrix<double, 6, 6>::Identity();  // 未归一化的量测信息矩阵，给 GTSAM 后端用

        // IMU 体系下的方向（x 前进 / y 俯仰），
        // 用 state_point.rot 转回世界系。
        Eigen::Vector3d v_t_min = Eigen::Vector3d::Zero();
        Eigen::Vector3d v_r_min = Eigen::Vector3d::Zero();
        Eigen::Vector3d e_z_body = Eigen::Vector3d::Zero();

        Eigen::Matrix<double, 3, 3> V_t = Eigen::Matrix<double, 3, 3>::Identity();
        Eigen::Matrix<double, 3, 3> V_r = Eigen::Matrix<double, 3, 3>::Identity();

        int effect_feat_num     = 0;
        bool valid              = false;  // 本帧诊断量是否有效（点数不足时为 false）

        bool degenerate_trans   = false;
        bool degenerate_rot     = false;
    };

    struct GravityMetrics {
        double timestamp        = 0.0;

        double acc_norm_mean    = 0.0;
        double acc_norm_std     = 0.0;
        double gyr_norm_max     = 0.0;

        // only avalible when quiet is TRUE
        double att_res_deg      = 0.0;  // define as the angle between actual gravity vector and predicted vector 
        double att_res_roll     = 0.0;  // x direction
        double att_res_pitch    = 0.0;  // y direction //

        double grav_tilt_deg    = 0.0;
        double grav_tilt_dir    = 0.0;

        Eigen::Vector3d grav_w  = Eigen::Vector3d::Zero();
        Eigen::Vector3d g_ref   = Eigen::Vector3d::Zero();
        bool g_ref_init         = false;
        Eigen::Vector3d ba      = Eigen::Vector3d::Zero();
        Eigen::Vector3d bg      = Eigen::Vector3d::Zero();

        bool quiet              = false;
    };

    void analyzeGravity(const std::deque<sensor_msgs::Imu::ConstPtr>& imu,
                                    const state_ikfom& s,
                                    double acc_scale,
                                    const Params& param,
                                    GravityMetrics& out);


    // 一帧诊断量落盘成一行 CSV。字段顺序见 writeHeader()。
    class Logger {
    public:
        ~Logger();
        // mapper 默认传入单次运行目录；直接调用且 path 为空时保留旧回退路径。
        bool open(const std::string& path);
        bool isOpen() const { return fout_.is_open(); }
        void write(const GeometryMetrics& geo,
                   const GravityMetrics& grav,
                   const TrajMetrics& traj, std::uint64_t frame_id,
                   const state_ikfom& state);
        void close();

    private:
        void writeHeader();
        std::ofstream fout_;
        std::size_t rows_ = 0;
    };

    // 终端彩色打印，1 Hz 限流。由 Params::debug_en 控制是否调用。
    void printConsole(const GeometryMetrics& geo,
                      const GravityMetrics& grav,
                      const TrajMetrics&    traj,
                      const Params&         param);
}

#endif //DEGENERATE_AWARE_MODULE_HPP_