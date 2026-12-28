# FAST_LIO_SAM (v0.6.18)

> **IEEE TIM 终局冻结版本（`v0.6.18`）**：在 `v0.5.8` 基础上完成 **`v0.6.0–v0.6.18`** 全链路重构与方法论跃升——前端原生保真止血、定向可观测谱平面门控与 4× 共标定、`M1` 首原理 15 维 `RelativeOdomPropagator` + $\mathbb{S}^2$ `10×6` 立体角宏面片随机积分、`M2` 耦合 2-DoF `BiasDecoupledGravityFactor`（默认关闭，归档 `ba` 同源污染与稀疏静止边界负消融）、`M3` `0.5 s` 纯 IMU 饥饿兜底与 `50 m` 锚点抽稀无规范 `SmartPlaneTrackFactor`、`v0.6.17` 零精度损失回环有界性能优化（弧长/绕行比门控、零拷贝候选筛选、稀疏窗口打包、`128 MiB / 32` 条目 LRU 目标子图缓存与统一 $\mathbb{S}^2$ 宏面片回环协方差）。
>
> **冻结基准成绩（`1.0×` 串行、F24 共同时间戳、43/43 `MANIFEST VERIFIED`）**：16 序列全通过率 **`11/16`**（全场第一），**`program_failed = 0/16`**，**`integrity_failed = 0/16`**，中位 CPU **`225.7 s`**（较 `v0.6.11` 降 **`-17.3%`**，回环 `lp50` 提速 **`1.5×–5.1×`**），中位 RSS **`560.7 MB`**，核心 8 序列 × 3 遍确定性 **`σ = 0.0000 m`**。完整报告见 [docs/v0618_tim_final_benchmark_report.md](docs/v0618_tim_final_benchmark_report.md)（及 [v0.6.14 M1](docs/v0614_m1_stochastic_odom_report.md) / [v0.6.15 M2](docs/v0615_m2_bias_decoupled_gravity_report.md) / [v0.6.16 M3](docs/v0616_m3_unified_observability_report.md) / [v0.6.17](docs/v0617_loop_perf_and_cov_report.md)）。

基于 **FAST-LIO2** 与 **GTSAM iSAM2** 构建的退化感知激光惯性 SLAM 系统。在保持高实时性前端 IESKF 紧耦合里程计的基础上，引入**全局信息增益比 $\mu$ 统一可观性监督**、**`ikd-Tree` 主用后端（及可选 `VoxelMap++` 工程前端选项）**、**异步 `small_gicp` 分块协方差回环检测**、**无规范（gauge-free）Schur 消元平面轨因子（`SmartPlaneTrackFactor` / `RelativePlaneFactor`）**、**质心枢轴 $3\times 3$ 平面切空间全协方差**、**命题 1 完整 $SO(3)$ 旋转可观测性门控（`reg_min_rank = 5`）部分秩星座配准桥因子（`PlaneRegistrationFactor`）**，并在 **`v0.5.8`（IEEE TIM Phase 5 可复现收口基线）** 中合入零行为变化的 PGO/前端计时遥测、19 序列统一严格评测脚本、Holm–Bonferroni/Bootstrap 统计与后验残差诊断工具链。

---

## 核心特性

1. **主用与工程可选地图后端（`mapping/map_backend`）**
   - **`ikdtree`（统一主用默认后端）**：继承 FAST-LIO2 增量 k-d 树，在野外非结构化植被、起伏地形、大曲率光滑盾构管片以及全部统一严格基准中作为主用通用前端。
   - **`voxel_map`（VoxelMap++ 概率体素平面图，工程可选后端）**：基于多层级八叉树体素与概率平面协方差融合的工程实现选项；在室内走廊、建筑楼层与规整隧道中可降低 CPU 与峰值内存占用，而在野外植被或低平面特征场景仍推荐使用主用 `ikdtree` 后端。
2. **全局 $\mu$-统一可观性监督（Frontend & Backend）**
   - 前端计算 LiDAR 测量信息相对先验信息的广义特征值信息增益比 $\mu \in \mathbb{R}^6$，通过 `mu_ieskf_decouple_en` 在退化子空间收紧偏置先验，抑制退化轴偏置泄漏而不畸变正常方向。
   - 后端将同一 $\mu$ 谱贯通至 **动态关键帧门控**（`use_mu_dynamic_keyframe`）、**各向异性 6×6 里程计协方差耦合**（`enable_mu_coupled_covariance`）、**方向性重力准入** 与 **结构先验门控**。
3. **重力先验 Smoothstep 门控与分块回环协方差**
   - 在 `enable_prior_arbitration` 下，默认仅启用基于持续姿态漂移死区到全权的连续 Smoothstep 重力信息混合与固定 `Huber`（`k = 1.345`），配合 IMU 静止/质量门控移除 `15°` 残差硬悬崖（`gravity_max_att_res_deg: 0.0`）。历史 S8 启发式旋钮（`enable_bidirectional_plane_downweight`、`enable_legacy_u_struct_cap`、`gravity_huber_k_drift > 1.345`）已在 `v0.5.6+` 默认路径关闭，仅保留为可复现消融开关。
   - 异步 `small_gicp` 回环配准采用旋转/平移解耦分块 Hessian 协方差与 Cauchy/Huber 自适应核，并对 GTSAM TBB 调度序列化与原子回滚（含 EMA/streak/回环窗状态）保护。
4. **$\mu$-门控、重力不变性校准与 Bridge v2 跨段共面桥接**
   - 按弧长分段提取并追踪局部锚定平面（`LocalPlaneAnchorFactor` + `LocalPlane3Factor`，局部质心物理点面距消除远原点杠杆放大）与圆管截面（4-DoF `CylinderSectionFactor`）；引入零曼哈顿假设的跨帧重力夹角不变性 $\Delta\theta_g$ 校准（`enable_plane_gravity_invariance`，锚点保持未膨胀高斯噪声）与 3-DoF `DCS`。
   - **跨段共面桥接因子 v2（`InterSegmentPlaneFactor`）**（`enable_inter_segment_plane_bridge`）：仅依赖段间局部相对位姿 $a_1 T_{a_2}$ 桥接连续分段平面地标，集成**子段多帧独立观测门控**、`ISAM2` 增量协方差与超弧长**不确定度感知 $\sigma$ 缩放**、**父段质量门槛**（未膨胀均值残差 `<= 0.45`）与**链根累计弯曲守卫**（`<= 3.5°`、单跳 `<= 2.0° / 0.08 m`），抑制弯曲毛面隧道多跳假桥链并跨段传递全局姿态/高度约束。
5. **M1–M4-lite 结构可观测性分析、无规范结构后端与后验残差诊断（`v0.5.6+` 冻结 TIM 基线，通过 `pgo_backend/structural_backend_mode` 切换）**
   - **可观测性与结构增益模块（`structural_information`）**（离线理论分析与单元测试模块，不链接进在线节点）：在 GTSAM 右切空间实现点面/圆柱/重力先验 Hessian 累积及外参伴随传输（`lidarRightToImuJacobian`），计算轨迹局部与全局不可观测零空间（命题 1）及 Schur 补增广结构可观度 $\mu_k(S, B_{\text{prior}})$（命题 2）。
   - **无规范平面轨因子与质心枢轴协方差（`SmartPlaneTrackFactor` / `RelativePlaneFactor` + `plane_covariance`）**：当 `structural_backend_mode: "gauge_free"` 时，在因子内部完成对潜平面变量的动态 $3\times 3$ Schur 消元，使 `iSAM2` 中 **`p` 地标数为 `0`**；采用基于点散射矩与传感器距离/方位角方差的质心枢轴 $3\times 3$ 切空间全协方差（消除前向 LiDAR 远原点假杠杆力矩），并对跨段接缝观测执行 $\frac{1}{2}+\frac{1}{2}$ Fisher 精度均分与有界轨道密封边缘化。
   - **命题 1 完整旋转可观测性部分秩星座配准桥（`PlaneRegistrationFactor`）**：独立拟合前后弧段局部多平面星座，通过马氏二分匹配 + 5 阶段 Yang GNC-TLS 求解 $SE(3)$，按 $D_L$ 归一化 Fisher 信息 SVD 构造仅约束可观测子空间的部分秩位姿因子；`v0.5.6+` 默认以 **命题 1 完整 $SO(3)$ 可观测性门槛（`reg_min_rank: 5`，配套将 `reg_min_norm_eigenvalue` 从 `4.0` 调整至 `0.5`）** 作为决定性准入条件（拒绝 `rank <= 3` 平行平面漂移桥），跳过热路径 `Marginals` 增益计算。命题 2 增益门（`reg_min_structural_gain > 0`，即 `m3_gain_gated`）与剪枝接口仅保留作诊断与消融用途，默认路径不启用、论文主线不主张增益门。
   - **后验 6-DoF 里程计边残差统计与离线 3-DoF 后验归一化平移误差诊断**：`PgoBackend` 记录全部相对里程计边，在 `stop()` 导出 `pgo_final.csv`（含 `odom_nis_count / odom_nis_mean / odom_nis_p90 / odom_nis_in99_ratio`）及 `pgo_final_pos_cov.csv`，严格评测脚本 `eval_strict_campaign.py` 在真值对齐与未对齐对照下同步计算离线 3-DoF 后验归一化平移误差及 `eigvalsh < 1e-7` 过滤比例，用于诊断良定闭环态（偏保守）与不可观零空间态（过自信），不作为经典预拟 Kalman 一致性通过检验。

---

## 系统架构概览

> 完整模块化架构图、线程边界 `flowchart`、核心类 `classDiagram`、生命周期时序图与源码结构审计见 [docs/architecture.md](docs/architecture.md)。

```mermaid
flowchart LR
    L["LiDAR + IMU"] --> PRE["点云去畸变与预处理<br/>preprocess"]
    PRE --> FE["FAST-LIO2 IESKF 前端<br/>MapBackend: ikd-Tree / VoxelMap++"]
    FE --> MU["广义特征值 μ 可观性分析<br/>退化子空间偏置先验收紧"]
    MU --> DKF["μ-驱动动态关键帧门控<br/>dynamic_keyframe"]
    DKF --> PGO["GTSAM iSAM2 后端因子图<br/>pose_graph"]
    MU --> COV["μ-耦合各向异性里程计因子"]
    MU --> GRAV["持续漂移死区门控重力因子"]
    MU --> STRUCT["分段平面 / 圆管结构先验因子"]
    DKF --> LOOP["异步 small_gicp 回环线程<br/>分块 Hessian 协方差 + Cauchy 核"]
    COV --> PGO
    GRAV --> PGO
    STRUCT --> PGO
    LOOP --> PGO
    PGO --> OUT["/pgo/odometry, /pgo/path, /pgo/map<br/>可选退出时导出全局 PCD"]
```

---

## 双后端选型建议

基于 `v0.4.1` 同二进制 19 序列（含室内建筑、长走廊、矿山/盾构/城市隧道、越野林地、窄楼梯）完整消融实测：

| 适用场景 | 推荐 `map_backend` | 典型表现说明 |
| :--- | :---: | :--- |
| **室内建筑、长走廊、规整隧道、窄楼梯、算力/内存受限平台** | **`voxel_map`** | 全 19 序列平均总 CPU 降低约 **12.4%**、峰值 RSS 平均降低约 **116 MB**；室内与规整隧道（如 `exp06`、`exp07`、`Tunneling_tunnel5`、`hallway`、`stairs_gamma`）精度、帧率与点云锐度（MME）均优于 `ikd-Tree` |
| **野外草木/林地、光滑圆弧盾构管片、低特征退化及通用未知环境** | **`ikdtree`** | 不依赖强平面假设，在树冠/起伏地形与光滑曲面管壁场景中保持稳定局部点面匹配，避免纯平面体素初始化缺失导致的发散 |

---

## 环境依赖

- **操作系统 / ROS**：Ubuntu 20.04 + ROS 1 Noetic（`roscpp`, `rospy`, `pcl_ros`, `tf`, `eigen_conversions`, `message_generation`）
- **核心第三方库**：
  - `Eigen3`
  - `PCL >= 1.8`
  - `GTSAM >= 4.2`（需启用 Eigen / TBB 支持）
  - [`small_gicp`](https://github.com/koide3/small_gicp)（CMake `find_package(small_gicp REQUIRED)`）
  - [`livox_ros_driver2`](https://github.com/Livox-SDK/livox_ros_driver2)（支持 Livox Mid-360 / Avia / Horizon）
  - `OpenMP`（C++17 编译器，如 GCC >= 9）

---

## 编译指南

将本仓库克隆为 Catkin 工作区（或将 `src/FAST_LIO` 放入已有 Catkin 工作区的 `src/` 下）：

```bash
# 1. 加载 ROS 与 Livox 驱动环境
source /opt/ros/noetic/setup.bash
source <path_to_livox_ws>/devel/setup.bash

# 2. 编译 fast_lio（推荐 Release 模式）
cd <path_to_fastlio_ws>
catkin build -j 2 fast_lio
# 若使用 catkin_make：
# catkin_make -DCMAKE_BUILD_TYPE=Release -j2

# 3. 加载工作区环境
source devel/setup.bash
```

---

## 快速启动

根据所用雷达选择对应 launch 文件与配置：

```bash
# Livox Mid-360（默认开启 voxel_map 后端 + PGO + 回环 + 结构先验）
roslaunch fast_lio mapping_mid360.launch

# Livox Avia / Horizon
roslaunch fast_lio mapping_avia.launch
roslaunch fast_lio mapping_horizon.launch

# Hesai XT-32（例如 Hilti 数据集）
roslaunch fast_lio mapping_hesai_XT32.launch

# GEODE 数据集（platform 支持 alpha / gamma，可选 enable_loops:=true）
roslaunch fast_lio mapping_geode.launch platform:=gamma enable_loops:=true rviz:=true

# Velodyne / Ouster64 / MARSIM
roslaunch fast_lio mapping_velodyne.launch
roslaunch fast_lio mapping_ouster64.launch
roslaunch fast_lio mapping_marsim.launch
```

随后播放对应 rosbag（离线回放建议使用 `--clock` 并确保 `use_sim_time` 设置正确）：

```bash
rosbag play --clock <your_bag.bag>
```

---

## 核心配置参数说明

所有传感器预设均位于 [`src/FAST_LIO/config/`](src/FAST_LIO/config/)，均已清理冗余实验项与本机硬编码路径，结构一致：

| 参数分组 | 关键参数 | 说明 |
| :--- | :--- | :--- |
| `common` | `lid_topic`, `imu_topic`, `time_sync_en`, `time_offset_lidar_to_imu` | 雷达/IMU 话题与软时间同步 |
| `preprocess` | `lidar_type`, `scan_line`, `blind`, `scan_rate`, `timestamp_unit` | 雷达类型（`1`: Livox, `2`: Velodyne, `3`: Ouster, `4`: Marsim, `5`: Hesai）与近距盲区 |
| `mapping` | `map_backend`, `acc_cov`, `gyr_cov`, `extrinsic_T`, `extrinsic_R` | 地图后端选择（`ikdtree` / `voxel_map`）、IMU 噪声与雷达到 IMU 外参 |
| `voxel_map` | `voxel_size`, `max_layer`, `plane_flatness_ratio`, `enable_plane_merging`, `local_map_half_len`, `max_root_voxels`, `mu_freeze_thresh` | VoxelMap++ 体素尺寸、八叉树层数、共面合并、滑窗范围与退化冻结阈值（仅 `map_backend: "voxel_map"` 时生效） |
| `degeneracy_aware_feature` | `diagnostics_en`, `mu_thresh`, `mu_ieskf_decouple_en`, `mu_bias_thresh`, `mu_min_weight` | 前端 $\mu$ 诊断日志与退化子空间偏置先验收紧 |
| `pgo_backend`（基础/动态关键帧） | `enable`, `keyframe_distance`, `keyframe_angle_deg`, `dynamic_keyframe_en`, `use_mu_dynamic_keyframe`, `global_map_voxel_leaf` | PGO 总开关、$\mu$-驱动动态关键帧插入与全局地图降采样叶尺寸 |
| `pgo_backend`（里程计/重力/回环） | `enable_mu_coupled_covariance`, `enable_gravity_factors`, `enable_prior_arbitration`, `gravity_arb_min_chain_span_m`, `gravity_arb_loop_window_kfs`, `gravity_huber_k_drift` (`1.345`), `enable_bidirectional_plane_downweight` (`false`), `enable_legacy_u_struct_cap` (`false`), `gravity_max_att_res_deg`, `enable_loop_factors`, `enable_mu_loop_covariance` | 耦合里程计噪声、`M4-lite` 收敛重力先验门控（默认关闭旧式结构/双向降权/自适应 Huber 放大等退化启发式旋钮）、分块协方差 `small_gicp` 回环，以及退出时自动导出在线 6-DoF 相对里程计 NIS（`pgo_final.csv`）与位置协方差（`pgo_final_pos_cov.csv`） |
| `pgo_backend`（结构先验与无规范模式） | `structural_backend_mode`（`gauge_free` / `legacy_anchored`）, `enable_plane_priors`, `plane_dcs_c`, `plane_use_centroid_dist_matching`, `enable_plane_gravity_invariance`, `enable_inter_segment_plane_bridge`, `reg_min_rank` (`5`), `reg_min_norm_eigenvalue` (`0.5`), `enable_cylinder_priors` | 默认 YAML 预设显式启用 `structural_backend_mode: "gauge_free"`、`reg_min_rank: 5` 与 `reg_min_norm_eigenvalue: 0.5`，运行无规范 `SmartPlaneTrackFactor`、质心枢轴全协方差与命题 1 完整旋转可观测性准入的部分秩 `PlaneRegistrationFactor`（命题 2 `reg_min_structural_gain` 默认 `0.0` 仅作可选诊断开关） |
| `pcd_save` | `pcd_save_en`, `pgo_pcd_save_en`, `pgo_pcd_save_path` | 是否在退出时导出前端或 PGO 优化后全局点云（默认关闭；未填路径时输出至 `src/FAST_LIO/PCD/pgo_map.pcd`） |

---

## ROS 话题接口

### 订阅话题
- 雷达点云与 IMU 话题由各 YAML 中 `common/lid_topic` 与 `common/imu_topic` 指定。

### 发布话题
- **前端实时里程计与点云**：`/Odometry` (`nav_msgs/Odometry`)、`/path` (`nav_msgs/Path`)、`/cloud_registered`、`/cloud_registered_body`、`/cloud_effected`、`/Laser_map` (`sensor_msgs/PointCloud2`)
- **PGO 后端优化结果**：`/pgo/odometry` (`nav_msgs/Odometry`)、`/pgo/path` (`nav_msgs/Path`)、`/pgo/map` (`sensor_msgs/PointCloud2`)、回环约束可视化标记
- **退化与健康诊断**（开启 `diagnostics_en: true`）：`/fast_lio/eigenvalues`、`/fast_lio/health_status` (`std_msgs/Float32MultiArray`)

---

## 精简单元测试与严格评测脚本使用说明

本仓库公开的 `master` 分支保留 **5 组精简核心 C++ 单元测试套件（共 83 个测试用例）**、M1 可观测性合成曲率仿真脚本及严格门控批测/统计脚本（零本机硬编码路径），用于验证因子 Jacobian、命题 1–3 可观测性/Loewner 无偏融合理论（[docs/tro_theory_notes.md](docs/tro_theory_notes.md)）、无规范 Schur 消元、部分秩星座配准、合成高斯 $\chi^2_3 / \chi^2_6$ 后验残差标定与全长退化数据集指标：

### 1. 编译并运行公开核心 5 套件单元测试

```bash
source /opt/ros/noetic/setup.bash
source <path_to_livox_ws>/devel/setup.bash
cd <path_to_fastlio_ws>
catkin build -j 4 fast_lio
catkin build -j 2 fast_lio --make-args test_subspace_projection test_dynamic_keyframe test_pgo_measurements test_voxel_plane_map test_tro_structural
source devel/setup.bash
for t in test_subspace_projection test_dynamic_keyframe test_pgo_measurements test_voxel_plane_map test_tro_structural; do
    ./devel/lib/fast_lio/$t || exit 1
done
```

### 2. 运行 M1 合成曲率可观测性验证（`tro_observability_sim.py`）

```bash
python3 src/FAST_LIO/tools/tro_observability_sim.py --out-csv /tmp/m1_curvature_sweep.csv
```

### 3. 运行严格门控批测脚本（`eval_strict_campaign.py`）

脚本位于 [`src/FAST_LIO/tools/eval_strict_campaign.py`](src/FAST_LIO/tools/eval_strict_campaign.py)，对每次运行强制校验完整性硬断言（`event_failed_count == 0`、`indeterminant_count == 0`、`reset_count == 0`、`duration_coverage_ratio >= 0.98`，以及针对每序列固定参考帧数的 `kf_coverage_ratio >= 0.92`）：

```bash
source /opt/ros/noetic/setup.bash
source <path_to_fastlio_ws>/devel/setup.bash
# 支持 --part: tim_default / tim_main / tim_noloop / tim_noloop_ext / tim_baseline / tim_ablation / tim_runtime / tim_ladder / tim_ext_default / tim_t3_geode / tim_t3_ours_avia / tim_baseline_1x / tim_v058_verify 等，支持 --resume
python3 src/FAST_LIO/tools/eval_strict_campaign.py \
    --bags-root <path_to_bags_root> \
    --part tim_main \
    --out /tmp/fastlio_strict_eval \
    --resume
# 统计汇总（Bootstrap 95% CI、exact/approx Wilcoxon、Holm-Bonferroni、Win/Tie/Loss、后验残差诊断）
python3 src/FAST_LIO/tools/tim_stats_report.py --self-test
python3 src/FAST_LIO/tools/tim_stats_report.py /tmp/fastlio_strict_eval/results_tim_*.json --out /tmp/tim_stats.md
# 生成 TIM 终版 Tables I-IX 与 CSV（可搭配物理隔离的外部 SOTA 结果目录）
python3 src/FAST_LIO/tools/tim_final_tables.py \
    --p4-dir /tmp/fastlio_strict_eval \
    --sota-dir <path_to_sota_results> \
    --out /tmp/tim_final_tables.md
```

---

## 版本演进（`master` 里程碑）

- **`0.0.1` – `0.0.4`**：实现前端特征值分解与退化量化分析、代码结构重构与风格规整
- **`0.1.0` – `0.1.2`**：引入动态噪声、调试诊断及 Hesai XT-32 雷达支持
- **`0.2.1`**：完善动态关键帧、多会话恢复框架、PGO 点云导出与统一彩色日志
- **`0.3.0` – `0.3.1`**：建立全局 $\mu$-统一可观性监督、方向性 $\mu$ 重力门控、Hessian 回环协方差、前端 `hShareModel` 优化与 GTSAM TBB 序列化防崩溃
- **`0.4.0`**：新增 $\mu$-门控分段局部平面与圆管截面结构先验因子、锚点局部平面与 PGO 原子回滚保护
- **`0.4.1`**：抽象前端地图后端并实现 VoxelMap++ 概率体素平面图；新增持续姿态漂移重力死区门控与分块回环旋转协方差，修复长走廊弯曲漂移
- **`0.5.0`**：全面精简与统一全部 9 份传感器 YAML 配置（移除冗余/废弃参数与硬编码路径）、剥离非主功能测试/离线脚本，整理发布文档并构建完整里程碑主分支
- **`v0.5.1`**：实现竞争先验双侧仲裁（S8 v2）：平面侧引入零曼哈顿假设的跨帧重力夹角不变性 $\Delta\theta_g$ 与原生 GTSAM 3-DoF DCS 降权，重力侧引入带确认与迟滞锁存的连续 Smoothstep 信息量仲裁
- **`v0.5.2`**：完成 S8 v3 先验仲裁重构（移除僵尸参数与 `5°` 硬悬崖、EMA 滞回、锚点规范保护、关闭回环记账隔离），新增 `InterSegmentPlaneFactor` 跨段共面桥接因子与质心局部点面距关联修复，并附带核心单元测试与严格评测脚本 `eval_strict_campaign.py`
- **`v0.5.4`**：完成算法收敛：升级 S8 v4 真双向先验仲裁（累计链长+5帧未膨胀滑动残差窗+20帧回环窗+50帧锁存上限、对称 `r_g/r_p` 平面降权、漂移自适应 `Huber`、`gravity_max_att_res_deg: 0.0` 去硬悬崖）与 Bridge v2 假阳性治理（子段多帧独立观测门控、增量协方差/弧长缩放、父段质量门控与链根弯曲守卫），统一采用固定参考帧数评测并补齐 3 遍 E1'–E5' 全量实验（公开 4 套件 / 60 用例测试全部通过）
- **`v0.5.5`**：完成 M0–M3 结构可观测性理论与无规范（gauge-free）结构估计阶段封装（含方案 B 三项机理修正 `v2b`）：新增 `structural_information` 可观测性/Schur 增益模块、`plane_covariance` 质心枢轴 3×3 切空间全协方差（精确入射角投影方差）、`SmartPlaneTrackFactor`/`RelativePlaneFactor`（动态 Schur 消元实现 iSAM2 零 `'p'` 地标、接缝 $\frac{1}{2}+\frac{1}{2}$ Fisher 精度均分与有界轨道密封）、及 `PlaneRegistrationFactor` 部分秩 GNC-TLS 跨段配准桥（强制 $\ge 2$ 对匹配与自由度冗余 $\ge 1$），并保留轻量 A/B 开关 `structural_backend_mode`；公开 5 套件 / 72 用例单元测试及全 10 序列 × 3 遍（114 轮）严格评测全部通过
- **`v0.5.6`**：完成 M3.5 / M4-lite 收敛并确立冻结版 IEEE TIM 基线：以命题 1 完整 $SO(3)$ 旋转可观测性门槛（`reg_min_rank = 5`、`reg_min_norm_eigenvalue = 0.5`）作为部分秩星座配准默认准入开关（跳过热路径 `Marginals` 增益计算，保留命题 2 增益接口作诊断用途）；从 9 份默认 YAML 与 C++ 默认路径移除 `enable_bidirectional_plane_downweight`、`enable_legacy_u_struct_cap`、`gravity_huber_k_drift` 等 3 项退化启发式旋钮；新增在线 6-DoF 相对里程计 NIS 统计导出（`pgo_final.csv`）与基于 `pgo_final_pos_cov.csv` 的离线 GT 3-DoF 平移 NEES 评估；5 套件核心单测扩展至 **`78 / 78` PASSED**，零参数覆盖默认 YAML 的全 10 序列 × 3 遍（30 轮 `tro_m4_lite`）严格评测 100% 满足完整性硬门与零 `'p'` 地标约束
- **`v0.5.7`**：架构图谱审计、构建去重与 P0 / P1 / P2 安全及并发隐患闭环修复：新增 `docs/architecture.md`（含 3 张 Mermaid 架构/类/时序图与修复台账）；删除死文件（`Exp_mat.h`、`matplotlibcpp.h`）、移除 `PythonLibs` 死依赖并在 `CMakeLists.txt` 中抽离 `fast_lio_structural_core` / `fast_lio_pgo_core` 静态库实现构建去重，同步清理零调用死代码、修复头文件守卫与内部拼写；修复全部 12 项 P0 / P1 / P2 隐患（`VoxelPlaneMap::dissolveMergedGroup` 值传递防 UAF、`evictOutsideBox` 驱逐解散合并组、`gauge_free` 消除圆柱段双执行、`PgoBackend` `loop_log_enabled_` 原子状态、`clonePimWithRotatedGravity` 与跨会话合并重编号同步、`odom_edges_` 异常回滚、`stop()` 幂等门控与无死锁 `computeOdomNisSummaryLocked`、`LaserMapper` 队列与锁卫生、`plane_registration` 信赖域阻尼与雅可比去重等）；补充 5 项回归单元测试，公开 5 套件核心单测达 **`83 / 83` PASSED**，代表性 6 序列（`m4_lite_v056`）+ `VoxelPlaneMap`（`vox_full`）零精度损失回归验证通过（其中 `Shield_tunnel6_gamma` 从 `42.2423 m` 改善至 `42.1152 m`）
- **`v0.5.8`**：IEEE TIM Phase 5 可复现收口版本（核心算法与默认 YAML 相对 `v0.5.7` 零改动）：将开发分支 `5e396c5` 上零行为变化的 PGO/前端计时遥测（`pgo_timing_summary.csv`、`pose_graph.{hpp,cpp}`）与全套 TIM 评测/诊断工具（`eval_strict_campaign.py` 新增 `tim_*` 模式与 `baseline_odom.bag` 冲洗同步、`tim_stats_report.py` 升级 exact/approx Wilcoxon + Holm–Bonferroni + Win/Tie/Loss + 后验残差诊断口径、`tim_final_tables.py` 生成 Tables I–IX 及 CSV）合并入公开 `master`；同步修复 `README.md` 默认门控描述、测试计数（`78 → 83`）、`structural_information` 离线模块声明与 `package.xml` 版本号

---

## 致谢

本项目基于以下优秀开源工作进行二次开发与融合：
- [FAST-LIO2](https://github.com/hku-mars/FAST_LIO) (HKU MaRS Lab)
- [GTSAM](https://github.com/borglab/gtsam)
- [small_gicp](https://github.com/koide3/small_gicp)
- [VoxelMap / VoxelMap++](https://github.com/hku-mars/VoxelMap) 概率体素平面地图建模思想
