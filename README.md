# FAST_LIO_SAM (v0.7.5)

> **IEEE TIM Stage 2 终局冻结版本（`v0.7.5`，算法二进制与 YAML 冻结于 `v0.7.4` / `a5807c2`）**：在 `v0.6.18`（`67d418c`）基础上完成 **`v0.6.19a → v0.7.5`** 方法论升级——**`M1.5`** 跨关键帧相关保持的相对里程计链传播（`RelativeOdomPropagator`）、**`M4 (C2)`** 等立体角空间相关方向信息建模（`spatial_corr_info`）、**`M5 (E)`** 弱子空间信息平面观测抽稀（`SmartPlaneTrackFactor`）、**`M6 (N17 + N14)`** 方向 MSE 风险受限结构/回环融合与三态保真旁路（`NativeBypass / Enhanced / RigidFrozenBypass`），以及 **`M7 (N03 + N18)`** 双层定位完整性监测与严格 4 序列共形标定保护级（`k_alpha = 1.4317`，15 序列零泄漏）。
>
> **冻结基准成绩（`1.0×` 串行、严格同分母、`19/19` + `41/41` `MANIFEST VERIFIED`、`28/28` C++ gtest / `201/201` 用例 + `test_p2_manifest.py` 全通过）**：
> - **有效定位通过率（严格分开，严禁混排）**：全部 19 序列 **`9/19 (47.4%)`** ｜ 17 有 GT 序列 **`9/17 (52.9%)`** ｜ 与上游原生 `U0` 共同 12 序列 **`9/12 (75.0%)` vs `8/12 (66.7%)`**；未发散子集 `BK vs FE`（`n = 13`）中位 `Δ = +0.00%`（W/T/L = `1/12/0`, `p = 0.04105`），`BK vs U0`（`n = 12`）中位 `Δ = -3.12%`（W/T/L = `7/1/4`）。
> - **`v0.6.18` 历史口径勘误与诚实边界**：`v0.6.18` 报告中的 `11/16 全场第一`、`integrity_failed = 0/16`、`3 遍 σ = 0.0000` 及 `exp16 "36× 提升"` 口径已于 `v0.6.19` 正式勘误撤回（见 [docs/v0619_remediation_and_honest_baseline_report.md](docs/v0619_remediation_and_honest_baseline_report.md)）。`v0.7.4` 切断 `UNAVAILABLE` 后空云关键帧使 `stairs_gamma` 空云 KF **`468 → 0`**（提前量 `+138.0 s`）、`Urban_Tunnel03` **`206 → 0`**（`23419 → 1030.8 m`）、`flat_surfaces_smooth` **`3896 → 17.04 m`**、`flat_surfaces_aggressive` **`101 → 4`**（`1359 → 18.91 m`, `+13.60 s`）；`hallway` 终点闭合 **`0.032 m`**（开环长走廊瞬时 `UNAVAILABLE` `9.86%`，闭环后 `2/2` 自动恢复）；`Shield_tunnel6_gamma` 诚实揭示纯 1D 零空间轴向滑移边界（`31.24 m` 中 `30.73 m` 集中于弱轴 `vt0`，`HMI(2m) = 98.32%`）。`N19` 离线评估确认 `NO-GO` 并跳过；**`N09` 外部未见 Lock-box 数据集待准备后通过 `--part v075_lockbox` 零改动盲测**。
>
> 完整报告见：[v0.7.5 Stage 2 终局报告](docs/v075_tim_stage2_final_report.md) ｜ [v0.7.2 Stage 0+1 报告](docs/v072_stage0_stage1_report.md) ｜ [v0.6.19 勘误报告](docs/v0619_remediation_and_honest_baseline_report.md) ｜ [架构图谱](docs/architecture.md)。

基于 **FAST-LIO2** 与 **GTSAM iSAM2** 构建的**相关性感知不确定度传播与完整性监测**激光惯性 SLAM 系统。在保持高实时性前端 IESKF 紧耦合里程计的基础上，引入**全局信息增益比 $\mu$ 统一可观性监督**、**`ikd-Tree` 主用后端（及可选 `VoxelMap++` 工程前端选项）**、**跨关键帧相关保持的 `RelativeOdomPropagator`（`M1.5`）**、**等立体角空间相关方向信息（`M4(C2)`）**、**无规范 Schur 消元与弱子空间信息平面抽稀（`M5(E)`）**、**方向 MSE 风险受限结构/回环融合与三态保真旁路（`M6`）** 以及 **双层定位完整性监测与共形保护级（`M7`）**。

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
5. **M1–M4-lite 结构可观测性分析、无规范结构后端与后验残差诊断（`v0.5.6+`，通过 `pgo_backend/structural_backend_mode` 切换）**
   - **可观测性与结构增益模块（`structural_information`）**（离线理论分析与单元测试模块，不链接进在线节点）：在 GTSAM 右切空间实现点面/圆柱/重力先验 Hessian 累积及外参伴随传输（`lidarRightToImuJacobian`），计算轨迹局部与全局不可观测零空间（命题 1）及 Schur 补增广结构可观度 $\mu_k(S, B_{\text{prior}})$（命题 2）。
   - **无规范平面轨因子与质心枢轴协方差（`SmartPlaneTrackFactor` / `RelativePlaneFactor` + `plane_covariance`）**：当 `structural_backend_mode: "gauge_free"` 时，在因子内部完成对潜平面变量的动态 $3\times 3$ Schur 消元，使 `iSAM2` 中 **`p` 地标数为 `0`**；采用基于点散射矩与传感器距离/方位角方差的质心枢轴 $3\times 3$ 切空间全协方差（消除前向 LiDAR 远原点假杠杆力矩），并对跨段接缝观测执行 $\frac{1}{2}+\frac{1}{2}$ Fisher 精度均分与有界轨道密封边缘化。
   - **命题 1 完整旋转可观测性部分秩星座配准桥（`PlaneRegistrationFactor`）**：独立拟合前后弧段局部多平面星座，通过马氏二分匹配 + 5 阶段 Yang GNC-TLS 求解 $SE(3)$，按 $D_L$ 归一化 Fisher 信息 SVD 构造仅约束可观测子空间的部分秩位姿因子；`v0.5.6+` 默认以 **命题 1 完整 $SO(3)$ 可观测性门槛（`reg_min_rank: 5`，`reg_min_norm_eigenvalue: 0.5`）** 作为决定性准入条件，跳过热路径 `Marginals` 增益计算。
6. **`v0.7.0–v0.7.5` 方法论主线：相关性传播、风险受限融合与双层完整性监测**
   - **`M1.5` 相关保持相对里程计传播（`RelativeOdomPropagator`）**：跨关键帧保留速度、偏置与锚点交叉相关性，支持链式相关协方差传播（`use_correlated_chain_cov: true`）并修复 `N01` 宏面片编解码与 `N06` 非有限先验零回退隐患。
   - **`M4 (C2)` 等立体角空间相关方向信息（`spatial_corr_info`）**：默认启用 `c2_equal_solid_angle` 等立体角分桶与 `loop_use_equal_solid_angle_patch: true`（支持 `C0`–`C4` 切换与 Woodbury 低维消元）。
   - **`M5 (E)` 弱子空间信息平面抽稀（`plane_thinning_policy: "weak_subspace_info"`）**：在有界轨迹预算下按弱可观测子空间 Schur 信息损失最小化选择长期平面观测，替代单纯等弧长抽稀。
   - **`M6 (N17 + N14)` 方向 MSE 风险受限融合与三态保真旁路（`risk_limited_fusion`）**：对候选平面与回环因子执行方差收益 vs 潜在偏差损失判据并支持回环后验回滚；将保真旁路升级为 `NativeBypass / Enhanced / RigidFrozenBypass` 状态机（无干预时精确退化为原生轨迹）。
   - **`M7 (N03 + N18)` 双层定位完整性监测与共形保护级（`IntegrityMonitor`）**：基于 4 序列严格共形标定（`k_alpha = 1.4317`，15 序列零泄漏）实时输出五态语义（`NOMINAL / DEGRADED / COASTING / UNAVAILABLE / RECOVERING`）与 `/pgo/integrity_status`；`UNAVAILABLE` 后切断纯 IMU 兜底关键帧，杜绝失锁滑行污染因子图。

---

## 系统架构概览

> 完整模块化架构图、线程边界 `flowchart`、核心类 `classDiagram`、生命周期时序图与源码结构审计见 [docs/architecture.md](docs/architecture.md)。

```mermaid
flowchart LR
    L["LiDAR + IMU"] --> PRE["点云去畸变与预处理<br/>preprocess"]
    PRE --> FE["FAST-LIO2 IESKF 前端<br/>MapBackend: ikd-Tree / VoxelMap++"]
    FE --> MU["广义特征值 mu 可观性分析<br/>退化子空间诊断与门控"]
    MU --> DKF["mu-驱动动态关键帧门控<br/>dynamic_keyframe"]
    MU --> ODOM["M1.5 / M4 相关保持传播<br/>RelativeOdom + 等立体角信息"]
    MU --> INTG["M7 双层完整性监测<br/>共形保护级与 5 态语义"]
    DKF --> PGO["GTSAM iSAM2 后端因子图<br/>pose_graph"]
    ODOM --> PGO
    MU --> GRAV["重力先验门控"]
    MU --> STRUCT["M5 弱子空间抽稀平面/圆管先验"]
    DKF --> LOOP["异步 small_gicp 回环线程<br/>等立体角协方差 + LRU 缓存"]
    GRAV --> RISK["M6 MSE 风险门与三态旁路<br/>risk_limited_fusion"]
    STRUCT --> RISK
    LOOP --> RISK
    RISK --> PGO
    PGO --> INTG
    PGO --> OUT["/pgo/odometry, /pgo/path, /pgo/map<br/>可选退出时导出全局 PCD"]
    INTG --> IOUT["/pgo/integrity_status<br/>integrity_log.csv / summary.csv"]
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
| `pgo_backend`（结构先验与无规范模式） | `structural_backend_mode`（`gauge_free` / `legacy_anchored`）, `enable_plane_priors`, `plane_thinning_policy` (`weak_subspace_info`), `plane_dcs_c`, `plane_use_centroid_dist_matching`, `enable_plane_gravity_invariance`, `enable_inter_segment_plane_bridge`, `reg_min_rank` (`5`), `reg_min_norm_eigenvalue` (`0.5`), `enable_cylinder_priors` | 默认启用无规范 `SmartPlaneTrackFactor`、`M5(E)` 弱子空间信息平面抽稀（`weak_subspace_info`）、质心枢轴全协方差与命题 1 完整旋转可观测性准入的部分秩 `PlaneRegistrationFactor`（`reg_min_structural_gain` 默认 `0.0`） |
| `pgo_backend`（`v0.7.0–v0.7.4` 相关性/风险/完整性） | `deterministic_loop_mode`, `use_correlated_chain_cov` (`true`), `spatial_info_mode` (`c2_equal_solid_angle`), `loop_use_equal_solid_angle_patch` (`true`), `risk_limited_enabled` (`true`), `native_fidelity_bypass_en` (`true`), `bypass_exit_window_kfs` (`10`), `integrity_enabled` (`true`), `integrity_k_alpha` (`1.4317`), `integrity_bias_*`, `integrity_local_alert_limit_m` (`2.0`), `integrity_hard_global_alert_limit_m` (`10.0`) | `M1.5` 相关保持链传播、`M4(C2)` 等立体角方向信息、`M6` 方向 MSE 风险门/回滚与三态保真旁路、`M7` 4 序列共形标定保护级与五态完整性监测（默认 `deterministic_loop_mode: false`，严格评测脚本自动置 `true`） |
| `pcd_save` | `pcd_save_en`, `pgo_pcd_save_en`, `pgo_pcd_save_path` | 是否在退出时导出前端或 PGO 优化后全局点云（默认关闭；未填路径时输出至 `src/FAST_LIO/PCD/pgo_map.pcd`） |

---

## ROS 话题接口

### 订阅话题
- 雷达点云与 IMU 话题由各 YAML 中 `common/lid_topic` 与 `common/imu_topic` 指定。

### 发布话题
- **前端实时里程计与点云**：`/Odometry` (`nav_msgs/Odometry`)、`/path` (`nav_msgs/Path`)、`/cloud_registered`、`/cloud_registered_body`、`/cloud_effected`、`/Laser_map` (`sensor_msgs/PointCloud2`)
- **PGO 后端优化结果与完整性**：`/pgo/odometry` (`nav_msgs/Odometry`)、`/pgo/path` (`nav_msgs/Path`)、`/pgo/map` (`sensor_msgs/PointCloud2`)、`/pgo/integrity_status`、回环约束可视化标记
- **退化与健康诊断**（开启 `diagnostics_en: true`）：`/fast_lio/eigenvalues`、`/fast_lio/health_status` (`std_msgs/Float32MultiArray`)
- **因果与完整性日志导出**：`online_published_poses.csv`（真实发布时刻因果轨迹，含 `integrity_state,trusted,pl_3d`）、`integrity_log.csv`（含 `pl_local_3d`）、`integrity_summary.csv`、`pgo_final.csv`、`pgo_final_pose_cov6.csv`

---

## 单元测试与严格评测脚本使用说明

本仓库当前保留 **全部 28 组 C++ GoogleTest 单元测试套件（共 201 个测试用例）**、`test_p2_manifest.py`、`v0.7.x` 共形保护级标定脚本、严格门控批测与正交消融工具链（覆盖 `M1.5`、`M4(C0–C4)`、`M5(A–E)`、`M6` 风险受限/旁路、`M7` 完整性五态转换与外部 Lock-box 钩子）：

### 1. 编译并运行全量 28 套件 C++ 单元测试 + Manifest 校验

```bash
source /opt/ros/noetic/setup.bash
source <path_to_livox_ws>/devel/setup.bash
cd <path_to_fastlio_ws>
catkin build fast_lio --jobs 1 --make-args -j2 --catkin-make-args tests
source devel/setup.bash
for bin in devel/lib/fast_lio/test_*; do
    [ -x "$bin" ] && ("$bin" || exit 1)
done
python3 src/FAST_LIO/test/test_p2_manifest.py
```

### 2. 运行 `v0.7.5` 全 19 序列、41 组正交消融、标定与报表工具

```bash
source /opt/ros/noetic/setup.bash
source devel/setup.bash
# 1) 全 19 序列基准（自动执行 N02 运动学硬门 + N03/N18 完整性与 RPE/弱轴指标）
python3 src/FAST_LIO/tools/eval_strict_campaign.py \
    --bags-root <path_to_bags_root> \
    --part v075_full19 \
    --out /tmp/tim_v075/full19 \
    --resume
# 2) 41 组正交消融（A0..A4 x 8 序列 + stairs A4，A5 直接复用 full19）
python3 src/FAST_LIO/tools/eval_strict_campaign.py \
    --bags-root <path_to_bags_root> \
    --part v075_ablation \
    --out /tmp/tim_v075/ablation \
    --resume
# 3) 共形保护级标定（严格 4 序列标定集，15 序列零泄漏）与 Table 1-4 生成
python3 src/FAST_LIO/tools/calibrate_protection_levels.py --help
python3 src/FAST_LIO/tools/tim_v075_report_builder.py \
    --full19 /tmp/tim_v075/full19/results_v075_full19.json \
    --ablation /tmp/tim_v075/ablation/results_v075_ablation.json \
    --calibration /tmp/tim_v074/pl_calibration.json \
    --bags-root <path_to_bags_root> \
    --out /tmp/tim_v075/v075_tables.md
# 4) N09 外部未见 Lock-box 零改动盲测（模板：src/FAST_LIO/tools/lockbox_manifest_template.json）
python3 src/FAST_LIO/tools/eval_strict_campaign.py \
    --part v075_lockbox \
    --lockbox-manifest /path/to/your_lockbox_manifest.json \
    --out /tmp/tim_v075/lockbox \
    --require-clean-git
```

> M1 合成曲率仿真 `tro_observability_sim.py`、历史 `tim_*` 模式与 `tim_stats_report.py` / `tim_final_tables.py` 均保留兼容。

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
- **`v0.5.8`**：IEEE TIM Phase 5 可复现收口版本（核心算法与默认 YAML 相对 `v0.5.7` 零改动）：合入 PGO/前端计时遥测与 19 序列严格评测/统计工具链
- **`v0.6.0` – `v0.6.18`**：前端保真与 `M1`–`M3` 基线演进（`v0.6.14` 15 维 `RelativeOdomPropagator`、`v0.6.15` `BiasDecoupledGravityFactor` 默认关闭负消融、`v0.6.16` 饥饿兜底与长程平面抽稀、`v0.6.17` 回环 LRU 缓存与绕行比门控、`v0.6.18@67d418c` 历史冻结基线）
- **`v0.6.19a` – `v0.6.19`**：Stage 0 勘误与真实能力边界修复（`N01` 宏面片编解码统一、`N02` 运动学/空云硬门控、`N06` 非有限先验保守回退、`N07`/`N08`/`N10`–`N13`/`N20` 评测与 23 套件测试恢复、`N15` 上游 FAST-LIO2 前端 3 处 IMU bug 归因审计；撤回 `v0.6.18` 的 `11/16` 与 `exp16 "36×"` 口径）
- **`v0.7.0`**：`M1.5` 跨关键帧相关保持的里程计链传播（`use_correlated_chain_cov: true`）与回环诊断日志时机修复
- **`v0.7.1`**：`M4` 空间相关方向性信息模型（`C0`–`C4`，默认 `C2` 等立体角分桶 `c2_equal_solid_angle`）
- **`v0.7.2`**：`M5 (E)` 弱子空间信息平面观测抽稀（`weak_subspace_info`）；纯离线 `N19` 盾构轴向微结构评估确认 `NO-GO` 并跳过
- **`v0.7.3`**：`M6 (N17 + N14)` 方向 MSE 风险受限平面/回环融合（含后验回滚）与三态保真旁路（`NativeBypass / Enhanced / RigidFrozenBypass`）
- **`v0.7.4`**：`M7 (N03 + N18)` 双层定位完整性监测（五态机 + `/pgo/integrity_status`）与 4 序列严格共形保护级（`k_alpha = 1.4317`，15 序列零泄漏；切断 `UNAVAILABLE` 后空云关键帧）
- **`v0.7.5`**：IEEE TIM Stage 2 终局冻结版本（零 C++/YAML 改动，二进制冻结于 `v0.7.4@a5807c2`）：完成 `28/28` C++ gtest（`201/201` 用例）+ `test_p2_manifest.py`、`v075_full19`（`19/19`）、`v075_ablation`（`41/41` 正交消融）、`tim_v075_report_builder.py` 与 `N09` 外部 Lock-box 模板钩子（[docs/v075_tim_stage2_final_report.md](docs/v075_tim_stage2_final_report.md)）

---

## 致谢

本项目基于以下优秀开源工作进行二次开发与融合：
- [FAST-LIO2](https://github.com/hku-mars/FAST_LIO) (HKU MaRS Lab)
- [GTSAM](https://github.com/borglab/gtsam)
- [small_gicp](https://github.com/koide3/small_gicp)
- [VoxelMap / VoxelMap++](https://github.com/hku-mars/VoxelMap) 概率体素平面地图建模思想
