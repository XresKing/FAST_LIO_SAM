# FAST_LIO_SAM (v0.5.2)

基于 **FAST-LIO2** 与 **GTSAM iSAM2** 构建的退化感知激光惯性 SLAM 系统。在保持高实时性前端 IESKF 紧耦合里程计的基础上，引入**全局信息增益比 $\mu$ 统一可观性监督**、**`ikd-Tree` 主用后端（及可选 `VoxelMap++` 工程前端选项）**、**异步 `small_gicp` 分块协方差回环检测**、**双向先验仲裁重力因子（S8 v3）**，以及**带跨帧重力不变性与跨段共面桥接的局部结构化先验因子**。

---

## 核心特性

1. **主用与工程可选地图后端（`mapping/map_backend`）**
   - **`ikdtree`（统一主用默认后端）**：继承 FAST-LIO2 增量 k-d 树，在野外非结构化植被、起伏地形、大曲率光滑盾构管片以及全部统一严格基准中作为主用通用前端。
   - **`voxel_map`（VoxelMap++ 概率体素平面图，工程可选后端）**：基于多层级八叉树体素与概率平面协方差融合的工程实现选项；在室内走廊、建筑楼层与规整隧道中可降低 CPU 与峰值内存占用，而在野外植被或低平面特征场景仍推荐使用主用 `ikdtree` 后端。
2. **全局 $\mu$-统一可观性监督（Frontend & Backend）**
   - 前端计算 LiDAR 测量信息相对先验信息的广义特征值信息增益比 $\mu \in \mathbb{R}^6$，通过 `mu_ieskf_decouple_en` 在退化子空间收紧偏置先验，抑制退化轴偏置泄漏而不畸变正常方向。
   - 后端将同一 $\mu$ 谱贯通至 **动态关键帧门控**（`use_mu_dynamic_keyframe`）、**各向异性 6×6 里程计协方差耦合**（`enable_mu_coupled_covariance`）、**方向性重力准入** 与 **结构先验门控**。
3. **双向一致性仲裁重力因子（S8 v3）+ 分块回环协方差**
   - 在 `enable_prior_arbitration` 下采用 **EMA 平滑残差驱动的真双向仲裁**：低误差区间拦截单帧动态尖峰并保留局部 $\mu$ 截断保护；当存在强自洽结构平面支撑（`gravity_arbitration_min_plane_tracks`、`gravity_arb_max_struct_norm_res`）且无有效回环时软限制重力绕过权重（`arb_u <= 1 / s_scale^2`），仅在强漂移或闭环确认后释放并由 `Huber(1.345)` 保护 `Pose3AttitudeFactor`。移除 `5°` 硬悬崖（统一设为 `gravity_max_att_res_deg: 15.0`），并在关闭回环时保持 `loop_constraints_` 严格隔离。
   - 异步 `small_gicp` 回环配准采用旋转/平移解耦分块 Hessian 协方差与 Cauchy/Huber 自适应核，并对 GTSAM TBB 调度序列化与原子回滚（含 EMA/streak 状态）保护。
4. **$\mu$-门控、重力不变性校准与跨段共面桥接的结构先验**
   - 按弧长分段提取并追踪局部锚定平面（`LocalPlaneAnchorFactor` + `LocalPlane3Factor`，局部质心物理点面距消除远原点杠杆放大）与圆管截面（4-DoF `CylinderSectionFactor`）；引入零曼哈顿假设的跨帧重力夹角不变性 $\Delta\theta_g$ 校准（`enable_plane_gravity_invariance`，锚点保持未膨胀高斯噪声）与 3-DoF `DCS`。
   - **跨段共面桥接因子 `InterSegmentPlaneFactor`**（`enable_inter_segment_plane_bridge`）：仅依赖段间局部相对位姿 $a_1 T_{a_2}$ 桥接连续分段平面地标，配合跨段 $\Delta\theta_g$ 守卫，在不引入全局远原点病态的前提下跨段传递滚动/俯仰与高度约束。

---

## 系统架构概览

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
| `pgo_backend`（里程计/重力/回环） | `enable_mu_coupled_covariance`, `enable_gravity_factors`, `enable_prior_arbitration`, `gravity_arbitration_min_plane_tracks`, `gravity_arb_max_struct_norm_res`, `gravity_arb_ema_alpha`, `gravity_max_att_res_deg`, `enable_loop_factors`, `enable_mu_loop_covariance` | 耦合里程计噪声、S8 v3 双向重力-结构一致性仲裁与分块协方差 `small_gicp` 回环 |
| `pgo_backend`（结构先验与跨段桥接） | `enable_plane_priors`, `plane_dcs_c`, `enable_plane_gravity_invariance`, `enable_inter_segment_plane_bridge`, `plane_bridge_max_angle_deg`, `plane_bridge_max_dist_m`, `plane_bridge_dcs_c`, `enable_cylinder_priors` | 分段锚定平面（DCS + $\Delta\theta_g$ 校准）、`InterSegmentPlaneFactor` 跨段共面桥接与圆管截面先验开关 |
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

本仓库 `master` 分支保留了核心 4 组 C++ 单元测试套件及严格门控批测脚本（零本机硬编码路径），用于验证因子 Jacobian、S8 双向仲裁、跨段桥接与全长退化数据集指标：

### 1. 编译并运行核心 C++ 单元测试

```bash
source /opt/ros/noetic/setup.bash
source <path_to_livox_ws>/devel/setup.bash
cd <path_to_fastlio_ws>
catkin build -j 2 fast_lio
catkin build -j 2 fast_lio --catkin-make-args test_subspace_projection test_dynamic_keyframe test_pgo_measurements test_voxel_plane_map
source devel/setup.bash
for t in test_subspace_projection test_dynamic_keyframe test_pgo_measurements test_voxel_plane_map; do
    ./devel/lib/fast_lio/$t || exit 1
done
```

### 2. 运行严格门控批测脚本（`eval_strict_campaign.py`）

脚本位于 [`src/FAST_LIO/tools/eval_strict_campaign.py`](src/FAST_LIO/tools/eval_strict_campaign.py)，对每次运行强制校验 5 项完整性硬断言（`event_failed_count == 0`、`indeterminant_count == 0`、`reset_count == 0`、`kf_coverage_ratio >= 0.99`、`duration_coverage_ratio >= 0.98`）：

```bash
source /opt/ros/noetic/setup.bash
source <path_to_fastlio_ws>/devel/setup.bash
# 支持 --part: e1_core / e1_ctrl / e1 / e2 / p3_core / p3_ctrl / p3，支持 --resume 断点续跑
python3 src/FAST_LIO/tools/eval_strict_campaign.py \
    --bags-root <path_to_bags_root> \
    --part p3 \
    --out /tmp/fastlio_strict_eval \
    --resume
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
- **`v0.5.2`**：完成 S8 v3 双向先验仲裁重构（移除僵尸参数与 `5°` 硬悬崖、EMA 滞回、锚点规范保护、关闭回环记账隔离），新增 `InterSegmentPlaneFactor` 跨段共面桥接因子与质心局部点面距关联修复，并附带 4 组精简核心单元测试及严格门控批测脚本 `eval_strict_campaign.py`

---

## 致谢

本项目基于以下优秀开源工作进行二次开发与融合：
- [FAST-LIO2](https://github.com/hku-mars/FAST_LIO) (HKU MaRS Lab)
- [GTSAM](https://github.com/borglab/gtsam)
- [small_gicp](https://github.com/koide3/small_gicp)
- [VoxelMap / VoxelMap++](https://github.com/hku-mars/VoxelMap) 概率体素平面地图建模思想
