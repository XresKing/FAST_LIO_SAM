# FAST_LIO_SAM (v0.5.1)

基于 **FAST-LIO2** 与 **GTSAM iSAM2** 构建的退化感知激光惯性 SLAM 系统。在保持高实时性前端 IESKF 紧耦合里程计的基础上，引入**全局信息增益比 $\mu$ 统一可观性监督**、**`ikd-Tree` / `VoxelMap++` 双前端地图后端**、**异步 `small_gicp` 分块协方差回环检测**、**持续漂移死区门控方向性重力因子**，以及**分段局部平面与圆管截面结构化先验因子**。

---

## 核心特性

1. **双前端地图后端抽象（`mapping/map_backend`）**
   - **`ikdtree`（默认通用模式）**：继承 FAST-LIO2 增量 k-d 树，在野外非结构化植被、起伏地形及大曲率光滑管壁等场景下具备最佳泛化鲁棒性。
   - **`voxel_map`（VoxelMap++ 概率体素平面图）**：基于自适应多层级八叉树体素与概率平面协方差融合，与全局 $\mu$ 联动进行退化冻结与协方差膨胀；在室内走廊、建筑楼层与规整隧道中可显著降低 CPU 与峰值内存占用并提升点云建图锐度。
2. **全局 $\mu$-统一可观性监督（Frontend & Backend）**
   - 前端计算 LiDAR 测量信息相对先验信息的广义特征值信息增益比 $\mu \in \mathbb{R}^6$，通过 `mu_ieskf_decouple_en` 在退化子空间收紧偏置先验，抑制退化轴偏置泄漏而不畸变正常方向。
   - 后端将同一 $\mu$ 谱贯通至 **动态关键帧门控**（`use_mu_dynamic_keyframe`）、**各向异性 6×6 里程计协方差耦合**（`enable_mu_coupled_covariance`）、**方向性重力准入** 与 **结构先验门控**。
3. **连续一致性仲裁重力因子 + 分块回环协方差**
   - 在 `enable_prior_arbitration` 下采用带多帧确认与迟滞锁存的连续 Smoothstep 信息量仲裁（`gravity_arb_deadzone_lo_deg` / `gravity_arb_deadzone_hi_deg`），正常低误差区间严格拦截单帧动态尖峰并保留局部 $\mu$ 截断保护；确认持续姿态漂移后平滑过渡至基础先验权重，抑制长走廊纵向弯曲漂移。
   - 异步 `small_gicp` 回环配准采用旋转/平移解耦分块 Hessian 协方差与 Cauchy 鲁棒核，并对 GTSAM TBB 调度序列化与原子回滚保护，防止高频回环下出现欠定线性系统崩溃。
4. **$\mu$-门控与跨帧重力不变性校准的分段结构先验（`OrientedPlane3Factor` & `CylinderSectionFactor`）**
   - 按轨迹弧长分段提取并追踪局部大跨度墙面/地面平面地标与圆管截面轴线地标，在平面侧引入零曼哈顿假设的跨帧重力夹角不变性 $\Delta\theta_g$ 校准（`enable_plane_gravity_invariance`，不假设 $0^\circ/90^\circ$，仅在弯曲/失配超出物理包络时放松法向约束）与原生 GTSAM 3-DoF `DCS(plane_dcs_c)` 鲁棒核，压制隧道与走廊长期姿态漂移而不误伤真实斜墙/斜坡。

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
| `pgo_backend`（里程计/重力/回环） | `enable_mu_coupled_covariance`, `enable_gravity_factors`, `enable_prior_arbitration`, `gravity_arb_deadzone_lo_deg`, `gravity_arb_deadzone_hi_deg`, `gravity_drift_confirm_frames`, `enable_loop_factors`, `enable_mu_loop_covariance`, `loop_rot_sigma_max` | 耦合里程计噪声、持续漂移连续 Smoothstep 重力仲裁门控与分块协方差 `small_gicp` 回环 |
| `pgo_backend`（结构先验） | `enable_plane_priors`, `plane_mu_thresh`, `plane_mu_hard_cutoff`, `plane_dcs_c`, `enable_plane_gravity_invariance`, `enable_cylinder_priors`, `cylinder_mu_thresh`, `cylinder_mu_hard_cutoff` | 分段局部平面（DCS 鲁棒核 + 跨帧 $\Delta\theta_g$ 校准）与圆管截面先验开关及 $\mu$ 门控区间 |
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

## 版本演进（`master` 里程碑）

- **`0.0.1` – `0.0.4`**：实现前端特征值分解与退化量化分析、代码结构重构与风格规整
- **`0.1.0` – `0.1.2`**：引入动态噪声、调试诊断及 Hesai XT-32 雷达支持
- **`0.2.1`**：完善动态关键帧、多会话恢复框架、PGO 点云导出与统一彩色日志
- **`0.3.0` – `0.3.1`**：建立全局 $\mu$-统一可观性监督、方向性 $\mu$ 重力门控、Hessian 回环协方差、前端 `hShareModel` 优化与 GTSAM TBB 序列化防崩溃
- **`0.4.0`**：新增 $\mu$-门控分段局部平面与圆管截面结构先验因子、锚点局部平面与 PGO 原子回滚保护
- **`0.4.1`**：抽象前端地图后端并实现 VoxelMap++ 概率体素平面图；新增持续姿态漂移重力死区门控与分块回环旋转协方差，修复长走廊弯曲漂移
- **`0.5.0`**：全面精简与统一全部 9 份传感器 YAML 配置（移除冗余/废弃参数与硬编码路径）、剥离非主功能测试/离线脚本，整理发布文档并构建完整里程碑主分支
- **`v0.5.1`**：实现竞争先验双侧仲裁（S8 v2）：平面侧引入零曼哈顿假设的跨帧重力夹角不变性 $\Delta\theta_g$ 与原生 GTSAM 3-DoF DCS 降权，重力侧引入带确认与迟滞锁存的连续 Smoothstep 信息量仲裁

---

## 致谢

本项目基于以下优秀开源工作进行二次开发与融合：
- [FAST-LIO2](https://github.com/hku-mars/FAST_LIO) (HKU MaRS Lab)
- [GTSAM](https://github.com/borglab/gtsam)
- [small_gicp](https://github.com/koide3/small_gicp)
- [VoxelMap / VoxelMap++](https://github.com/hku-mars/VoxelMap) 概率体素平面地图建模思想
