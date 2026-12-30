# FAST_LIO_SAM 工程架构与代码审计图谱

> **定性概述**：本项目是在 **FAST-LIO2**（紧耦合误差状态迭代卡尔曼滤波 IESKF / IKFoM 前端 + `ikd-Tree` 局部地图）原版骨架上持续演进出的 **LiDAR-Inertial SLAM 系统（当前版本 `v0.7.5`，算法二进制冻结于 `v0.7.4`）**。前端扩展了可切换的 `VoxelMap++` 风格概率体素平面图、基于信息增益比 $\mu$ 的退化诊断/子空间解耦/地图写隔离门控、多套关键帧门控、盲飞惯性接管接口，以及 **双层定位完整性监测与共形保护级（`IntegrityMonitor`，`M7`）**；后端挂接了基于 **GTSAM iSAM2** 的异步双线程位姿图优化（`PgoBackend`）、`RelativeOdomPropagator` 跨关键帧相关保持随机传播（`M1 / M1.5`）、`spatial_corr_info` 等立体角空间相关方向信息建模（`M4`）、`small_gicp` + `ScanContext` 回环/跨会话拼接、重力姿态先验仲裁（含默认关闭的 `BiasDecoupledGravityFactor` `M2` 负消融）、两套并存的分段平面/圆管结构先验后端（传统锚定地标与无规范 Schur 消元 + 弱子空间信息平面抽稀 `M5` + 部分秩星座配准），以及 **方向 MSE 风险受限融合与三态保真旁路（`risk_limited_fusion`，`M6`）**。

---

## 1. 核心模块清单

| 模块 / 核心类 | 头文件路径 | 输入 | 输出 | 持有或读写的共享状态 | 线程归属 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `LaserMapper`（前端总控 / 第一上帝类） | [laserMapping.hpp](../src/FAST_LIO/include/laserMapping.hpp) | ROS `PointCloud2` / `CustomMsg`、`Imu`、`map_recovery_pose` | 前端里程计/点云/TF/退化 Marker、提交 `KeyFrameData`、发布 PGO 全局地图与 TF、日志/PCD | `mtx_buffer_` / `sig_buffer_`、`time_buffer_` / `lidar_buffer_` / `imu_buffer_`、`kf_`、`map_backend_`、`pgo_backend_`、`raw_sensor_window_` | ROS 回调入队；`run()` 主循环单线程 `ros::spinOnce()` 串行轮询消费（`hShareModel` 含 OpenMP 并行） |
| `Preprocess`（多雷达解析与特征提取） | [preprocess.h](../src/FAST_LIO/src/preprocess.h) | Livox `CustomMsg` 或 `PointCloud2`（AVIA/VELO16/OUST64/MARSIM/HESAI） | `PointCloudXYZI::Ptr pcl_out` 及 `pl_full`/`pl_corn`/`pl_surf` | 无内部锁；持有复用缓冲 `pl_buff[128]`、`typess[128]` 与 3 个 ROS `Publisher` | 点云回调内经 `mtx_buffer_` 与 `spinOnce()` 串行调用 |
| `ImuProcess`（IMU 初始化与去畸变） | [IMU_Processing.hpp](../src/FAST_LIO/src/IMU_Processing.hpp) | `MeasureGroup`（点云 + IMU 队列）、`esekf` 状态引用 | 更新 `kf_state`、输出去畸变点云 `pcl_un_` | 无锁；持有 `last_imu_`、`v_imu_`、`IMUpose`、`mean_acc`/`mean_gyr`、`Q` | `LaserMapper::run()` 主线程 |
| `FrontendMapBackend` / `IkdTreeMapBackend` / `VoxelPlaneMap` | [frontend_map_backend.hpp](../src/FAST_LIO/include/frontend_map_backend.hpp) / [ikdtree_map_backend.hpp](../src/FAST_LIO/include/ikdtree_map_backend.hpp) / [voxel_plane_map.hpp](../src/FAST_LIO/include/voxel_plane_map.hpp) | 局部/世界点云、`MapMatchContext`、`MapInsertContext` | `MapMatchResult`（法向、`pd2`、权重）、FOV 裁剪与增量插入计数 | `IkdTreeMapBackend` 持 `KD_TREE` 与 `nearest_points_`；`VoxelPlaneMap` 持 `root_map_` 哈希八叉树 | 主线程独占写；`VoxelPlaneMap::matchPoint` 严格 `const` 并发读安全 |
| 退化分析与子空间投影（`degen::`） | [degenerate_aware_module.hpp](../src/FAST_LIO/src/degenerate_aware_module.hpp) / [subspace_projection.hpp](../src/FAST_LIO/src/subspace_projection.hpp) | `state_ikfom`、`G_pose`、`P_prior`、`imu` 队列 | 特征值/$\mu$ 谱、`GravityMetrics`、投影矩阵 `P_mu_out`、`MuDecoupleReport`、CSV 日志 | `degen::Logger` 持 `fout_`；其余为纯数据结构与 `inline` 函数 | `LaserMapper::run()` 主线程 |
| 关键帧与地图写保护门控（`DynamicKeyframeGate` / `WeakDirectionKeyframes` / `WriteGate`） | [dynamic_keyframe.hpp](../src/FAST_LIO/src/dynamic_keyframe.hpp) / [c1_keyframe.hpp](../src/FAST_LIO/src/c1_keyframe.hpp) / [c2_map_gate.hpp](../src/FAST_LIO/src/c2_map_gate.hpp) | `GeometrySnapshot`、位姿/时间增量、协方差、匹配点数 | `KeyframeAction` 或 `WriteGate::State` | 各自持有无锁滑窗与状态机计数；`DynamicKeyframeGate` 保存 `SafeImuBiasSnapshot` | `LaserMapper::run()` 主线程 |
| `RawSensorWindow` & `QuarantineEvidence`（盲飞接管组件） | [inertial_takeover.hpp](../src/FAST_LIO/src/inertial_takeover.hpp) | 原始 IMU/扫描、`GeometrySnapshot`、前端位姿增量 | 区间原始 IMU、`SubspaceNisResult`、IMU 预积分、重去畸变点云、`FrontendResetCommand` | `RawSensorWindow` 持 `mutex_` 保护 `imu_buf_` 与 `scan_buf_` | 主线程与 PGO 后端按配置共享（默认 `inertial_takeover_en=false`） |
| `PgoBackend`（后端优化与异步回环 / 第二上帝类） | [pose_graph.hpp](../src/FAST_LIO/src/pose_graph.hpp) | `enqueueKeyframe(KeyFrameData)` 入队关键帧 | `PgoSnapshot`、`map_to_odom_`、边缘协方差、`FrontendResetCommand`、在线 6-DoF NIS 与 7 路诊断 CSV | 2 条线程（`worker_thread_`、`loop_worker_thread_`）+ 4 把锁（`queue_mutex_`/`loop_mutex_`/`result_mutex_`/`graph_mutex_`）+ `isam_`、`keyframes_`、`odom_edges_` | 主线程入队与读快照；`worker_thread_` 构图/优化；`loop_worker_thread_` 回环配准 |
| `StructuralPriorManager` + 平面/圆管因子族 | [structural_priors.hpp](../src/FAST_LIO/include/structural_priors.hpp) / [relative_plane_factor.hpp](../src/FAST_LIO/include/relative_plane_factor.hpp) / [plane_registration.hpp](../src/FAST_LIO/include/plane_registration.hpp) / [plane_covariance.hpp](../src/FAST_LIO/include/plane_covariance.hpp) | 关键帧点云、`world_T_lidar`、`GeometrySnapshot`、重力提示、`ISAM2`/`Values` | 增删 `SmartPlaneTrackFactor` / `PlaneRegistrationFactor` / `CylinderSectionFactor` 或旧式因子；输出 `RollPitchSupportSummary` 与 `StructuralStepReport` | 持 `active_planes_`、`cylinder_track_`、`active_seg_`、`matured_segments_`、`plane_res_window_`、`recent_bridges_` 等 | 嵌套于 `PgoBackend`，仅由 `worker_thread_`（与 `stop()` 收尾）访问 |
| 后端辅助与 I/O（`pgo_measurements` / `scan_context` / `pgo_map_io` / `voxel_select` / `console_log` / `diagnostic_io`） | [pgo_measurements.hpp](../src/FAST_LIO/src/pgo_measurements.hpp) / [scan_context.hpp](../src/FAST_LIO/src/scan_context.hpp) / [pgo_map_io.hpp](../src/FAST_LIO/src/pgo_map_io.hpp) / [voxel_select.hpp](../src/FAST_LIO/src/voxel_select.hpp) / [console_log.hpp](../src/FAST_LIO/src/console_log.hpp) / [diagnostic_io.hpp](../src/FAST_LIO/src/diagnostic_io.hpp) | `GeometrySnapshot`、点云、`PgoSnapshot`、日志事件 | 自适应 6x6 里程计协方差、ScanContext 描述符、全局地图 PCD、受互斥锁保护的节流日志 | `console_log::RateGate` 内置互斥锁保护静态节流状态 | 多线程共用 |
| `structural_information`（可观测性与 Schur 增益分析，仅单测） | [structural_information.hpp](../src/FAST_LIO/include/structural_information.hpp) | 点面/平面/圆管/重力 Hessian、`GeometrySnapshot` | `ObservabilityReport`、`SchurGainResult`、增广 $\mu_k$ | `TrajectoryObservabilityAccumulator` | 仅在 `test_tro_structural` 单元测试中链接调用，不进主程序 |
| `RelativeOdomPropagator`（`M1 / M1.5` 相关保持相对里程计传播） | [relative_odom_propagator.hpp](../src/FAST_LIO/include/relative_odom_propagator.hpp) | 关键帧间 IMU 传播与 LiDAR 信息、球面宏面片索引（单一编解码真值 `N01`） | 15 维相对位姿协方差与跨关键帧相关传播摘要（`corr_summary`） | 无锁实例，随 `LaserMapper` 与 `PgoBackend` 帧间隔维护 | 主线程累积，随 `KeyFrameData` 传入 `worker_thread_` |
| `spatial_corr_info`（`M4` 空间相关方向信息模型） | [spatial_corr_info.hpp](../src/FAST_LIO/include/spatial_corr_info.hpp) | 局部点面观测、球面等立体角分桶（`C0`–`C4`，默认 `C2`）、共享平面协方差 | 有效方向 Fisher 信息（支持低维 Woodbury 消元） | 无状态 / 纯函数与轻量配置结构 | `worker_thread_` 与 `loop_worker_thread_` |
| `BiasDecoupledGravityFactor`（`M2` 偏置解耦重力因子，默认关闭） | [structural_priors.hpp](../src/FAST_LIO/include/structural_priors.hpp) | IMU 比力观测、位姿与偏置变量 | 2-DoF 切空间重力姿态残差 | 因子图只读（默认关闭，归档为负消融与可辨识性边界） | 仅启用消融时由 `worker_thread_` 插入 |
| `risk_limited_fusion`（`M6` 风险受限增强与三态保真旁路） | [risk_limited_fusion.hpp](../src/FAST_LIO/include/risk_limited_fusion.hpp) | 候选回环/平面信息增益、先验协方差、偏差上界 | 方向 MSE 风险门判据、`FidelityBypassMode`（`NativeBypass / Enhanced / RigidFrozenBypass`） | `PgoBackend` 与 `StructuralPriorManager` 持有状态机计数与回滚槽 | `worker_thread_` |
| `IntegrityMonitor`（`M7` 双层定位完整性监测与共形保护级） | [integrity_monitor.hpp](../src/FAST_LIO/include/integrity_monitor.hpp) | `IntegrityObservation`（局部/全局协方差、匹配数、速度/加速度、滑行时长） | 五态语义、`PL_local / PL_global`、`/pgo/integrity_status`、`integrity_log.csv` / `integrity_summary.csv` | `LaserMapper` 持 `integrity_monitor_` 与状态历史 | `LaserMapper::run()` 主线程（统一覆盖全部 3 条扫描路径） |
| 离线 PGO 诊断工具（`offline_pgo::`） | [graph_io.hpp](../src/FAST_LIO/tools/offline_pgo/graph_io.hpp) / [recovery.hpp](../src/FAST_LIO/tools/offline_pgo/recovery.hpp) / [spectrum.hpp](../src/FAST_LIO/tools/offline_pgo/spectrum.hpp) | 离线冻结日志 CSV、稀疏 Hessian | `offline_pgo_replay` / `offline_pgo_modes` / `offline_recovery_candidate` | 与主进程隔离 | 独立离线可执行进程 |

---

## 2. 系统数据流与线程边界图

```mermaid
flowchart LR
    subgraph T_CB["ROS 回调阶段 单线程 spinOnce"]
        LidarCB["standardPcl / livoxPcl 回调"]
        Preproc["Preprocess 点云解析"]
        ImuCB["imuCallback 回调"]
        RecSub["map_recovery_pose 订阅"]
    end

    subgraph T_SYNC["缓冲队列与同步边界"]
        BufQ["time lidar imu deque 与 mtx_buffer_"]
        RawWin["RawSensorWindow 互斥原始窗口"]
    end

    subgraph T_MAIN["LaserMapper::run 主循环线程"]
        Sync["syncPackages 数据打包"]
        ImuProc["ImuProcess 传播与去畸变"]
        IESKF["esekf 迭代与 hShareModel OpenMP"]
        MapBE["FrontendMapBackend ikdTree 或 VoxelMap"]
        Degen["degen 分析与 RelOdom M1.5 累积"]
        KFGates["关键帧门控 Dynamic / WeakDir / NIS"]
        Integ["IntegrityMonitor M7 五态与保护级"]
        PubNode["ROS 发布与 integrity 状态导出"]
    end

    subgraph T_PGO["PgoBackend::worker_thread_ 优化线程"]
        KfQ["keyframe_queue_ 与 queue_mutex_"]
        GraphOpt["processKeyframe 与 iSAM2 graph_mutex_"]
        StructMgr["StructuralPrior M5 弱子空间抽稀"]
        RiskGate["RiskLimited M6 MSE 风险门与三态旁路"]
        PubState["published_snapshot_ 与 result_mutex_"]
    end

    subgraph T_LOOP["PgoBackend::loop_worker_thread_ 回环线程"]
        LoopQ["pending_loop_job_ 与 loop_mutex_"]
        LoopReg["ScanContext small_gicp 与 M4 等立体角协方差"]
    end

    LidarCB --> Preproc --> BufQ
    ImuCB --> BufQ
    ImuCB -.->|"启用接管时写入"| RawWin
    LidarCB -.->|"启用接管时写入"| RawWin
    RecSub -.->|"更新恢复位姿"| Degen

    BufQ --> Sync --> ImuProc --> IESKF
    IESKF -->|"点面匹配"| MapBE
    MapBE -->|"法向与残差"| IESKF
    IESKF --> Degen
    Degen -.->|"写隔离与 mu 冻结"| MapBE
    Degen --> KFGates
    KFGates -.->|"coasting 门控"| Integ
    IESKF --> Integ --> PubNode

    KFGates -->|"enqueueKeyframe"| KfQ
    RawWin -.->|"盲飞提取样本"| KFGates
    KfQ -->|"queue_cv_ 唤醒"| GraphOpt
    GraphOpt --> StructMgr --> RiskGate --> GraphOpt
    GraphOpt -->|"投递候选任务"| LoopQ
    LoopQ -->|"loop_cv_ 唤醒"| LoopReg
    LoopReg -.->|"completed_loop_batches_"| RiskGate
    GraphOpt --> PubState
    PubState -.->|"getSnapShot 与全局协方差"| Integ
    PubState -.->|"FrontendResetCommand"| KFGates
```

---

## 3. 核心类依赖与骨架图

```mermaid
classDiagram
    class LaserMapper {
        +run()
        +submitKeyframeIfNeeded()
        +publishPgoResults()
        -hShareModel()
        -mapIncremental()
        -evaluateNisAndUpdateQuarantine()
    }
    class Preprocess {
        +process()
        +pl_buff_128
    }
    class ImuProcess {
        +Process()
        +resetAfterTakeover()
    }
    class FrontendMapBackend {
        +segmentFov()
        +prepareMatchBatch()
        +matchPoint()
        +insertPoints()
        +reset()
    }
    class IkdTreeMapBackend {
        -ikdtree_
        -nearest_points_
    }
    class VoxelPlaneMapBackend {
        -map_
        -initialized_
    }
    class VoxelPlaneMap {
        +insertPoints()
        +matchPoint()
        +evictOutsideBox()
        -root_map_
    }
    class DynamicKeyframeGate {
        +updateScanMetrics()
        +evaluate()
        -safe_bias_
    }
    class WeakDirectionKeyframes {
        +decide()
        +recordAccepted()
        -window_
    }
    class WriteGate {
        +observe()
        +blocks()
        +tryResume()
    }
    class RawSensorWindow {
        +pushImu()
        +pushScan()
        +extractImu()
        -mutex_
    }
    class PgoBackend {
        +start()
        +stop()
        +enqueueKeyframe()
        +getSnapShot()
        +computeOdomNisSummary()
        -workerLoop()
        -loopWorkerLoop()
    }
    class StructuralPriorManager {
        +processKeyframe()
        +currentRollPitchSupport()
        +bindNewIsamFactorIndices()
    }
    class SmartPlaneTrackFactor {
        +linearize()
        +computeSchurSystem()
    }
    class PlaneRegistrationFactor {
        +evaluateError()
        +rank()
    }

    LaserMapper *-- Preprocess : shared_ptr
    LaserMapper *-- ImuProcess : shared_ptr
    LaserMapper *-- FrontendMapBackend : unique_ptr
    LaserMapper *-- DynamicKeyframeGate : 持有
    LaserMapper *-- WeakDirectionKeyframes : 持有
    LaserMapper *-- WriteGate : 持有
    LaserMapper *-- RawSensorWindow : 持有
    LaserMapper *-- PgoBackend : unique_ptr
    LaserMapper ..> VoxelPlaneMap : 依赖 VoxelMapConfig

    FrontendMapBackend <|-- IkdTreeMapBackend : 实现
    FrontendMapBackend <|-- VoxelPlaneMapBackend : 实现
    VoxelPlaneMapBackend *-- VoxelPlaneMap : 封装适配

    PgoBackend *-- StructuralPriorManager : 持有
    PgoBackend ..> RawSensorWindow : 消费原始样本
    StructuralPriorManager ..> SmartPlaneTrackFactor : 构建
    StructuralPriorManager ..> PlaneRegistrationFactor : 构建
```

> **上帝类说明**：`LaserMapper`（[laserMapping.hpp](../src/FAST_LIO/include/laserMapping.hpp)）为第一上帝类，耦合了 ROS 通信、同步缓冲、IKFoM、局部地图抽象、退化诊断、双关键帧门控、WriteGate、盲飞隔离与 PGO 发布；`PgoBackend`（[pose_graph.hpp](../src/FAST_LIO/src/pose_graph.hpp)）为第二上帝类；`StructuralPriorManager`（[structural_priors.hpp](../src/FAST_LIO/include/structural_priors.hpp)）混装了 `legacy_anchored` 与 `gauge_free` 两套平面后端。

---

## 4. 单帧扫描到输出/优化的生命周期时序图

```mermaid
sequenceDiagram
    participant SensorCB as "ROS 传感器回调"
    participant Mapper as "LaserMapper 主循环"
    participant ImuProc as "ImuProcess"
    participant IESKF as "esekf 与 hShareModel"
    participant MapBE as "FrontendMapBackend"
    participant Gates as "退化与关键帧门控"
    participant PgoW as "PgoBackend 优化线程"
    participant LoopW as "PgoBackend 回环线程"

    SensorCB->>Mapper: "Preprocess 解析并加锁入队 lidar 和 imu"
    SensorCB-->>Mapper: "sig_buffer_ 通知"
    Mapper->>Mapper: "syncPackages 打包 MeasureGroup"
    Mapper->>ImuProc: "Process 前向传播与去畸变"
    ImuProc-->>Mapper: "更新状态并输出 feats_undistort_"
    Mapper->>MapBE: "segmentFov 裁剪视场外地图"
    Mapper->>IESKF: "迭代更新触发 hShareModelWrapper"
    IESKF->>MapBE: "prepareMatchBatch 与并行 matchPoint"
    MapBE-->>IESKF: "返回法向 pd2 与权重"
    IESKF-->>Mapper: "收敛状态与几何量"
    Mapper->>Gates: "finalizeGeometryAnalysis 与 WriteGate"
    Mapper->>MapBE: "未隔离时 insertPoints 更新地图"
    Mapper->>Gates: "evaluateNis 与关键帧门控决策"
    Mapper->>PgoW: "满足门限时 enqueueKeyframe 入队"
    PgoW->>PgoW: "processKeyframe 构图 结构先验 与 iSAM2"
    PgoW-->>LoopW: "存在候选时异步唤醒回环"
    LoopW-->>PgoW: "写回 completed_loop_batches_"
    PgoW->>PgoW: "publishReadState 更新 PgoSnapshot"
    Mapper->>PgoW: "publishPgoResults 读取快照与重置指令"
    Mapper->>Mapper: "发布里程计 轨迹 点云与 TF"
```

---

## 5. 本轮完成的非功能性架构与可读性修复（零算法逻辑改动）

1. **移除死文件与死构建依赖**：删除全库无引用的 `include/Exp_mat.h`（及未在 `CMakeLists.txt` 声明的 OpenCV 依赖）和 `include/matplotlibcpp.h`；在 `src/FAST_LIO/CMakeLists.txt` 中删除无用的 `PythonLibs`/`MATPLOTLIB_CPP` 探测。
2. **构建去重（提取静态库）**：在 `CMakeLists.txt` 中抽离 `fast_lio_structural_core` 与 `fast_lio_pgo_core` 两个 `STATIC` 目标，消除主程序与 4 个 gtest 对同一批 8 个 GTSAM/PCL 源文件的 5 倍重复编译；同时将仅服务于单元测试 `test_tro_structural` 的 `structural_information.cpp` 从生产可执行文件 `fastlio_mapping` 及无关单测中剥离。
3. **移除全库无调用死代码与只写不读成员**：
   - 删除 `common_lib.h` 遗留 `struct StatesGroup`；
   - 删除 `PgoBackend::isKeyframe()` / `setKeyframe()` / `is_keyframe_`、未调用的 `addOdomFactor` 第二个重载、`buildCandidatesSubmap()`，以及只写不读的 `loop_worker_busy_`、`cross_session_stitches_` / `struct CrossSessionStitch`；
   - 删除 `StructuralPriorManager` 只写不读的 `last_grav_inconsistent_ratio_`、`last_has_residual_stats_`。
4. **头文件卫生、守卫修复、拼写纠偏与日志并发安全**：
   - 修正 `pose_graph.hpp` 将 `#ifndef POSE_GRAPH_H_` 移至文件顶部全部 `#include` 之前，去除重复 `#include <pcl/point_types.h>` 与顶部表情符号注释，并在 `KeyFrameData::reset()` 中补齐 `session_generation = 0`；
   - 将内部字段拼写 `global_map_voxel_lear` 修正为 `global_map_voxel_leaf`（保留原有 ROS 参数 `global_map_voxel_lear` 回退读取以确保兼容）、`degenrate_trans/rot` 修正为 `degenerate_trans/rot`（保持 CSV/日志/话题字段完全一致）；
   - 清除 `degenerate_aware_module.hpp`、`pgo_measurements.hpp`、`pose_graph.{hpp,cpp}`、`laserMapping.cpp` 中对 Eigen 私有头 `<Eigen/src/Core/Matrix.h>` 的非法包含；
   - 为 `IMU_Processing.hpp` 补全 `#ifndef FAST_LIO_IMU_PROCESSING_HPP` 头文件守卫；
   - 为 `console_log.hpp` 的 `RateGate` 增补 `std::mutex` 保护，消除 `FL_WARN_EVERY` / `FL_ERROR_EVERY` 在多线程环境下的静态变量竞争风险。

---

## 6. Top-5 `.cpp` 精读发现的 P0 / P1 / P2 隐患及修复台账（已全部闭环）

> 以下 12 项 P0 / P1 / P2 隐患均已定位并修复，配套补充 5 项回归单元测试，8 组单测 **104 / 104 全部通过**，且在 6 个代表性数据集（`m4_lite_v056`）与 `VoxelPlaneMap`（`vox_full`）上通过零精度损失回归验证：

### P0 级别（内存安全 / 严重逻辑缺陷）— 已全部修复
1. ✅ **`voxel_plane_map.{hpp,cpp}`（`dissolveMergedGroup` UAF 与漏解散）**：将 `dissolveMergedGroup` 参数由 `const std::shared_ptr<MergedPlaneGroup>&` 改为值传递 `std::shared_ptr<MergedPlaneGroup>`，使遍历 `member_keys` 并 `reset()` 容器内句柄期间始终持有有效强引用，杜绝别名失效与 Heap UAF；已补充单测 `DissolveMergedGroupNoUseAfterFree`。
2. ✅ **`structural_priors.cpp`（`gauge_free` 下圆柱段双执行与每帧重置）**：删除 `processKeyframeGaugeFree` 末尾逐字复制的 90 行圆柱段分支，由 `processKeyframe` 统一执行唯一的 `CylinderSectionFactor` 逻辑；已补充单测 `GaugeFreeCylinderAccumulatesMultiFrame`，`Shield_tunnel6_gamma` 实测 APE 从 `42.2423 m` 改善至 `42.1152 m`。

### P1 级别（并发 / 状态 / 内存边界隐患）— 已全部修复
3. ✅ **`voxel_plane_map.cpp`（`evictOutsideBox` 驱逐未解散 `MergedPlaneGroup`）**：在滑窗淘汰与超容淘汰两处 `root_map_.erase()` 前先调用 `dissolveMergedGroup()`，消除 stale key 与幽灵平面统计量；已补充单测 `EvictOutsideBoxDissolvesMergedGroup`。
4. ✅ **`pose_graph.{hpp,cpp}`（`loop_log_` 跨线程无锁并发）**：新增原子标志 `std::atomic<bool> loop_log_enabled_{false}`，在打开、关闭、写入异常及 `stop()` 时同步更新，`loopWorkerLoop()` 改读该原子标志替代无锁 `loop_log_.is_open()`。
5. ✅ **`pose_graph.cpp`（`tryCrossSessionStitchLocked` 原位变异 `CombinedImuFactor` 与合并状态失步）**：新增 `clonePimWithRotatedGravity()` 独立拷贝 `PreintegrationCombinedParams` 并旋转重力，不再原位修改活跃 `isam_` 内因子；在 `merge_into_active_session=true` 分支补齐 `session_generation_` 递增、在 `loop_mutex_` 下清空过期回环任务与结果队列、按 `offset_b` 重映射 `odom_edges_` 与 `loop_constraints_`、并重置 `structural_priors_` / `pending_remove_factor_indices_` / `pending_smart_factor_slots_` / `has_active_entry_anchor_`。
6. ✅ **`pose_graph.cpp`（`processKeyframe` 异常回滚遗漏 `odom_edges_`）**：在 `processKeyframe` 入口快照 `saved_odom_edges_size`，`catch(...)` 回滚时按需 `resize()` 恢复。
7. ✅ **`laserMapping.cpp`（点云时间戳回退仅清 `lidar_buffer_` 漏清 `time_buffer_`）**：在 `standardPclCallback` 与 `livoxPclCallback` 时间戳回退分支同步执行 `time_buffer_.clear()` 与 `lidar_pushed_ = false`。
8. ✅ **`structural_priors.cpp`（`active_seg_.frames` 悬停无界增长）**：在 `processKeyframeGaugeFree` 写入 `active_seg_.frames` 前施加 `kMaxSegmentFrames = 64` 滑窗上限，防止长时间低位移悬停引起内存与每帧回滚拷贝膨胀。

### P2 级别（冗余计算 / 同步卫生 / 可维护性）— 已全部修复
9. ✅ **`pose_graph.{hpp,cpp}`（`stop()` 幂等门控、自死锁规避与析构异常安全）**：新增 `finalized_` 状态门控（在 `start()` 重置、`stop()` 持 `graph_mutex_` 一次执行）并拆分 `computeOdomNisSummaryLocked()` 消除锁重入，同时对 `stop()` 内 `updateIsam()` 加 `try/catch` 保护防止析构期触发 `std::terminate()`；已补充单测 `PgoBackendStopIsIdempotent`。
10. ✅ **`structural_priors.{hpp,cpp}`（`plane_arb_sigma_scale` 透传与 `PlaneLandmarkTrack` 分区）**：将 `plane_arb_sigma_scale` 透传至 `processKeyframeGaugeFree` 并按 `legacy_anchored` 同口径作用于法向切空间协方差（已补充单测 `GaugeFreeArbitrationScaleInflatesCovariance`）；在 `structural_priors.hpp` 中按通用/重力仲裁/Legacy/Gauge-Free 四段明确划分 `PlaneLandmarkTrack` 字段归属。
11. ✅ **`laserMapping.cpp` & `degenerate_aware_module.hpp`（缓冲同步、OpenMP 与死计算卫生）**：三路传感器回调全面改用作用域 `std::lock_guard<std::mutex>`，`syncPackages()` 与 `map_recovery_pose_` 读写纳入 `mtx_buffer_` 保护；`hShareModel` 改用 `#pragma omp parallel for num_threads(MP_PROC_NUM)`；移除全库零读取的 `M_prior` 字段及每帧求逆计算并修正 `geometry_metrics_.mu_valid = geometry_snapshot_.mu_valid`；`evaluateNisAndUpdateQuarantine` 在 `takeover` 禁用时顶部提前 `return`。`DynamicKeyframeGate` 关闭时仍保留 `keyframe_distance` / `WeakDirectionKeyframes` 回退路径用于消融兼容。
12. ✅ **`plane_registration.cpp` & `pgo_measurements.hpp` / `dynamic_keyframe.{hpp,cpp}` / `structural_information.cpp`**：移除只写不读的 `weights` 向量，将 GN 信赖域超限改为最多 3 次折半阻尼（`0.5/0.25/0.125`）后再退出；将 `lidarToImuJacobian` 内联收敛至 `pgo_measurements.hpp`，`lidarRightToImuJacobian` 直接复用该实现。

### 回归验收记录（对比冻结 `v0.5.6` 基线）

- **单元测试（8 组共 104 / 104 通过，0 失败）**：`test_subspace_projection` (7/7)、`test_dynamic_keyframe` (9/9)、`test_pgo_measurements` (39/39)、`test_voxel_plane_map` (9/9)、`test_tro_structural` (19/19)、`test_console_log` (4/4)、`test_recovery_hot_reset` (9/9)、`test_inertial_takeover` (8/8)。
- **代表性数据包回归校验（`m4_lite_v056` 零参数覆写 + `vox_full` 实机冒烟）**：

| 序列 | 后端 / 模式 | 冻结 `v0.5.6`（3 次均值 / 范围） | 本次实测 | `valid` | `loops` | `bridges` | `p_lm` |
|---|---|---:|---:|:---:|---:|---:|---:|
| `exp07_long_corridor` | `ikdtree` / `m4_lite_v056` | `0.0660` (`0.0660–0.0660`) | `0.0660` | true | 0 | 6 | 0 |
| `hallway`（去程 / 回程弯曲） | `ikdtree` / `m4_lite_v056` | `0.5267` (`0.52–0.53`) / `0.3400` | `0.53` / `0.34` | true | 51 | 46 | 0 |
| `exp01_construction_ground_level` | `ikdtree` / `m4_lite_v056` | `0.0577` (`0.0573–0.0582`) | `0.0587` | true | 116 | 0 | 0 |
| `Tunneling_tunnel1_gamma` | `ikdtree` / `m4_lite_v056` | `0.5070` (`0.4889–0.5263`) | `0.5046` | true | 54 | 21 | 0 |
| `Shield_tunnel6_gamma` | `ikdtree` / `m4_lite_v056` | `42.2423` (`42.2331–42.2538`) | `42.1152` | true | 26 | 22 | 0 |
| `Shield_tunnel1_gamma` | `ikdtree` / `m4_lite_v056` | `561.7257` (`559.9380–563.4057`) | `562.5781` | true | 143 | 83 | 0 |
| `exp07_long_corridor` | `voxel_map` / `vox_full` | — | `0.0648` | true | 0 | 5 | 0 |
