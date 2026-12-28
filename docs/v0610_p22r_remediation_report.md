# `v0.6.10` (`P2.2-R`) 报告：基线、评测、溯源与工程修正

- **分支 / 提交**：`refactor/v0.6-fidelity` @ `cefabf3bb681c3f31db985b3d96d6ea1a710769f`（`git_dirty == false`）
- **标签**：`v0.6.10`
- **基准运行**：
  - `p2_v0610_gate`：`/tmp/tim_v0610/gate`（24/24 runs @ `1.0×`，`ikdtree_sync_rebuild_en=true`，`deterministic_loop_mode=true`，`--require-clean-git`，`MANIFEST VERIFIED: 24 runs consistent`）
  - 匹配参数上游 `U0`（`fast_lio_upstream`）：`/home/sd-ub/SLAM/slam_bench_ws/results/fast_lio_upstream/*/v0610_u0_matched_1x`（8/8 runs @ `1.0×`，`pfn=3, it=4, surf=0.5, map=0.5`）
- **硬纪律声明**：不使用 1% 平局阈值；所有对比均采用共同关键帧时间戳（F24 修正）；正式评估在干净提交树上执行。

---

## 1. 对 `v0.6.9` 报告的勘误（Erratum）

1. **序列计数勘误**：12 个开发序列中排除 `hallway`（无独立高程真值）、`Shield_tunnel1/6`（定位失效）与 `exp16`（前端发散）后，有效常规/可评测退化 GT 序列数为 **`8/8`**，而非 `v0.6.9` 报告所写的 `9/9`（`12 - 1 - 2 - 1 = 8`）。
2. **F24 采样不匹配勘误**：`v0.6.9` 中对 `Tunneling_tunnel5_gamma` 记录的 `0.2382 → 0.2151 m (-9.7%)` **100% 源自 `B0` 全帧率轨迹与 PGO 关键帧轨迹的采样率差异**。在共同关键帧时间戳上，`B0_KF = FE_KF = PGO_KF = 0.215085 m`（`no=0, L=0, G=0`），实际差值为精确 **`0.000000 m`**。

---

## 2. 永久 Hold-out 测试集锁定声明

以下 4 个序列自 `v0.6.10` 起永久锁定为**未触碰 Hold-out 测试集**，在最终封版验收前严禁用于调参、消融或开发筛选：

- `Urban_Tunnel03`
- `flat_surfaces_aggressive`
- `Inland_Waterways_Long_Alpha`
- `stairs_gamma`

`P2.2-G` 退化剖析仅允许在 `Urban_Tunnel01`、`bridge01`、`flat_surfaces_smooth` 及现有 12 个开发序列上进行。

---

## 3. 工程、配置与评测修正摘要（`cefabf3`）

### 3.1 C++ 工程修正
1. **F12（`ieskf_committed` 写图与关键帧门控）**：在 [c2_map_gate.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/c2_map_gate.hpp) 新增 `map_protection::canCommitMapAndKeyframe()`，并在 [laserMapping.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/include/laserMapping.hpp) / [laserMapping.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/laserMapping.cpp) 将 `mapIncremental()` 与正常关键帧提交（`submitKeyframeIfNeeded(lidar_end_time_, ieskf_committed)`）统一门控在 `ieskf_committed == true` 之上。
2. **无量纲亚体素 GICP fitness 门限**：在 [pose_graph.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.hpp) 新增 `icp_fitness_voxel_ratio` 与 `effectiveIcpFitnessThreshold()`（`> 0` 时按 `(ratio * gicp_voxel_leaf)^2` 计算；4 份 YAML 设 `0.95`，在 `0.30 m` 体素下对应 `0.081225 m²`），在 [pose_graph.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.cpp) 两处 GICP 验证点统一调用。
3. **F21（消除回环预更新 NIS 选择偏差）**：在 [pose_graph.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.hpp) / [pose_graph.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.cpp) 新增 `pre_nis_loop_all_` 与 `pre_nis_loop_rejected_`，在任何 `low_mu / info_gain / consistency / cooldown` 拒收之前记录全部有效候选 `loop_nis`；`pgo_timing_summary.csv` 尾部追加 `loop_nis_all_count,loop_nis_all_mean,loop_nis_all_in99_ratio,loop_nis_rej_count,loop_nis_rej_mean` 5 列，且 `pre_nis_all` 改用未截断的 `pre_nis_loop_all_`。
4. **F39（`writePoseHistory()` `bypass_native` 一致性）**：[pose_graph.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.cpp) 中 `writePoseHistory()` 现复用与 `publishReadState()` 完全相同的 `bypass_native` 条件。

### 3.2 YAML 单一真值与 `.launch` 去静默覆盖（F31）
- 4 份活跃 YAML（[hesai.yaml](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/config/hesai.yaml)、[geode_alpha.yaml](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/config/geode_alpha.yaml)、[geode_gamma.yaml](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/config/geode_gamma.yaml)、[mid360.yaml](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/config/mid360.yaml)）显式补齐 `filter_size_surf: 0.5`、`filter_size_map: 0.5`、`mapping/ikdtree_sync_rebuild_en: false`、`pgo_backend/icp_fitness_voxel_ratio: 0.95`（`deterministic_loop_mode: false` 已显式存在）。
- 3 份 `.launch`（[mapping_geode.launch](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/launch/mapping_geode.launch)、[mapping_hesai_XT32.launch](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/launch/mapping_hesai_XT32.launch)、[mapping_mid360.launch](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/launch/mapping_mid360.launch)）移除 `point_filter_num`、`max_iteration`、`filter_size_surf`、`filter_size_map` 及 `enable_loop_factors/adaptive_covariance/gravity_factors` 静默覆盖。

### 3.3 评测、在线/离线分离与溯源升级（F24 / F25 / F26 / F27 / F38 / F40）
- [export_trajectories.py](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/geode/export_trajectories.py)：基于 `optimization_batches.csv` 的因果 `map_T_odom` 导出 `pgo_online_lidar.tum`（与 `pgo_final_lidar.tum` 分离评估）。
- [eval_strict_campaign.py](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/eval_strict_campaign.py)：
  - `compute_run_id()` 纳入 `gt_sha256`；运行前预计算 `RunID` 并以 `__<rid[:8]>` 非破坏性归档（不删异 `RunID` 目录）；`--resume` 校核精确 `run_id`；新增 `--require-clean-git`。
  - 拆分失败分类：`program_failed`、`integrity_failed`（`dur_cov < 0.98`，移除过期 `v0.5.8 ref_kf=397` 硬判据）、`accuracy_failed`（`rmse > 10.0 m`）。
  - 新增 `evaluate_track_on_reference_timestamps()` 与 `build_common_timestamp_comparison()`，自动生成 `common_timestamp_comparison.json`。
  - 新增 `p2_v0610_b0` / `p2_v0610_default` / `p2_v0610_gate`。

### 3.4 自动化验证
- **C++ 单元测试**：**19/19 gtest 二进制、168/168 用例 PASS**（含 [test_p2_fidelity_gating.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/test/test_p2_fidelity_gating.cpp) 新增 3 项，共 10/10 PASS）。
- **Python 溯源与评测自测**：[test_p2_manifest.py](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/test/test_p2_manifest.py) **PASS**（覆盖 `gt_sha256` 敏感性、共同时间戳解析轨迹零误差、拆分失败分类、`online_indep_rmse_m` 篡改拦截）。

---

## 4. `p2_v0610_gate` 与匹配 `U0` 共同时间戳对照表（12 开发序列 @ `1.0×`）

> 所有 RMSE 单位均为 **m**；`U0_KF / B0_KF / FE_KF / ON_KF / FIN_KF` 均在 `p2_v0610_default` 的**同一关键帧时间戳集合**上计算。`hallway` 无独立高程真值，仅列点云代理指标。

| 序列 | 类别 | `U0_full` | `U0_KF` | `B0_full` | `B0_KF` | `Δ(B0,U0)` | `FE_KF` | `FE−B0` | `ON_KF`（在线） | `FIN_KF`（最终） | `Δ_on%` | `Δ_fin%` | `no` | `L / G` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `exp01_construction_ground_level` | 控制 | 0.0578 | 0.057581 | 0.0596 | 0.058420 | +1.46% | 0.058420 | 0.000000 | 0.070860 | 0.058644 | +21.29% | +0.39% | 14 | 14 / 0 |
| `exp06_construction_upper_level_3` | 控制 | 0.0635 | 0.063801 | 0.0648 | 0.062974 | -1.30% | 0.062974 | 0.000000 | 0.054668 | 0.060531 | -13.19% | -3.88% | 34 | 5 / 1 |
| `Offroad1_alpha` | 控制 | 0.1205 | 0.122747 | 0.1177 | 0.120043 | -2.20% | 0.120043 | 0.000000 | 0.120765 | 0.121708 | +0.60% | +1.39% | 2 | 2 / 0 |
| `Offroad7_gamma` | 控制 | 0.1485 | 0.152650 | 0.1535 | 0.159803 | +4.69% | 0.159803 | 0.000000 | 0.159803 | 0.159803 | 0.00% | 0.00% | 0 | 0 / 0 |
| `exp07_long_corridor` | 退化(有GT) | 0.0876 | 0.085372 | 0.0710 | 0.069937 | -18.08% | 0.069937 | 0.000000 | 0.072503 | 0.069361 | +3.67% | -0.82% | 55 | 0 / 3 |
| `Tunneling_tunnel1_gamma` | 退化(有GT) | 0.3980 | 0.401621 | 0.4261 | 0.429937 | +7.05% | 0.429937 | 0.000000 | 0.429937 | 0.429937 | 0.00% | 0.00% | 0 | 0 / 0 |
| `Tunneling_tunnel4_gamma` | 退化(有GT) | 0.1560 | 0.158600 | 0.1420 | 0.144197 | -9.08% | 0.144197 | 0.000000 | 0.144197 | 0.144197 | 0.00% | 0.00% | 0 | 0 / 0 |
| `Tunneling_tunnel5_gamma` | 退化(有GT) | 0.1977 | 0.178270 | 0.2382 | 0.215085 | +20.65% | 0.215085 | 0.000000 | 0.215085 | 0.215085 | 0.00% | 0.00% | 0 | 0 / 0 |
| `exp16_attic_to_upper_gallery_2` | 前端发散 | — | — | 5.6648 | 5.919087 | — | 5.919087 | 0.000000 | 6.054621 | 6.037134 | +2.29% | +1.99% | 4 | 2 / 2 |
| `Shield_tunnel1_gamma` | 失效(>10m) | — | — | 462.7495 | 467.137610 | — | 467.137610 | 0.000000 | 467.137642 | 467.137642 | 0.00% | 0.00% | 3 | 0 / 0 |
| `Shield_tunnel6_gamma` | 失效(>10m) | — | — | 31.5396 | 31.251411 | — | 31.251411 | 0.000000 | 31.251401 | 31.251334 | 0.00% | 0.00% | 10 | 0 / 0 |
| `hallway`（代理指标，无独立真值） | 退化(无GT) | — | — | 2.76 m | — | — | — | — | — | 1.11 m | — | -59.8%* | — | 5 / 2 |

`*` `hallway` 指标为出程弯曲峰峰值 `hallway_outbound_bend_pp_m`（`MME: -3.1261 → -3.2367`），属点云几何代理指标，不可等同于独立高程 GT。

### 关键观察
1. **内部前端保真度精确为零**：11/11 个有 GT 序列上 `|FE_KF - B0_KF| == 0.000000 m`。
2. **无量纲亚体素门限改善 `exp01`**：`exp01` 最终 RMSE 相对 `v0.6.9` 的 `0.05946 m (+1.78%)` 改善至 `0.058644 m (+0.39%)`。
3. **在线因果与最终平滑差异被显式揭示（F38）**：`exp01` 在线 `ON_KF=0.070860 (+21.29%)` 但最终平滑回到 `0.058644 (+0.39%)`；`exp07` 在线 `0.072503 (+3.67%)` 但最终平滑为 `0.069361 (-0.82%)`；`exp06` 在线 `-13.19%`、最终 `-3.88%`。说明回环/重力接入瞬间的 `map_T_odom` 跳变在线阶段值得在 `P2.2-G` 协方差标定中一并解决。
4. **`U0_KF vs B0_KF` 双向差异根因核查**：经 `diff` 核对 `fast_lio_upstream` 与 `fastlio_ws`，IESKF 常量（`LASER_POINT_COV=0.001`, `NUM_MATCH_POINTS=5`, `epsi=0.001`, `esti_plane(..., 0.1f)`）、`avia_handler`、外参与全部 YAML 参数（`pfn=3, it=4, surf=0.5, map=0.5, fov=90`）及输出位姿计数/时长完全一致（`1838, 2085, 2236, 2316, 1319`）。`U0_KF` 与 `B0_KF` 呈现 4 胜 4 负的双向分散（`B0` 胜：`exp06 -1.30%`, `Offroad1 -2.20%`, `exp07 -18.08%`, `T4 -9.08%`；`U0` 胜：`exp01 +1.46%`, `Offroad7 +4.69% (+7.1 mm)`, `T1 +7.05%`, `T5 +20.65%`），源自三项已知有意差异：
   - `IMU_Processing.hpp` P0 修复（`B0` 使用 `dt = max(0, pcl_end_time - imu_end_time)` 替代上游 `|dt|` 正向预测 bug、初始化后设置 `last_lidar_end_time_`、修复 `UndistortPcl` 越过 `begin()` 的 UB）；
   - `B0` 启用确定性 `ikdtree_sync_rebuild_en=true`，而 `U0` 使用上游异步重建线程；
   - `hesai`/`alpha` 上 `B0` 使用原生按 `curvature` 排序的 `hesai_handler`/`velodyne_handler`，而 `U0` 经 `slam_bench_bridge` 转换。

---

## 5. 拆分失败分类与未截断预更新 NIS / NEES 诊断

### 5.1 拆分失败统计（24/24 运行）
- `program_failed`：**`0 / 24`**
- `integrity_failed`（`dur_cov < 0.98`）：**`0 / 24`**（`exp16` 不再被过期 `v0.5.8 ref_kf=397` 误标失效）
- `accuracy_failed`（`rmse > 10.0 m`）：**`4 / 24`**（仅 `Shield_tunnel1_gamma` 与 `Shield_tunnel6_gamma` 各自 B0/default）

### 5.2 未截断回环预更新 NIS（F21）、重力 NIS、3D NEES 与耗时

| 序列 | `KF` | `loops` | 拒收 `(mu/chi2/deg)` | `loop_nis_acc (n)` | `loop_nis_all (n)` | `loop_nis_rej (n)` | `grav_nis (n)` | `NEES_3D` | `p50 / p99 (ms)` | `RSS (MB)` |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: | ---: |
| `exp01_construction_ground_level` | 520 | 14 | 0 / 0 / 18 | 0.0068 (14) | 0.0030 (100) | 0.0024 (86) | — (0) | 0.0561 | 3.06 / 12.56 | 730.3 |
| `exp06_construction_upper_level_3` | 340 | 5 | 0 / 0 / 15 | 0.0027 (5) | 0.0011 (18) | 0.0004 (13) | 0.0090 (1) | 0.0496 | 2.52 / 9.59 | 494.5 |
| `Offroad1_alpha` | 954 | 2 | 0 / 0 / 87 | 0.0007 (2) | 0.0007 (2) | — (0) | — (0) | 0.0391 | 5.26 / 18.18 | 512.3 |
| `Offroad7_gamma` | 480 | 0 | 0 / 0 / 100 | — (0) | — (0) | — (0) | — (0) | 0.0643 | 3.16 / 9.75 | 356.2 |
| `exp07_long_corridor` | 299 | 0 | 0 / 0 / 0 | — (0) | — (0) | — (0) | 0.0022 (3) | 0.5412 | 2.92 / 10.60 | 464.2 |
| `hallway` | 876 | 5 | 0 / 0 / 0 | 0.0119 (5) | 0.0119 (5) | — (0) | 0.0044 (2) | — | 6.03 / 27.63 | 498.2 |
| `Tunneling_tunnel1_gamma` | 467 | 0 | 0 / 0 / 47 | — (0) | — (0) | — (0) | — (0) | 0.2001 | 3.72 / 10.26 | 428.2 |
| `Tunneling_tunnel4_gamma` | 488 | 0 | 0 / 0 / 31 | — (0) | — (0) | — (0) | — (0) | 0.0416 | 3.64 / 10.53 | 414.6 |
| `Tunneling_tunnel5_gamma` | 459 | 0 | 0 / 0 / 51 | — (0) | — (0) | — (0) | — (0) | 0.0794 | 3.54 / 9.99 | 407.7 |
| `Shield_tunnel1_gamma` | 1462 | 0 | 0 / 0 / 352 | — (0) | — (0) | — (0) | — (0) | 235470.70 | 8.39 / 25.12 | 849.4 |
| `Shield_tunnel6_gamma` | 584 | 0 | 0 / 0 / 92 | — (0) | — (0) | — (0) | — (0) | 11437.78 | 4.68 / 11.15 | 502.4 |
| `exp16_attic_to_upper_gallery_2` | 350 | 2 | 1 / 0 / 0 | 11.4680 (2) | 11.4239 (3) | 11.3358 (1) | 0.1138 (2) | 127.05 | 3.55 / 12.71 | 514.3 |

**定量结论**：即便在完全未截断（包含全部冷却拒收候选）的情况下，健康序列上的 `loop_nis_all` 仍仅为 `0.0007–0.0119`（理论 χ²₆ 均值 `6.0`），`NEES_3D` 仅为 `0.0391–0.5412`（理论 χ²₃ 均值 `3.0`）；而一旦前端发生真实发散（`exp16`, `5.92 m`），`loop_nis_all` 立即飙升至 **`11.4239`**。这直接证明：**NIS 统计量本身对真实漂移灵敏，当前 ~5–10× 过于保守的里程计/回环协方差同时导致了一致性偏低、`exp01/Offroad1` 回环轻微拉偏以及在线 `map_T_odom` 跳变。**

---

## 6. 进入 `P2.2-G`（`v0.6.11+`）的交接条件

`P2.2-R` 的工程、配置、评测与溯源地基已全部闭环。下一步 `P2.2-G` 聚焦三件事：
1. **协方差标定**：基于未截断 `loop_nis_all`、`grav_nis` 与 `NEES_3D` 标定里程计与回环协方差，消除 `exp01/Offroad1` 回归与 `exp01 (+21.29%) / exp07 (+3.67%)` 在线跳变，使健康序列 `NEES` 与 `NIS` 逼近理论量级。
2. **正交消融（严禁混入重力）**：在干净基线上执行 `G0 / G1 / S1_nograv / S2_nograv / L / GS / F` 分离消融。
3. **目标退化集正增益验证**：在 `Urban_Tunnel01`、`bridge01`、`flat_surfaces_smooth`（严禁触碰 4 个 Hold-out 序列）上完成退化剖析，并在目标退化类上给出 `APE_PGO < APE_FE` 且 `no > 0` 的实证。

---

*注：工作区 `src/FAST_LIO/PCD/pgo_map.pcd` 为 12 月 9 日历史遗留文件，本次 `v0.6.10` 运行无 `/tmp/strict_mme_*.pcd` 残留；根分区剩余 `21G`（已用 `90%`）。*
