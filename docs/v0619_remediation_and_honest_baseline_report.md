# v0.6.19 审阅整改、勘误与诚实基准报告（Part A: `v0.6.19a`）

> **分支**：`feat/v0.7-tim-metrology`（基线 `master@67d418c` / `v0.6.18` 冻结未动）  
> **提交**：`01ae7ee` + `7e1672d`（`binary_sha256: 8cc1c09f816f36a133dcb9a7c951e4ae64d82b3d254686b6f197a0d9b544fc39`）  
> **测试状态**：**23/23 C++ GTest 套件（186 tests）100% PASS** + `test_p2_manifest.py` **PASS**

---

## A.1 正式勘误声明（撤回 `v0.6.18` 报告中的不实主张）

针对独立审阅 [gpt6_1.md](file:///home/sd-ub/SLAM/gpt6_1.md) 核实的问题，本版本正式撤回以下历史主张：

1. **撤回 `stairs_gamma FULL PASS` 及合并成功率 `11/16` 主张（`N02`）**：
   - 在 `v0.6.18` 冻结 holdout 中，`stairs_gamma` 仅因无真值且 `duration_coverage_ratio = 0.9976` 被误标为 `valid=True`；实测轨迹运动学检查显示：**`468/684` 个空点云关键帧（`68.42%`）、最大速度 `2487.43 m/s`、`P95 = 2186.80 m/s`、超 `100 m/s` 持续 `220.6 s`、终点位移 `230,281.58 m`（~230 km）、有效激光更新覆盖率仅 `0.3322`**。
   - 同类物理失控同时存在于 `Urban_Tunnel03`（`vel_max = 1782.3 m/s`, `disp = 107.87 km`, `206` 连续空帧）与 `flat_surfaces_aggressive`（`vel_max = 165.06 m/s`, `disp = 4.65 km`, `73.94%` 空帧）。
   - `v0.6.19a` 已将无 GT 物理运动学与空帧发散硬门控（`kinematic_diverged`）纳入 `eval_strict_campaign.py` 对**全部序列**强制执行，并将有 GT 定位成功率与无 GT 运行态诊断彻底分表。
2. **撤回“确定性模式下最终/在线轨迹逐位一致”主张（`N13`）**：
   - `exp01` 3× 实测表明，只有前端轨迹 `fastlio_frontend_lidar.tum` 在 `det`/`async` 下均逐位一致（`hash=8745e408`, `0 m`）；最终图 `pgo_final_lidar.tum` 在 `det` 模式下存在 **`3.28e-9 m`** 浮点顺序差异（SHA256 不同）；在线因果轨迹在 `det` 模式下存在 **`12.84 mm`（`ON_batchsync`）/ `12.91 mm`（`ON_published`）** 波动（异步回环线程完成到达时机差异）。
3. **修复并披露球面宏面片编解码致命 Bug（`N01`）**：
   - `RelativeOdomPropagator::sphericalPatchKey` 编码为 `(r<<16) | (el<<8) | az`，而旧版 `pose_graph.cpp:verifyLoopInFrames` 错误按 `az = key & 0xFFFF; el = (key >> 16) & 0xFFFF` 解码，导致 **`el >= 1` 的全部水平与上半球回环内点被丢弃**（上限仅 10 桶，多数水平扫描归零后静默回退至 `25.0`）。
   - 已抽取单一权威编解码 API（`sphericalPatchIndex` / `encodeSphericalPatchKey` / `decodeSphericalPatchKey` / `sphericalPatchBitIndex`），并通过全 `10×6×16` 可逆单测、全 60 桶 + 水平 `±15°` 环单测及 `verifyLoopInFrames` 两条路径对照单测。
4. **修复 `sanitizeAndCapVbPrior` 非有限输入零协方差回退（`N06`）**：
   - 非有限/分解失败由 `Matrix9::Zero()`（无限先验确定性）改为保守对角上限 `diag(v_cap, bg_cap, ba_cap)`，并记录 `prior_fallback_hits_` / `prior_cap_hits_`。
5. **补齐发布分支测试与离线工具 parity（`N20`）**：
   - `feat/v0.7-tim-metrology` 已与完整 **23 个 gtest 套件（186 tests）** 及 3 个 `offline_pgo` 工具 100% 对齐。
6. **评测基础设施升级（`N07, N08, N10, N11, N12`）**：
   - `N12`：`LaserMapper::publishPgoResults` 实时落盘真实因果发布轨迹 `pgo_online_published_lidar.tum`（并按时间戳去重最早因果帧）；
   - `N07`：`tim_final_tables.py` Table VI 主指标切换为杆臂正确 `gt_leverarm_nees_*` + 弱轴 `gt_weak_axis_nees_*` + 双侧 95%/99% 覆盖 + NLL；
   - `N08`：`build_common_timestamp_comparison` 改为动态角色匹配，不再硬编码旧版本模式名；
   - `N10`：Appendix Table IX 包含全部已运行记录（含 `kinematic_diverged` 失败运行），严禁隐去失败序列；
   - `N11`：Table V-B 运行时横向对比严格拆分为 Layer 1（纯里程计）与 Layer 2/3（后端 SLAM）。

---

## A.2 `v0.6.19a` 10 序列对照回归（vs 冻结 `v0.6.18`，`1.0×`）

> 严格执行 `gpt6_1.md §8` 指定的 10 条回归序列（`/tmp/tim_v0619a/regression`）。

| 序列 | `FE` | `ON_pub` (真实延迟) | `ON_bs` (批同步) | `BK` (`v0.6.19a`) | `BK` (`v0.6.18`) | `ΔBK%` | `loops` (19a/18) | `mp` 范围 (`N01` 后) | `kinD` | `vCov` | Lever-Arm NEES | Lever-Arm NLL |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `Offroad1_alpha` | 0.1202 | 0.1211 | 0.1210 | 0.1204 | 0.1205 | -0.07% | 1/1 | 18–20 | False | 1.00 | 0.93 | -0.13 |
| `Offroad7_gamma` | 0.1598 | 0.1599 | 0.1598 | 0.1598 | 0.1598 | +0.00% | 0/0 | 4–6 | False | 1.00 | 1.16 | 1.18 |
| `Tunneling_tunnel4_gamma` | 0.1445 | 0.1445 | 0.1445 | 0.1445 | 0.1445 | -0.01% | 0/0 | 6–7 | False | 1.00 | 0.59 | 1.01 |
| `exp01_construction_ground_level` | 0.0584 | 0.0577 | 0.0577 | 0.0578 | 0.0577 | +0.11% | 11/13 | 10–20 | False | 1.00 | 1.80 | -3.39 |
| `exp06_construction_upper_level_3` | 0.0630 | 0.0570 | 0.0570 | 0.0611 | 0.0612 | -0.16% | 5/5 | 6–20 | False | 1.00 | 1.06 | -4.42 |
| `exp07_long_corridor` | 0.0699 | 0.0686 | 0.0686 | 0.0693 | 0.0693 | -0.03% | 0/0 | - | False | 1.00 | **14.21** | **4.85** |
| `exp16_attic_to_upper_gallery_2` | 5.8006 | 5.8455 | 5.8342 | 5.8387 | 5.7670 | +1.24% | 1/1 | 18 | False | 1.00 | 1748.63 | 874.16 |
| `hallway` *(no-GT)* | - | - | - | - | - | - | 5/5 | **29–30** | False | 1.00 | - | - |
| `stairs_gamma` *(no-GT)* | - | - | - | - | - | - | 0/0 | - | **True** | **0.33** | - | - |
| `Urban_Tunnel03` | 23419.50 | 23434.96 | 23419.50 | 23419.50 | 23419.50 | 0.00% | 0/0 | - | **True** | **0.65** | 3.7e9 | 1.9e9 |

**关键读数**：
- 修复 `N01` 后，`hallway` 宏面片数达到 **`29–30`**，`exp01/exp06/Offroad1/exp16` 达到 **`6–20`**（此前错误解码将 `el >= 1` 全部丢弃）。
- 所有良定/常规序列 `|ΔBK| <= 0.16%`，`exp16` `+1.24%`（`exp01` 回环准入由 `13` 变为 `11`），无任何灾难性误回环或崩溃——**`v0.6.19a` Go 门槛通过**。
- `stairs_gamma` 与 `Urban_Tunnel03` 均被 `kinematic_diverged` 自动拦截判为 `valid=False, integrity_failed=True`。
- `exp07_long_corridor` 杆臂正确 `L_NEES = 14.21`（显著过自信），验证了 Stage 1 **`M1.5` 跨关键帧相关保持 + `M4` 空间相关测量信息** 的直接必要性。
- 注记：`loop_candidates.csv` 新增列 `macro_patch_divisor` 因 `writeLoopDiagnostic` 在 `applyVerifiedLoopConstraint` 赋值前输出而显示 `1`，实际分母由同表准确的 `macro_patch_count` 列决定（待后续小修同步顺序）。

---

## A.3 `exp01` 3× 确定性 vs 生产异步重复性（`N13`）

| 模式 | `FE` RMSE (m) | `FE` max Δxyz | `ON_pub` RMSE | `ON_pub` max Δxyz | `ON_bs` RMSE | `ON_bs` max Δxyz | `BK` RMSE | `BK` max Δxyz | `loops` | `nis_all` 计数 |
| :--- | :---: | ---: | :---: | ---: | :---: | ---: | :---: | ---: | :---: | :---: |
| `v0619a_det` (3×) | 0.0584×3 | `0` (hash `8745e408`) | 0.0577×3 | `12.91 mm` | 0.0577×3 | `12.84 mm` | 0.0578×3 | `3.28e-9 m` | 11×3 | 30 / 31 / 30 |
| `v0619a_async` (3×) | 0.0584×3 | `0` (hash `8745e408`) | 0.0577–0.0578 | `4.24 mm` | 0.0577–0.0578 | `4.24 mm` | 0.0575–0.0578 | `5.71 mm` | 11×3 | 29 / 29 / 28 |

结论：`v0619a_det` 仅保证前端轨迹逐位一致及最终图 `~3 nm` 级别稳定；在线轨迹受后台异步回环线程到达顺序影响，仍存在 `~4–13 mm` 抖动，今后所有报告将如实披露两档方差。

---

## Part B（`v0.6.19b`）：`N15` 前端 `FE` vs 上游 `U0` 根因审计与协议归因

> 全量 20 次纯前端（`pgo_backend/enable: false`, `1.0×`）对照实验输出：`/tmp/tim_v0619b/n15_audit`（**20/20 manifest verified**）。

### B.1 源码级差异审计结论（vs `slam_bench_ws/src/fast_lio_upstream`）

- **`use-ikfom.hpp`**：数学完全一致（仅加 `inline`）；
- **`esekfom.hpp`**：仅增加可选 `bool* update_committed` 回滚标志，未改动更新方程；
- **`laserMapping.cpp`**：`FOV_DEG`, `HALF_FOV_COS`, `filter_size_surf/map`, `cube_len`, `det_range`, `extrinsic`, `epsi` 均一致；
- **`CMakeLists.txt`**：上游 `-O3`，本仓库 `-O2`；
- **`IMU_Processing.hpp`（关键发现：上游原版存在 3 处真实 Bug 已被本仓库修复！）**：
  1. 上游 `dt = note * (pcl_end_time - imu_end_time)` 在 IMU 领先时仍**向前预测**，本仓库修复为 `std::max(0.0, pcl_end_time - imu_end_time)`；
  2. 上游 `if (it_pcl == pcl_out.points.begin()) break;` 缺失外层退出标志，导致外层循环对首点**反复去畸变**，本仓库已加 `reached_begin` 修复；
  3. 上游 `IMU_init` 结束后未设置 `last_lidar_end_time_ = meas.lidar_end_time;`，导致初始化后首帧引用**未初始化值**，本仓库已修复。
- **YAML / 预处理协议差异**：
  - `gamma`（Livox Avia）：YAML 完全一致（`fov=90, pfn=3, it=4, blind=0.5, acc_cov=0.1, gyr_cov=0.1`），`avia_handler` 数学逻辑一致；
  - `hesai`（`exp01/06/07/16`）：上游 `U0` 运行在 `lidar_type=2` (`/bench/points_xyzirt`)、`pfn=2, it=3`；本仓库运行在 `lidar_type=5` (`hesai_handler`)、`pfn=3, it=4`。

### B.2 20 次纯前端单因素 A/B 实测对照表（`1.0×`）

| 序列 | `FE sync` (`pfn=3,it=4`) | `FE async` (3×) | `FE sync` (`pfn=2,it=3`) | 上游 `U0` | 根因归属 |
| :--- | ---: | :---: | ---: | :---: | :--- |
| `Offroad7_gamma` | `0.1535` | `0.1535 / 0.1535 / 0.1535` | - | `0.1485` | **零异步波动**；第 0 帧即差 `5.6 mm`（精准对应 `IMU_Processing.hpp` 上游 3 Bug 修复） |
| `Tunneling_tunnel1_gamma` | `0.4261` | `0.4261 / 0.4117 / 0.4117` | - | `0.4016` | `async` 波动 `14.4 mm`，修复上游 Bug 后 `+2.5%`（`async`）/ `+6.1%`（`sync`） |
| `Tunneling_tunnel5_gamma` | `0.2382` | `0.2382 / 0.2382 / 0.2382` | - | `0.1578 / 0.1783 / 0.5076` | 上游自身存在 **3.2× 异步重建波动**，本地落入其波动带内 |
| `exp01_construction_ground_level` | `0.0596` | - | **`0.0578`** | `0.0558 / 0.0576` | 匹配 `pfn=2,it=3` 后与 `U0` 仅差 `1.1 mm`（协议差异） |
| `exp06_construction_upper_level_3` | `0.0648` | - | **`0.0590`** | `0.0638` | 匹配 `pfn=2,it=3` 后优于 `U0` **`-7.5%`** |
| `exp07_long_corridor` | **`0.0710`** | - | `0.0785` | `0.0729 / 0.0854` | 匹配 `pfn=2,it=3` 后精准落入 `U0` 区间（`pfn=3,it=4` 更稳） |
| `exp16_attic_to_upper_gallery_2` | **`5.6648`** (`valid=True`) | - | **`15094.21`** (`kinD=True`) | 失稳敏感 | **诚实撤回 `36×` 宣称**：`exp16` 为剧烈点采样/迭代敏感边界，而非后端增益 |

### B.3 `v0.6.19b` 工程决策

1. **保留 3 处 `IMU_Processing.hpp` 物理 Bug 修复**（禁止为了迎合 `Offroad7` 单包 `+5.0 mm` 差异而倒退引入上游已确认的未初始化与负 `dt` 前向预测 Bug！）。
2. **保留全局统一 `pfn=3, max_iteration=4` 默认值**（因为切回 `pfn=2, it=3` 会导致 `exp16` 灾难性发散至 **`15.09 km`**，严禁为常规 2 包增益引入发散风险）。
3. **诚实归因纪律**：今后所有与 `U0` 的对比表均显式披露 `pfn/it` 协议与上游 3 处 `IMU_Processing.hpp` Bug 差异，并撤回 `exp16` 的“36× 增益”宣称，改为稳定性敏感边界分析。
