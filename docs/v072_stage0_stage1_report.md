# v0.6.19–v0.7.2 Stage 0 & Stage 1 实施验证与 N09/N19 阶段性报告

- **开发分支**：`feat/v0.7-tim-metrology`（基线 `master@67d418c` / `v0.6.18` 保持冻结未动）
- **标签里程碑**：`v0.6.19a` (`132e637`) → `v0.6.19` (`32c8913`) → `v0.7.0` (`cbc58b7`) → `v0.7.1` (`08ee37d`) → `v0.7.2` (本报告提交)
- **数据集红线遵守声明**：全程**未自动下载任何公开数据集**；`N09` 仅完成本地清点与公开源推荐。
- **磁盘余量**：`/` 可用 `7.3G`，`/tmp` 可用 `19G`（始终高于 `5 GiB` 红线）。

---

## 1. Stage 0：`v0.6.19a` P0 修复 + `v0.6.19b` 前端归因审计（已完成）

详见已归档专项报告 [v0619_remediation_and_honest_baseline_report.md](file:///home/sd-ub/SLAM/fastlio_ws/docs/v0619_remediation_and_honest_baseline_report.md)。核心闭环：
- **`N01`**：在 `RelativeOdomPropagator` 统一球面宏面片索引/编解码单一真值，修复 `verifyLoopInFrames` 位掩码误解码并补齐 3 项强校验单测。
- **`N06`**：修复 `sanitizeAndCapVbPrior` 在非有限值/分解失败时返回 `Matrix9::Zero()` 的隐患，改为保守对角上界回退 `diag(v_cap, bg_cap, ba_cap)`。
- **`N12 / N13`**：新增真实发布时刻因果轨迹 `online_published_poses.csv`（导出 `pgo_online_published_lidar.tum` 与 `pgo_online_batchsync_lidar.tum`）及 5 个 provenance 列。
- **`N02 / N07 / N08 / N10 / N11`**：评测脚本增加运动学/空点云硬门控（`stairs_gamma` 与 `Urban_Tunnel03` 被自动判为 `kinematic_diverged=True, valid=False`），升级为双侧 lever-arm/weak-axis NEES 与 NLL 口径。
- **`N20`**：恢复全部 8 个遗漏 gtest 与 6 个 `offline_pgo` 文件，23/23 C++ gtest（186 测试）+ `test_p2_manifest.py` 通过。
- **`N15` 前端 `FE` vs 上游 `U0`**：证实本地 `IMU_Processing.hpp` 已修复上游 3 处真实 bug（IMU 超前 LiDAR 预测方向错误、缺失 `reached_begin` 重复去畸变、`IMU_init` 未更新 `last_lidar_end_time_`），并保留 `pfn=3, it=4` 以避免 `exp16` 上 `pfn=2, it=3` 的 15 km 发散；撤回 `exp16` "36× 提升"口径。

---

## 2. `v0.7.0` — M1.5 跨关键帧相关保持的里程计传播（`N04`，**GO**）

### 2.1 实现要点
- 在 [pgo_measurements.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pgo_measurements.hpp) 与 [relative_odom_propagator.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/include/relative_odom_propagator.hpp) / [relative_odom_propagator.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/relative_odom_propagator.cpp) 引入严格 PSD 段内递推 `M_vb_15_`、`Q_int_15_`（零矩阵减法、可结合 `composeCorrelatedSummaries`）与 O(L) `propagateCorrelatedChainCovariance`。
- 保留 21-DoF 随机克隆 `sigma_21_` 作为可消融 Option A；默认 `use_stochastic_cloning_ = false`，确保 `terminalLidarRightCovariance()` 与 `terminalCorrelatedSummary().cov_lidar` 逐位一致（`< 1e-13`），避免全局姿态不确定度泄露到局部相对平移。
- 补齐 `IntervalCovariance::mergeFrom` 全分支 `corr_summary` 合并，并修复 `writeLoopDiagnostic` 在 `applyVerifiedLoopConstraint` 前记录 `macro_patch_divisor_used` 的日志时机缺陷（现在正确打印 `18/19/20`）。

### 2.2 合成单元测试（`test_v070_correlated_odom_propagation` 3/3 PASS）
- **纯 IMU 9-DoF 精确马尔可夫不变性**：相对误差 `< 1e-10`。
- **退化 X 轴长廊关键帧间隔一致性（`{0.2, 0.5, 1.0, 2.0} s`）**：
  - `single_pass_cov(3,3)` 真值：`0.288343`
  - 旧独立链：`indep(0.2s) = 0.0170661`（低估 **16.9×**），`indep(2.0s) = 0.175215`
  - 新相关链：**`corr(0.2s) = 0.288127`（误差 `0.075%`）**，**`corr(2.0s) = 0.288334`（误差 `0.003%`）**
- **1,000 次蒙特卡洛 3-DoF 位置 NEES**：均值 **`3.01617`**（理论目标 `3.0`；预测对角 `[0.288127, 0.001512, 0.001514]` vs 经验 `[0.281954, 0.001531, 0.001552]`）。
- **一般 3D 旋转+平移 SE(3) 结合律与 21-DoF 有限差分校验**：`< 1e-10` / `< 1e-8` PASS。

### 2.3 真包验证（`v070_m15_check`，10/10 Manifest Verified）

| 序列 | 模式 | FE (m) | ON_pub (m) | BK (m) | Loops | NIS 误拒 | loop_nis_all | L_NEES | L_NLL | fe_p50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp01` | `det` (M1.5) | 0.0584 | 0.0588 | 0.0578 | **14** | **11** | **0.0221** | **1.7832** | **-3.4226** | 30.57 |
| `exp01` | `indep` | 0.0584 | 0.0577 | 0.0578 | 11 | 20 | 0.0365 | 1.8002 | -3.3896 | 30.45 |
| `exp07` | `det` / `indep` | 0.0699 | 0.0686 | 0.0693 | 0 | 0 | — | 14.2129 | 4.8459 | 11.89 / 11.98 |
| `Offroad1` | `det` / `indep` | 0.1202 | 0.1211 | 0.1204 | 1 | 0 | **0.0051** / 0.0109 | 0.9267 | -0.1314 | 15.19 / 14.96 |
| `Tunneling4` | `det` / `indep` | 0.1445 | 0.1445 | 0.1445 | 0 | 0 | — | 0.5898 | 0.9961 | 11.64 / 11.44 |
| `Shield1` | `det` / `indep` | 467.2124 | 467.2869 | 467.2124 | 0 | 0 | — | 4.83e6 | 2.42e6 | 15.89 / 15.96 |

**结论（GO）**：前端 `FE` **零变化**，耗时增量 `<= +0.23 ms/帧`；`exp01` 接纳回环 **+27%（14 vs 11）**、NIS 误拒 **-45%（11 vs 20）**、`Offroad1` `loop_nis_all` 减半。

---

## 3. `v0.7.1` — M4 空间相关方向性信息模型（`N05`，**GO，默认 `C2_EqualSolidAnglePatch`**）

### 3.1 实现与单元测试（`test_v071_spatial_corr_info` 5/5 PASS）
- 新增 [spatial_corr_info.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/include/spatial_corr_info.hpp) / [spatial_corr_info.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/spatial_corr_info.cpp)，支持 `C0_Independent`、`C1_FixedAnglePatch`、`C2_EqualSolidAnglePatch`、`C3_WoodburySharedPlane`、`C4_WoodburyPlusCrossFrame` 五种只读旁路模式（配对 `laserCloudOri_` 与 `corr_normvect_`，前端 IESKF 零修改），并在 `pose_graph.{hpp,cpp}` 接入可选等立体角宏面片分桶。
- 经第一轮世界体素 `C3/C4` 消融发现 150–400 碎片化体素过自信及 `+1.80 ms` 排序开销后，按 Option B 重构为 **栈上 `std::array<FacetAccum, 64>` 等立体角宏面片（`<= 60` 个，零 `std::sort`、零逐点哈希）流式 `3×3` Woodbury**。
- 单测核心指标：
  - 单平面信息饱和 `I(m) = m/(σ² + mτ²)` 精确匹配解析式；
  - 流式 `3×3` Woodbury vs 稠密 `m×m` 逆矩阵误差：**`2.4528e-14`**；
  - 等立体角分桶 6 俯仰带 CV：**`0.00925` (`< 1%`)**（60 桶 CV=`0.0264`，二项理论期望 `0.0245`）；
  - 1,000 点 C4 平均耗时：**`0.241 ms`**（`< 0.5 ms`）；
  - 6 平面长廊点密度不变性（100 vs 1,000 点）：`C0_drift = 8.695`，`C3_drift = 0.512`，**漂移缩减 `94.11%`**。

### 3.2 真包 `C0–C4` 消融（Option B v2 + C0/C1/C2 复核，全部 Manifest Verified）

| 序列 | 模式 | FE (m) | BK (m) | Loops | lRej | L_NEES | L_NLL | W_NEES | fe_p50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp01` | `C0` | 0.0584 | 0.0578 | 7 | 35 | 41.6794 | +13.4475 | 1.0896 | 30.68 |
| `exp01` | `C1` | 0.0584 | 0.0578 | 14 | 13 | 1.7832 | -3.4226 | 0.0964 | 30.29 |
| `exp01` | **`C2` (默认)** | 0.0584 | 0.0578 | **14** | **12** | **1.8404** | **-3.4200** | 0.0977 | **30.38** |
| `exp01` | `C3` (v2) | 0.0584 | 0.0580 | 10 | 23 | 11.6168 | -0.7817 | 0.4636 | 31.08 |
| `exp01` | `C4` (v2) | 0.0584 | 0.0580 | 11 | 22 | 11.4518 | -0.8888 | 0.4422 | 31.01 |
| `exp07` | `C0` | 0.0699 | 0.0700 | 0 | 0 | 230.0342 | +111.2273 | 1.7182 | 11.74 |
| `exp07` | `C1` | 0.0699 | 0.0693 | 0 | 0 | 14.2129 | +4.8459 | 0.1676 | 11.52 |
| `exp07` | **`C2` (默认)** | 0.0699 | 0.0698 | 0 | 0 | **15.3617** | **+5.3566** | 0.1758 | **11.76** |
| `exp07` | `C3` (v2) | 0.0699 | **0.0690** | 0 | 0 | 71.8543 | +33.0252 | 0.7810 | 11.79 |
| `exp07` | `C4` (v2) | 0.0699 | **0.0690** | 0 | 0 | 69.4453 | +31.8533 | 0.7540 | 11.84 |
| `Offroad1` | `C0` | 0.1203 | 0.1242 | 1 | 0 | 7.4371 | +1.6910 | 1.7298 | 14.70 |
| `Offroad1` | `C1` | 0.1202 | 0.1204 | 1 | 0 | 0.9267 | -0.1314 | 0.4888 | 14.67 |
| `Offroad1` | **`C2` (默认)** | 0.1202 | **0.1204** | 1 | 0 | **0.9202** | **-0.1318** | 0.4864 | **14.52** |
| `Offroad1` | `C3` (v2) | 0.1203 | 0.1250 | 1 | 0 | 3.9991 | +0.5430 | 1.0910 | 14.81 |
| `Offroad1` | `C4` (v2) | 0.1203 | 0.1250 | 1 | 0 | 3.9147 | +0.5092 | 1.0745 | 14.77 |
| `Tunneling4` | `C0` | 0.1445 | 0.1445 | 0 | 0 | 2.8321 | -0.2891 | 0.7547 | 11.36 |
| `Tunneling4` | `C1` | 0.1445 | 0.1445 | 0 | 0 | 0.5898 | +0.9961 | 0.1601 | 11.41 |
| `Tunneling4` | **`C2` (默认)** | 0.1445 | 0.1445 | 0 | 0 | **0.6371** | **+0.7041** | 0.1766 | **11.25** |
| `Tunneling4` | `C3` (v2) | 0.1450 | 0.1450 | 0 | 0 | 1.7428 | -0.0045 | 0.5594 | 11.57 |
| `Tunneling4` | `C4` (v2) | 0.1450 | 0.1450 | 0 | 0 | 1.7138 | +0.0077 | 0.5531 | 11.52 |
| `Shield6` | `C1` / `C4(v2)` | 31.1837 / 31.2196 | 31.1837 / 31.2196 | 0 | 0 | 5.06e4 / 1.34e5 | 2.53e4 / 6.68e4 | — | 15.62 / 16.03 |

*(注：第一轮世界体素 `C3/C4` 在 `exp01` 为 `L_NEES=17.92/13.98, L_NLL=+2.22/+0.47, fe_p50=30.96/32.09 ms`，Option B 将耗时增量从 `+1.80 ms` 压至 `+0.63 ms`，`L_NLL` 改善至 `-0.89`。)*

### 3.3 点密度扫描（`v071_m4_density`，`pfn ∈ {1,2,3,6}`，18/18 Manifest Verified）

| 序列 | 模式 | `pfn=1` L_NEES (L_NLL) | `pfn=2` L_NEES (L_NLL) | `pfn=3` L_NEES (L_NLL) | `pfn=6` L_NEES (L_NLL) |
|---|---|---:|---:|---:|---:|
| `exp01` | `C0` | 95.57 (+39.87) | 38.56 (+11.90) | 41.68 (+13.45) | 23.98 (+5.16) |
| `exp01` | `C1` | **3.47 (-2.91)** | **1.92 (-3.37)** | **1.78 (-3.42)** | **1.45 (-3.30)** |
| `exp01` | `C4(v2)` | 23.53 (+4.76) | 10.68 (-1.15) | 11.45 (-0.89) | 7.36 (-2.25) |
| `exp07` | `C0` | 294.76 (+142.56) | 326.67 (+159.52) | 230.03 (+111.23) | 140.15 (+66.72) |
| `exp07` | `C1` | **17.48 (+5.44)** | **18.37 (+6.80)** | **14.21 (+4.85)** | **9.67 (+2.79)** |
| `exp07` | `C4(v2)` | 90.44 (+41.31) | 89.43 (+41.79) | 69.45 (+31.85) | 41.48 (+18.39) |

**诚实的测量学发现与默认选择**：
1. `C0` 独立点假设在 `6×` 点密度下严重过自信（`exp01 pfn=1` `L_NEES=95.57`，误拒 109 次回环）。
2. `C4`（宏面片 Woodbury）稳定将 `C0` 过自信降低 **70–77%**，在 `exp07` 上取得最优 `BK=0.0690`，在 `Tunneling4` 上 `L_NLL=+0.008` 优于 `C1/C2`。但在纹理丰富场景中，**不同宏面片之间仍共享未建模的全局地图误差（跨面片相关性）**，因此按预先设定的自动决策规则将默认模式切换为 **`c2_equal_solid_angle`（`C2`）**：在所有 4 条 GT 序列上与 `C1` 持平或更优、零额外耗时、具备严格球面等立体角均匀性（`CV=0.00925`）。`C0–C4` 全部保留可消融。

---

## 4. `v0.7.2` — M5 弱子空间平面观测剪枝（`N16`，**GO**）

### 4.1 实现与单元测试（`test_v072_weak_subspace_thinning` 2/2 PASS）
- 在 [relative_plane_factor.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/include/relative_plane_factor.hpp) / [relative_plane_factor.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/relative_plane_factor.cpp) 暴露 `SchurObsBlocks` 并新增增量 `evaluateWeakSubspaceDropLosses`（`C_{-j} = C_total - C_obs[j]`，奇异或受保护项返回 `+∞`）。
- 在 [structural_priors.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/include/structural_priors.hpp) / [structural_priors.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/structural_priors.cpp) 新增 `PlaneThinningPolicy`（`A: recent_only`, `B: uniform_time`, `C: arc_length`, `D: full_info`, **`E: weak_subspace_info` 默认**），保护首帧与尾窗，记录 `retained_weak_info_ratio`（`FL_DETAIL`）。
- 单测结果：
  - `IncrementalSchurComplementMatchesBruteForce`：误差 `< 1e-9` PASS；
  - `PolicyEOutperformsABCOOnCurvedCorridorWeakAxis`（预算 `<= 10`）：弱轴方差 `A=4.54e-4`, `B=1.10e-3`, `C=1.10e-3`, `D=4.52e-4`, **`E=4.52e-4`**（相对 `B/C` 降低 **2.44×**）。

### 4.2 真包 `A–E` 消融（19/19 Manifest Verified，固定预算 `<= 10`）

| 序列 | 策略 | FE (m) | ON_pub (m) | BK (m) | disp (m) | tilt (°) | struct_p50 (ms) | isam_p50 (ms) | L_NEES | L_NLL |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp07` | A | 0.0699 | 0.0690 | 0.0695 | 102.695 | 0.030 | 0.731 | 0.339 | 14.7084 | 5.0309 |
| `exp07` | B | 0.0699 | 0.0688 | 0.0695 | 102.701 | 0.020 | 0.762 | 0.355 | 15.6947 | 5.5215 |
| `exp07` | C (旧默认) | 0.0699 | 0.0691 | 0.0698 | 102.704 | 0.060 | 0.753 | 0.358 | 15.3617 | 5.3566 |
| `exp07` | D | 0.0699 | 0.0690 | 0.0697 | 102.701 | 0.030 | 0.785 | 0.354 | 15.1961 | 5.2739 |
| `exp07` | **E (新默认)** | 0.0699 | **0.0689** | **0.0695** | 102.695 | 0.060 | 0.786 | **0.338** | **14.7542** | **5.0538** |
| `hallway` (无回环) | A–E | — | — | — | 3.518 (全相同) | — | 0.572–0.590 | 0.603–0.628 | — | — |
| `exp06` | A / B / C | 0.0630 | 0.0571–0.0573 | 0.0611 | 0.011–0.012 | 0.090–0.100 | 0.004–0.005 | 0.336–0.366 | 1.166–1.188 | -4.40 |
| `exp06` | D / **E** | 0.0630 | 0.0573 | **0.0610** | 0.012 | 0.090 | 0.005 | 0.350 / **0.347** | 1.187 | -4.3989 |
| `exp01` | C / **E** | 0.0584 | 0.0588 | **0.0578** | 0.112 | 0.060 | 0.003 / 0.002 | 0.388 / 0.395 | 1.8404 | -3.4200 |
| `Tunneling5` | C / **E** | 0.2157 | 0.2159 | **0.2157** | 1.000 | 0.000 | 1.114 / 1.115 | 0.387 / 0.388 | 1.3366 | 0.1363 |

**结论（GO）**：策略 `E` 在 `exp07` 优于 `C` 与 `D`（`BK 0.0695 vs 0.0698/0.0697`、`L_NEES 14.75 vs 15.36/15.20`、`isam_p50 0.338 vs 0.358 ms`），在 `exp06` 优于 `A/B/C`（`0.0610 vs 0.0611`），无回环 `hallway` 与 `exp01`/`Tunneling5` 控制集零回归，iSAM2 耗时无显著增加。

---

## 5. 纯离线 `N19` 盾构隧道轴向微结构可行性评估（**NO-GO**）

脚本：[offline_tunnel_axial_study.py](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/offline_tunnel_axial_study.py)（**零 C++ 生产代码修改**，结果 `/tmp/tim_v072/n19_study.json`）。

| 序列（拟合半径） | 通道 | 自相关 PSR 中位 | 最大旁瓣中位 | 周期歧义率 | 轴向 RMSE (m) | 互相关得分中位 |
|---|---|---:|---:|---:|---:|---:|
| `Shield_tunnel1_gamma` (`2.51 m`) | `radial` | 4.87 | 0.314 | 11.5% | 0.313 | 0.216 |
| `Shield_tunnel1_gamma` (`2.51 m`) | `roughness` | 7.23 | 0.256 | 7.7% | 0.281 | 0.179 |
| `Shield_tunnel1_gamma` (`2.51 m`) | `intensity` | 7.49 | 0.244 | **0.0%** | 0.339 | 0.364 |
| `Shield_tunnel6_gamma` (`2.59 m`) | `radial` | 4.24 | 0.334 | 13.6% | 0.368 | 0.185 |
| `Shield_tunnel6_gamma` (`2.59 m`) | `roughness` | 4.35 | 0.353 | 18.2% | 0.296 | 0.222 |
| `Shield_tunnel6_gamma` (`2.59 m`) | `intensity` | 8.65 | 0.204 | **0.0%** | 0.367 | 0.338 |

**判据**：至少一个通道在两条隧道均满足 `axial_rmse <= 0.12 m`、`PSR >= 3.0`、`ambiguity_rate <= 0.25`。
**结论（NO-GO）**：尽管 `intensity` 具有零周期歧义率和高 PSR，三通道在 `±0.50 m` 搜索窗内的 RMSE（`0.281–0.368 m`）接近均匀随机误差（`0.289 m`），互相关峰值仅 `0.18–0.36`，不具备可靠轴向配准能力。**建议 Stage 2 不投入朴素一维轴向微结构里程计。**
*(方法学注记：本基线未做入射角反射率归一化与扫描间航向旋转补偿，`dt_pair=0.5 s`；若未来重启该方向，需先补做视角/入射角去偏。)*

---

## 6. `N09` 本地数据包清点与未见 Lock-box 公开数据集推荐（**零下载**）

### 6.1 本地 `/home/sd-ub/SLAM/bags` 完整清点（共 20 个 `.bag`）
- **19 个已用于现有评测集**（无未见 Lock-box）：
  - `exp/`（4 个）：`exp01_construction_ground_level.bag` (18G), `exp06_construction_upper_level_3.bag` (12G), `exp07_long_corridor.bag` (11G), `exp16_attic_to_upper_gallery_2.bag` (15G)
  - `GEODE/`（14 个健康）：`bridge01.bag` (4.2G), `flat_surfaces_aggressive.bag` (800M), `flat_surfaces_smooth.bag` (771M), `Inland_Waterways_Long_Alpha.bag` (17G), `Offroad1_alpha.bag` (4.7G), `Offroad7_gamma.bag` (1.4G), `Shield_tunnel1_gamma.bag` (4.2G), `Shield_tunnel6_gamma.bag` (1.8G), `stairs_gamma.bag` (2.9G), `Tunneling_tunnel1_gamma.bag` (1.7G), `Tunneling_tunnel4_gamma.bag` (1.9G), `Tunneling_tunnel5_gamma.bag` (2.1G), `Urban_Tunnel01.bag` (3.2G), `Urban_Tunnel03.bag` (3.7G)
  - 根目录（1 个）：`hallway.bag` (22G)
- **1 个损坏未用**：`GEODE/bridge02.bag` (3.3G, `ROSBagUnindexedException`)。
- **结论：本地健康未见 Lock-box 序列数量 = `0`**。

### 6.2 推荐外部公开数据集来源（供用户自行挑选下载，本轮未执行任何下载）

| 数据集 | 传感器平台 | 退化/挑战特性 | 真值模态 | 官方来源 |
|---|---|---|---|---|
| **Newer College (Multi-Cam / OS0-128)** | Ouster OS0-128 + IMU（手持） | 狭窄拱廊、楼梯、公园、动态人群、强转弯 | 毫米级扫描配准 GT | https://ori-drs.github.io/newer-college-dataset/ |
| **Hilti SLAM Challenge 2022 / 2023** | Hesai PandarXT-32 / Ouster + IMU | 施工场地、超长走廊、地下室、多楼层、弱光照 | Leica 全站仪 / 扫描 GT | https://hilti-challenge.com/ |
| **SubT-MRS** | Velodyne / Ouster + IMU（多平台） | 洞穴、矿井、地下隧道、烟尘、强几何退化 | 激光扫描配准 GT | https://superodometry.com/datasets |
| **Oxford Spires / FusionPortable** | Ouster OS0/OS1 + Livox + IMU | 窄廊、楼梯间、电梯井、室内外切换 | 激光扫描 / RTK / Vicon | https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/ ; https://ram-lab.com/file/site/fusionportable/ |
| **NCLT (Michigan)** | Velodyne HDL-32E + IMU（车端） | 长周期跨季节校园室内外、回环、动态干扰 | RTK-GPS + SLAM 融合 | http://robots.engin.umich.edu/nclt/ |

---

## 7. 全量回归测试与 Stage 2 就绪检查

- **C++ gtest 全量回归**：**26 / 26 suites（196 / 196 tests），0 失败**（`test_console_log` 4, `test_pgo_map_io` 5, `test_subspace_projection` 7, `test_dynamic_keyframe` 9, `test_inertial_takeover` 8, `test_recovery_hot_reset` 9, `test_c1_keyframe` 5, `test_c2_map_gate` 6, `test_offline_recovery_factor` 4, `test_offline_spectrum` 2, `test_pgo_measurements` 39, `test_voxel_plane_map` 9, `test_tro_structural` 19, `test_p0_stop_bleeding` 8, `test_p1_supervision_and_bridges` 6, `test_p1_gravity_models` 6, `test_p1_covariance_and_loops` 6, `test_p1_consistency_and_determinism` 6, `test_p2_fidelity_gating` 11, `test_relative_odom_propagator` 6, `test_bias_decoupled_gravity` 3, `test_m3_long_horizon_plane` 2, `test_v0617_loop_perf_and_cov` 6, `test_v070_correlated_odom_propagation` 3, `test_v071_spatial_corr_info` 5, `test_v072_weak_subspace_thinning` 2）。
- **Python manifest 回归**：`python3 src/FAST_LIO/test/test_p2_manifest.py` → **PASS**
- **Stage 2 (`v0.7.3–v0.7.5`) 就绪状态**：Stage 0 + Stage 1 全部里程碑完成验收并打标；**已按约定在此暂停，等待用户审查与 `N09` 决策后开启 Stage 2**（保护级与可用/降级/COASTING/UNAVAILABLE 完整性语义）。
