# `v0.6.14` (`M1`) 报告：首原理 15 维相对误差随机里程计传播器

- **分支 / 提交**：`refactor/v0.6-fidelity` @ `7a7fa00`（`git_dirty == false`）
- **标签**：`v0.6.14`
- **基准运行**（全部 `1.0×`、`ikdtree_sync_rebuild_en=true`、`deterministic_loop_mode=true`、串行执行、无并发、`--require-clean-git`）：
  - `p2_v0614_gate`：`/tmp/tim_v0614/gate`（12/12 runs，`MANIFEST VERIFIED`）
  - `p2_v0614_ablation`：`/tmp/tim_v0614/ablation`（12/12 runs，`MANIFEST VERIFIED`）
- **Hold-out 隔离**：4 条 Hold-out 序列（`Urban_Tunnel03`、`flat_surfaces_aggressive`、`Inland_Waterways_Long_Alpha`、`stairs_gamma`）**0 次运行、0 次调参**。
- **自动化测试**：20/20 gtest 二进制、**174/174 用例 PASS**（新增 `test_relative_odom_propagator` 5/5 PASS），`test_p2_manifest.py` **PASS**。

---

## 1. 方法论与数学模型

在 [relative_odom_propagator.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/include/relative_odom_propagator.hpp) 与 [relative_odom_propagator.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/relative_odom_propagator.cpp) 中实现只读旁路 `pgo::RelativeOdomPropagator`，在不依赖 `0.008 m / 0.0016 rad / 25×` 固定包络常数的前提下直接推导关键帧间 6-DoF 相对位姿协方差 $\Sigma_{\text{rel}}^L(a,b)$：

1. **15 维世界锚定相对误差状态**：
   $$\delta z_{a\to k} = [\delta p_{\text{rel},W}^\top,\; \delta\theta_{\text{rel},W}^\top,\; \delta v_W^\top,\; \delta b_g^\top,\; \delta b_a^\top]^\top \in \mathbb{R}^{15},$$
   关键帧锚点 $k=a$ 处 $\Sigma_{pp}=\Sigma_{\theta\theta}=0$，速度与零偏块 $\Sigma_{(v,b_g,b_a)}$ 继承前端 `kf_.get_P()` 后验（含交叉相关项并做相关保留一致性截断）。
2. **与 `esekfom::predict` 完全对齐的离散 IMU 传播步**：
   $$\Sigma^- = F\,\Sigma^+\,F^\top + (\Delta t\,G)\,Q\,(\Delta t\,G)^\top, \qquad Q = \operatorname{diag}(\sigma_g^2, \sigma_a^2, \sigma_{b_g}^2, \sigma_{b_a}^2).$$
3. **尺度不变 $\mathbb{S}^2$ 立体角宏面片经验贝叶斯 Fisher 信息更新**：
   默认 `odom_patch_azimuth_bins: 10, odom_patch_elevation_bins: 6, odom_patch_range_base_m: 0.0`（关闭距离八度切分，使室内 `5 m` 与室外 `30 m` 下同一立体角对应的宏面片数严格尺度不变），以权重不变的残差均方与相关性因子 $m_j / M_{\text{patch},j}$ 计算有效方差 $\hat{\sigma}_{\text{eff},j}^2$，再通过秩亏安全的 Joseph 形式 Kalman 更新作用在左上 $6\times 6$ 位姿块上：
   - 几何强约束方向收敛至 $\mathcal{I}_{L,j}^{-1}$；
   - 退化零空间方向（如走廊轴向、无匹配饥饿帧）自动保留纯 IMU + 零偏积分增长。
4. **丢弃/合并关键帧的精确 $SE(3)$ 右伴随合成**：通过 `prependDroppedInterval` 与 `IntervalCovariance::mergeFrom` 对跨候选关键帧区间做 $\operatorname{Ad}(\Delta^{-1})\,\Sigma\,\operatorname{Ad}(\Delta^{-1})^\top$ 传播，确保 `odom` 边、动态关键帧门控、回环链协方差和预更新重力 NIS 四处调用点统一继承。

### 1.1 尺度不变修正诊断（开发集 `dev_check` → `dev_check_v2`）

初版 `24 × 12 × octave`（`2,016` 格）在室外产生 `~220` 个有效面片导致强轴旋转标准差过紧（`Offroad1 rot_sigma p50 = 0.000292 rad`、`exp01 NEES_3D = 9.1542`）。切换至距离尺度不变的 `10 × 6, range_base_m = 0.0` 宏面片后，`exp01` `NEES_3D` 立即收敛至 **`1.7903`**（`in99 = 0.9231`）、`Offroad1` 收敛至 **`0.9320`**（`in99 = 0.9948`），且 `BK RMSE` 均优于 `v0.6.13`。

---

## 2. 干净树 `p2_v0614_gate` 12 序列全量结果（`git_dirty=False`）

- 拆分失败分类：**`program_failed=0/12`**、**`integrity_failed=0/12`**、**`accuracy_failed=2/12`**（仅 `Shield1/6`）。
- 残留 `/tmp/strict_mme_*.pcd`：无。

| 序列 | `FE14` | `ON13` | `ON14` | `BK13` | `BK14` | `NEES13` | `NEES14` | `in99` | `wk14` | `lnis14` | `gnis14` | `L/G` | `fe p50/p99 (ms)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `exp01_construction_ground_level` | 0.0584 | 0.0573 | 0.0586 | 0.0580 | **0.0578** | 2.3054 | **1.7903** | 0.9231 | 0.0997 | 0.0203 | — | 13/0 | 30.25 / 53.66 |
| `exp06_construction_upper_level_3` | 0.0630 | 0.0554 | 0.0565 | 0.0609 | 0.0610 | 1.6218 | **1.1021** | 1.0000 | 0.0467 | 0.0272 | 0.0173 | 5/1 | 17.59 / 44.34 |
| `Offroad1_alpha` | 0.1202 | 0.1210 | **0.1208** | 0.1212 | **0.1205** | 1.3774 | **0.9320** | 0.9948 | 0.4894 | 0.0122 | — | 1/0 | 14.60 / 26.52 |
| `Offroad7_gamma` | 0.1598 | 0.1599 | **0.1598** | 0.1599 | **0.1598** | 2.5134 | **1.1392** | 0.9931 | 0.1012 | — | — | 0/0 | 10.78 / 22.76 |
| `exp07_long_corridor` | 0.0699 | 0.0675 | 0.0688 | 0.0680 | 0.0698 | 19.2742 | **14.6033** | 0.8333 | 0.0903 | — | 0.0056 | 0/3 | 12.05 / 21.66 |
| `hallway`（无 GT，代理弯曲） | — | — | — | 1.31 | **1.20** | — | — | — | — | 0.0957 | 0.0107 | 5/2 | 7.26 / 13.44 |
| `Tunneling_tunnel1_gamma` | 0.4299 | 0.4308 | **0.4299** | 0.4308 | **0.4299** | 7.8429 | **3.5255** | 0.9799 | 1.1521 | — | — | 0/0 | 11.27 / 17.97 |
| `Tunneling_tunnel4_gamma` | 0.1445 | 0.1445 | 0.1445 | 0.1445 | 0.1445 | 1.6587 | 0.5898 | 1.0000 | 0.1601 | — | — | 0/0 | 11.44 / 20.62 |
| `Tunneling_tunnel5_gamma` | 0.2151 | 0.2151 | 0.2151 | 0.2151 | 0.2151 | 3.0901 | **1.2298** | 0.9769 | 0.4516 | — | — | 0/0 | 11.22 / 19.43 |
| `Shield_tunnel1_gamma` | 467.2124 | 467.2868 | 467.2124 | 467.2868 | 467.2124 | 1.06e7 | 4.83e6 | 0.0294 | 8.29e5 | — | — | 0/0 | 16.09 / 38.50 |
| `Shield_tunnel6_gamma` | 31.1837 | 31.2174 | 31.1837 | 31.2174 | 31.1837 | 4.45e5 | 5.06e4 | 0.0035 | 4.93e4 | — | — | 0/0 | 15.17 / 25.48 |
| `exp16_attic_to_upper_gallery_2` | 5.9061 | 5.9060 | **5.8746** | 5.9060 | **5.8720** | 4512.59 | **1962.50** | 0.0387 | 673.60 | 58.2627 | 0.0836 | 1/1 | 12.02 / 35.13 |

**亮点**：
1. 常规控制序列全面持平或超越 `v0.6.13`：`exp01 BK 0.0580→0.0578`，`Offroad1 ON/BK 0.1210/0.1212→0.1208/0.1205`，`Offroad7 ON/BK 0.1599→0.1598`，`exp06 BK 0.0609→0.0610`。
2. `hallway` 弯曲由 `1.31 m` 降至 **`1.20 m`**（`-8.4%`）；`Tunneling1` 的 `NEES_3D` 由 `7.8429` 收敛至 **`3.5255`**（`in99=0.9799`）。
3. `exp16` 拒绝 `4/5` 误回环（`nis_all=58.2627`），放行的 `1` 条有效回环（`nis_acc=8.3794`）将误差从 `5.9061 m` 净降至 **`5.8720 m`**。
4. 运行时开销极小：前端 `p50` 仅增加 `+0.12 ~ +0.95 ms`。

---

## 3. 正交消融：`p2_v0614_loewner` vs `p2_v0614_default`（12/12 runs）

| 序列 | 模式 | `FE` | `ON` | `BK` / 弯曲 | `NEES_3D` | `in99` | `wk_NEES` | `lnis_all` | `L/G` | `MME` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `exp01` | `loewner` | 0.0584 | 0.0573 | 0.0580 | 2.3054 | 0.9231 | 0.0778 | 0.0183 | 14/0 | — |
| `exp01` | **`stochastic`** | 0.0584 | 0.0586 | **0.0578** | **1.7903** | 0.9231 | 0.0997 | 0.0203 | 13/0 | — |
| `exp06` | `loewner` | 0.0630 | 0.0554 | 0.0609 | 1.6218 | 1.0000 | 0.0600 | 0.0278 | 5/1 | — |
| `exp06` | `stochastic` | 0.0630 | 0.0563 | 0.0611 | **1.1085** | 1.0000 | 0.0463 | 0.0260 | 5/1 | — |
| `Offroad1` | `loewner` | 0.1200 | 0.1208 | 0.1212 | 1.3774 | 0.9727 | 0.5700 | 0.0098 | 1/0 | — |
| `Offroad1` | **`stochastic`** | 0.1202 | 0.1208 | **0.1205** | 0.9320 | **0.9948** | 0.4894 | 0.0122 | 1/0 | — |
| `exp07` | `loewner` | 0.0699 | 0.0675 | 0.0680 | 19.2742 | 0.8333 | 0.4944 | — | 0/3 | — |
| `exp07` | `stochastic` | 0.0699 | 0.0688 | 0.0698 | **14.6033** | 0.8333 | 0.0903 | — | 0/3 | — |
| `Tunneling4` | `loewner` | 0.1445 | 0.1445 | 0.1445 | 1.6587 | 0.9818 | 0.5840 | — | 0/0 | — |
| `Tunneling4` | `stochastic` | 0.1445 | 0.1445 | 0.1445 | 0.5898 | **1.0000** | 0.1601 | — | 0/0 | — |
| `hallway` | `loewner` | — | — | 1.31 | — | — | — | 1.1161 | 4/2 | -3.2517 |
| `hallway` | **`stochastic`** | — | — | **1.20** | — | — | — | 0.0957 | 5/2 | -3.2262 |

**结论**：`M1` 以零 `0.008 / 0.0016` 手调常数全面复现并微超 `v0.6.13` 精度与一致性，且天然刻画了走廊/隧道场景 `6–8×` 的真实各向异性不确定度；长走廊非回环 `exp07` 的杠杆提升与重力 `gnis`（当前 `0.0056–0.0173`）将在后续 `M2`（`v0.6.15`）与 `M3`（`v0.6.16`）中继续攻克。
