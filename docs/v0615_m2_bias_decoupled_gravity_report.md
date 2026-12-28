# M2 里程碑报告：`v0.6.15` — $\mathbb{S}^2$ 切空间零偏解耦重力因子与可观测性边界验证

- **分支**: `refactor/v0.6-fidelity`
- **基线**: `v0.6.14` (`e93a467`)
- **关键提交**: `a445682` (v1 4-DoF), `4e074d1` (v2 原始 IMU 耦合 2-DoF), `428766d` (v3 恢复 $\mu_{\text{att}}$ 门控)
- **发布默认配置**: `gravity_bias_decouple_en: false`（完整代码、单元测试与消融模式均保留在开关后供复现与论文负消融引用；默认运行时路径与已通过 12/12 门禁的 `v0.6.14` 完全一致，实现零回退）

## 1. 方法设计与合成验证

在 `structural_priors.hpp/.cpp` 中实现了精确耦合的 2-DoF $\mathbb{S}^2$ 切空间零偏解耦重力因子 `pgo::BiasDecoupledGravityFactor`（节点 `gtsam::Symbol('g', session_id)`，类型 `gtsam::Vector2`）：

$$g_W(b_{\text{tilt}}) = \frac{g_{\text{ref}}^W - M_W b_{\text{tilt}}}{\|g_{\text{ref}}^W - M_W b_{\text{tilt}}\|}, \quad M_W = R_0 B_{\text{body}}, \quad e(T_{WL}, b_{\text{tilt}}) = B_{\text{body}}^\top \big(R_{WL}^\top g_W(b_{\text{tilt}}) - \tilde{g}_L\big) + b_{\text{tilt}}.$$

此外在 `GravityObservation` 中新增无前端 `state_point_.ba` 减除污染的原始静止加速度向量 `raw_acceleration_lidar`。

### 合成单元测试（`21/21` 二进制、`177` 用例、`test_p2_manifest.py` 全过）
`test_bias_decoupled_gravity` (`3/3` PASS)：
1. `AnalyticalJacobiansMatchNumericalDerivatives`: 解析雅可比 $H_1 \in \mathbb{R}^{2\times 6}$、$H_2 \in \mathbb{R}^{2\times 2}$ 与 GTSAM 有限差分误差 `< 1e-8`。
2. `StraightLineWithConstantTiltBiasHasZeroZBending`: 100 m 直线 + $1.5^\circ$ 常值倾角偏置下，传统 `Pose3AttitudeFactor` 拉偏 `> 1.0 m`，耦合 2-DoF 解耦因子 Z 偏置 `< 1 mm`。
3. `UTurnRecoversTiltBiasAndStraightensPitchBend`: 200 m 180° 往返折返 + 平滑俯仰漂移（~3.0 m 下垂）下，世界重力恢复误差 `< 0.25°`、`b_tilt` 恢复误差 `< 0.25°`，俯仰弯曲压平 `> 70%`。

## 2. 原始数据包取证发现（关键科学贡献）

对 `hallway.bag` 与 `exp06` 的原始 IMU 话题进行离线核查，揭示了三项根本物理事实：

1. **前端 `state_point_.ba` 共源污染**: `laserMapping.cpp` 中传统路径减去了随时间漂移的 `gravity_metrics_.ba`。在 `hallway` 上该项漂移高达 `+0.20 m/s²`（约 `1.2°`），使终点静止帧 `kf=874` 的重力误差从原始 IMU 的 `0.29°` 恶化至 `1.24°`（且在 `kf=671` 反向）；在 `exp06` 上漂移 `+0.13 m/s²`，使 `kf=338` 误差从原始 `0.25°` 恶化至 `1.06°`。原始 `exp06` 数据则呈现出教科书级的 `0.91°` 常值机体安装倾角偏置。
2. **稀疏静止采样与持续行走走廊的物理边界**: `hallway` 去程弯曲指标 `hallway_outbound_bend_pp_m`（`y ∈ [-18, 10], x ∈ [-180, 0]`）主要跨越 `kf=130..500`，该段为 `~1.03 m/s` 连续行走，**不存在任何静止关键帧**；全段 875 个关键帧中仅 `kf=130` 与 `kf=671` 同时满足静止与 $\mu_{\text{att}} \le 15$。
3. **Cramér-Rao 信息主导性**: 在非退化场景（`exp01`: $\mu_{\text{att}} = 287\text{–}1744$、`Offroad1`: $\mu_{\text{att}} = 12898\text{–}60132$）上，激光旋转估计精度显著高于手持 MEMS 加速度计静止噪声（`0.5°–1.0°`）。无条件放开 $\mu_{\text{att}}$ 门控并紧化静止重力必然拉偏高精度激光轨迹。

## 3. 三轮干净树正交消融结果（45/45 `MANIFEST VERIFIED`，串行 `1.0×`）

输出目录：`/tmp/tim_v0615/ablation` (v1 @ `a445682`), `/tmp/tim_v0615/ablation_v2` (v2 @ `4e074d1`), `/tmp/tim_v0615/ablation_v3` (v3 @ `428766d`)。

| 序列 | `g_off` | `g_static_old` (`v0.6.13` $\mu$-缩放 8–12°) | v1 (4-DoF, `ba`-sub, $\mu\le 15$, 1.5°) | v2 (2-DoF, raw, 无 $\mu$ 门控, 0.5°) | v3 (2-DoF, raw, $\mu\le 15$, 1.0°) |
|---|---:|---:|---:|---:|---:|
| `exp01` BK (m) | **0.0584** (G=0) | **0.0584** (G=0) | **0.0584** (G=0) | 0.0629 (G=14, gnis=0.233) | **0.0584** (G=0) |
| `Offroad1` BK (m) | **0.1202** (G=0) | **0.1202** (G=0) | **0.1202** (G=0) | 0.1226 (G=2, gnis=0.924) | **0.1202** (G=0) |
| `exp06` BK / ON (m) | 0.0630 / 0.0630 | **0.0626** / 0.0621 (G=1, gnis=0.017) | 0.0635 / 0.0609 (G=1, gnis=0.075) | 0.0631 / 0.0625 (G=7, gnis=0.088) | 0.0629 / 0.0620 (G=1, gnis=0.033) |
| `exp07` BK / ON (m) | 0.0699 / 0.0699 | 0.0699 / 0.0693 (G=3, gnis=0.002) | **0.0688** / 0.0667 (G=3, gnis=0.026) | 0.0778 / 0.0857 (G=6, gnis=0.156) | 0.0714 / 0.0939 (G=3, gnis=0.042) |
| `hallway` 无回环 out_bend (m) | **2.68** (G=0) | 2.83 (G=2, gnis=0.011) | 3.48 (G=2, gnis=0.050) | 2.70 (G=4, gnis=0.195) | 3.59 (G=2, gnis=0.038) |

### 关键结论
- 原始 IMU + 耦合 2-DoF 确实将 `grav_nis_mean` 提升了 `5×–82×`（`exp06: 0.017→0.088`, `exp07: 0.002→0.156`, `hallway: 0.011→0.195`），验证了 `ba` 解耦与 2-DoF 参数化理论正确。
- 然而在 **稀疏静止采样** 条件下，没有任何纯静止重力紧化配置能够在不损害常规控制序列（`exp01`/`Offroad1`/`exp07`）的前提下压平 `hallway` 连续行走段（`kf=130..500`）的无回环弯曲（`2.68 m`）。
- 因此 `v0.6.15` 诚实地将 `gravity_bias_decouple_en` 默认置为 `false`，将上述负消融证据与可观测性边界定理归档，避免为了单一指标而破坏常规底线；后续 `M3` (`v0.6.16`) 将通过**连续运动中的长程锚点抽稀无规范 Schur 平面因子**与**前端饥饿多尺度无损重试**攻克真正的精度与鲁棒性瓶颈。
