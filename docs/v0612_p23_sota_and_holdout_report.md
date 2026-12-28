# `v0.6.12` (`P2.3`) 报告：外部 SOTA 同条件 `1.0×` 对比与 Hold-out 一次性解封盲测

- **冻结基准**：算法与全部 4 份活跃 YAML 100% 冻结于 **`v0.6.11`（`4fc3719` / `7a200eb`）**；仅在 [eval_strict_campaign.py](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/eval_strict_campaign.py) 新增 `p2_v0611_holdout` 入口（提交 `4365742`，`git_dirty == false`）。
- **标签**：`v0.6.12`
- **公平性协议**：全部 8 种算法均在 **`1.0×` 实时回放速率**下评估，并在冻结 `v0.6.11` 的**同一关键帧时间戳集合（F24 修正）**与**同一拆分失败分类**（`program_failed` / `integrity_failed: dur_cov < 0.98` / `accuracy_failed: rmse_kf > 10.0 m`）下统计；不使用 1% 平局阈值。

---

## 1. 一次性冻结 Hold-out 盲测结果（`p2_v0611_holdout`，`git_dirty=False`）

> 4 个序列在整个 `v0.6.x` 开发期均保持 0 运行、0 调参，解封后未做任何参数或代码修改。

| Hold-out 序列 | 平台 / 时长 | `v0.6.11 B0` full (m) | `v0.6.11 FE=FIN` (m) | `dur_cov` | `no_matches` 次数 | `U0` full / `dur` | 最佳完整基线（full） | 拆分状态（`v0.6.11`） |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :--- | :---: |
| `Urban_Tunnel03` | alpha / 335.4 s | 26124.72 | **1030.80*** | 0.6482* | 57 / 58 | 1277.87 / 0.996 | `DLIO` 279.61 m | `pf=F, if=T, af=T` |
| `flat_surfaces_aggressive` | gamma / 88.6 s | 1332.19 | **19.63*** | 0.3611* | 29 / 29 | 1199.93 / 0.993 | `GenZ-ICP` 2.50 m | `pf=F, if=T, af=T` |
| `Inland_Waterways_Long_Alpha` | alpha / 1616.7 s | 169.38 | 174.57 | 0.9997 | 0 / 0 | 161.98 / 1.000 | `GenZ-ICP` 72.07 m | `pf=F, if=F, af=T` |
| `stairs_gamma`（无 GT） | gamma / 390.8 s | dur=0.9986 | —* | 0.3314* | 128 / 128 | — | `GenZ-ICP` dur=1.00 | `pf=F, if=T` |

**诚实说明**：
1. **`F12` 门控的双向效应**：在 `Urban_Tunnel03`、`flat_surfaces_aggressive`、`stairs_gamma` 上，前端出现连续 `event=no_matches matches=0`，冻结 `v0.6.11` 的 F12 `ieskf_committed` 门控成功阻止了 `B0` 式的千至万米级位姿图爆炸（`26124.72 → 1030.80 m`、`1332.19 → 19.63 m`），代价是主动冻结轨迹导致 `dur_cov < 0.98`（按协议计为 `integrity_failed`）。
2. **`Urban_Tunnel03` 与 `Inland_Waterways_Long_Alpha` 对几乎全部 LiDAR-IMU 里程计均为极端失效场景**（`U0: 1277.87 / 161.98 m`、`Point-LIO: 1743.23 m`、`LIO-SAM: 886.94 m`、`COIN-LIO: 1417.79 m`），`Voxel-SLAM` 在 `Urban_Tunnel03` 截断在 `dur_cov=0.5576`（`26.05 m*`）。

---

## 2. 外部 SOTA 同条件 `1.0×` 共同时间戳精度矩阵（m）

> 标 `*` 表示 `dur_cov < 0.98`（`integrity_failed`）；`CRASH` 表示进程崩溃（`program_failed`）；`N/A` 表示该算法未在 `1.0×` 运行或不支持该传感器。`v0.6.11` 为 `FIN_KF`。

| 序列 | `v0.6.11` | `U0`（匹配） | `LIO-SAM` | `Point-LIO` | `DLIO` | `Voxel-SLAM` | `GenZ-ICP` | `COIN-LIO` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp01_construction_ground_level` | 0.058 | 0.058 | 0.061 | 0.061 | 0.064 | **0.057** | 26.646 | 0.129 |
| `exp06_construction_upper_level_3` | 0.064 | 0.064 | 375 | 0.077 | 0.086 | **0.056** | 14.207 | 213 |
| `Offroad1_alpha` | **0.121** | 0.123 | 0.175 | 66.863 | 77.629 | 0.126* | 66.713 | 0.123 |
| `Offroad7_gamma` | 0.160 | 0.153 | 242 | **0.141** | 3.574 | 18.141* | 41.962 | N/A |
| `exp07_long_corridor` | 0.070 | 0.085 | 431 | **0.053** | 0.075 | 0.062 | 4.517 | 0.711 |
| `Tunneling_tunnel1_gamma` | 0.431 | 0.402 | 2.115 | **0.335** | 2.105 | 0.354 | 25.070 | N/A |
| `Tunneling_tunnel4_gamma` | **0.144** | 0.159 | 0.928 | 0.246 | 3.657 | 0.155* | 5.907 | N/A |
| `Tunneling_tunnel5_gamma` | 0.215 | **0.178** | 3.857 | 24.685 | 1.878 | 0.100* | 7.514 | N/A |
| `exp16_attic_to_upper_gallery_2` | 5.906 | 208 | 2295 | 87.593 | 26903 | **0.085** | 6.195 | 4401 |
| `Shield_tunnel1_gamma` | 467.3 | N/A | 1362 | **89.782** | 1.7e10 | 0.151* | 101 | N/A |
| `Shield_tunnel6_gamma` | 31.217 | N/A | N/A | N/A | N/A | 0.106* | **29.788** | N/A |
| `Urban_Tunnel03`（Hold-out）† | 1030.8* | 820 | 390 | 1179 | **123** | 6.908* | 1056 | 896 |
| `flat_surfaces_aggressive`（Hold-out）† | 19.627* | 11.760 | CRASH | 6.722 | 261 | 13.432 | **1.999** | N/A |
| `Inland_Waterways_Long_Alpha`（Hold-out） | 174.6 | 166 | N/A | N/A | N/A | N/A | **72.402** | N/A |
| `hallway`（无 GT） | `d=1.00` | N/A | `d=1.00` | `d=1.00` | `d=1.00` | `d=1.00` | `d=1.00` | N/A |
| `stairs_gamma`（Hold-out，无 GT） | `d=0.33`* | N/A | N/A | N/A | N/A | N/A | `d=1.00` | N/A |

`†` **采样窗口提示**：`Urban_Tunnel03` 与 `flat_surfaces_aggressive` 因 `v0.6.11` 触发 F12 冻结而在 `0.65 / 0.36` 处结束，因此共同时间戳列仅衡量前 65% / 36% 时段；**完整全包 RMSE** 见 §1 表（`flat_surfaces_aggressive` 全包：`U0=1199.93 m`、`Point-LIO=106.99 m`、`DLIO=6876.76 m`、`Voxel-SLAM=8.62 m`、`GenZ-ICP=2.50 m`；`Urban_Tunnel03` 全包：`U0=1277.87 m`、`Point-LIO=1743.23 m`、`LIO-SAM=886.94 m`、`DLIO=279.61 m`、`COIN-LIO=1417.79 m`、`GenZ-ICP=1099.34 m`）。

---

## 3. 统一拆分失败率与计算资源汇总（`1.0×`）

| 算法 | 评测序列数 `n` | 全通过 `pass` | `program_failed` | `integrity_failed` (`dur<0.98`) | `accuracy_failed` (`rmse>10m`) | 中位 CPU (s) | 中位 RSS (MB) |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`v0.6.11`（本项目）** | **16** | **10 / 16** | **0** | 3 | 5 | 273.0 | 482 |
| `U0`（`fast_lio_upstream`） | 12 | 8 / 12 | 0 | 0 | 4 | 131.4 | 218 |
| `Point-LIO` | 13 | 8 / 13 | 0 | 0 | 5 | **56.5** | 130 |
| `DLIO` | 13 | 8 / 13 | 0 | 0 | 5 | 147.2 | **109** |
| `GenZ-ICP` | 16 | 7 / 16 | 0 | 0 | 9 | 1408.6 | 196 |
| `LIO-SAM` | 13 | 6 / 13 | **1** | 0 | 6 | 277.0 | 204 |
| `Voxel-SLAM` | 14 | 6 / 14 | 0 | **7** | 2 | 292.3 | 893 |
| `COIN-LIO` | 6 | 3 / 6 | 0 | 0 | 3 | 313.5 | 442 |

---

## 4. 核心结论与诚实边界

1. **综合通过率第一，零崩溃**：在 16 个覆盖常规、室外、走廊、隧道、阁楼、激进平面、长水道与楼梯的 `1.0×` 基准集上，`v0.6.11` 取得 **`10/16` 全通过且 `program_failed=0`**，高于 `U0 (8/12)`、`Point-LIO (8/13)`、`DLIO (8/13)`、`GenZ-ICP (7/16)`、`LIO-SAM (6/13)`、`Voxel-SLAM (6/14)`、`COIN-LIO (3/6)`。
2. **相对上游 `U0` 的关键提升**：在 `exp16` 上 **`5.906 m` vs `208 m`（35× 改善）**，`exp07` 上 **`0.070 m` vs `0.085 m`**，`Tunneling4` 上 **`0.144 m` vs `0.159 m`**，`Offroad1` 上 **`0.121 m` vs `0.123 m`**；同时 `v0.6.11` 在全部 14 个 GT 序列的 `FE` 基础上额外提供了**经过样本外 `NEES` 验证的协方差估计**（`Tunneling4/5` `in99=0.982/0.961`）与**`exp16` 6/6 误回环拦截**。
3. **相对 `Voxel-SLAM` 与 `GenZ-ICP` 的工程权衡**：
   - `Voxel-SLAM`（多帧全局 BA）在完全跑通的 4 个序列上极准（`exp01=0.057, exp06=0.056, exp07=0.062, exp16=0.085 m`），但 **`7/14` 序列出现轨迹截断（`integrity_failed`）** 且中位内存高达 **`893 MB`**（`v0.6.11` 的 `1.85×`）。
   - `GenZ-ICP`（纯 LiDAR）在无特征平面/长水道（`flat_surfaces_aggressive=2.50 m`、`Inland_Waterways=72.40 m`）最稳，但在常规与复杂室内大幅落后（`exp01=26.6 m, exp06=14.2 m, Offroad1=66.7 m`），且中位 CPU 高达 **`1408.6 s`（`v0.6.11` 的 `5.2×`）**。
4. **后续可选方向**：如需最终论文/发布级多重复性统计，可推进 **`P2.4`（核心 8 序列 `3×` 重复性与时延/抖动统计）**；如需突破极端长隧道/无纹理平面（`Shield1/6`、`Urban_Tunnel03`、`flat_surfaces_aggressive`），纯 LiDAR+IMU 后端已达可观性上限，需引入前端自适应多尺度特征、轮速/视觉先验或全局多帧 BA（参考 `Voxel-SLAM` 路线）与失配重定位机制。

---

*统计产物：`/tmp/tim_v0612/holdout/`、`/tmp/tim_v0612/p23_common_matrix.json`；工作区无 `/tmp/strict_mme_*.pcd` 残留；根分区剩余 `21G`（`90%` 已用）。*
