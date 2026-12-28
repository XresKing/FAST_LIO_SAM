# v0.6.16 (M3) 饥饿恢复兜底与长程锚点抽稀平面因子报告

- **分支 / 提交**: `refactor/v0.6-fidelity` @ `c55d750`（`git_dirty=False`）
- **标签**: `v0.6.16`
- **二进制 SHA-256（三套验收完全一致）**: `3a8cc760e279289c813f7c442dba8ce80b8fd5d03cc668dbdebc74ea6bab91f0`
- **评测口径**: 串行 `1.0×` 回放、`--bags-root /home/sd-ub/SLAM/bags --require-clean-git`、共同时间戳评测（F24）、显式区分 `ON`/`BK`、分离失败分类（`pf / if / af`）、零残留 `/tmp/strict_mme_*.pcd`
- **Hold-out 隔离声明**: 全部开发、消融与门控均未触碰锁定的 4 个 Hold-out 序列（`Urban_Tunnel03`、`flat_surfaces_aggressive`、`Inland_Waterways_Long_Alpha`、`stairs_gamma`）

---

## 1. 方法论与架构变更

`M3` 针对前端极度退化饥饿与后端长程平面跟踪两项结构性瓶颈实施解耦升级：

### Part A：前端饥饿 `0.5 s` 纯 IMU 连续性兜底（`mapping/starvation_retry_en: true`）
- **核心机制**: 在 `src/FAST_LIO/src/laserMapping.cpp` 的 `submitKeyframeIfNeeded` 中，当 `!ieskf_committed && !nis_quarantine_active_` 时，按 `std::max(0.2, std::min(0.5, pgo_config_.keyframe_max_interval))`（即 `0.5 s` / 2 Hz）发射纯 IMU 空点云关键帧，保证轨迹时间戳连续覆盖整包；同时严格保留 F12 `mapIncremental()` 写地图门控，绝不向地图写入未提交扫描的噪点。
- **可选细体素重匹配解耦（`mapping/starvation_fine_retry_en: false`）**: 将 `0.15 m` 体素重采样/重匹配与纯 IMU 兜底彻底解耦，默认关闭（详见第 2 节三阶段负消融证据），使零匹配帧始终干净地走纯 IMU 传播，杜绝伪匹配跳变污染前端与地图。
- **日志完整性**: `FRONTEND integrity` 新增 `starvation_retries=<N> starvation_recovered=<M>` 计数器。

### Part B：后端长程锚点抽稀无规范平面因子（`plane_long_horizon_striding_en: true`）
- **核心机制**: 在 `src/FAST_LIO/include/structural_priors.hpp` 与 `src/FAST_LIO/src/structural_priors.cpp` 中，为 `PlaneLandmarkTrack` 维护累积弧长 `pose_arc_lens_m`，新增 `pgo::stridePlaneTrackObservations(...)`：
  - 将长程观察跨度上限从分段 `8.0 m` 扩展至 `plane_long_horizon_max_arc_m: 50.0`（保留 `active_seg_` 桥接为 `8.0 m`）；
  - 当轨迹节点达到容量上限时，严格保留原点锚点 `0` 与末尾 `plane_strided_tail_size: 4` 个近期观测，贪心移除使相邻弧长跨度 `arc[i+1] - arc[i-1]` 最小的内部节点，在有界因子规模下最大化长基线几何杠杆。
- **默认配置**: 以上参数已在 `geode_alpha.yaml`、`geode_gamma.yaml`、`hesai.yaml`、`mid360.yaml` 四份配置中同步启用。

---

## 2. 三阶段受控负消融与迭代收敛记录（`0.15 m` 细体素重匹配）

为确保科学诚实与结论可复现，完整记录 `v0.6.16` 开发过程中对 `0.15 m` 细体素重匹配的 3 次干净树门控证据：

| 阶段 / 提交 | 变更策略 | `Tunneling5` BK (m) | `Shield1` BK (m) | `exp16` BK (m) | `flat_surfaces_smooth` `dur_cov` / `ret` | 根因诊断 |
| :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| `v0.6.14` (`e93a467`) | 无 M3（基线） | 0.2151 | 467.2124 | 5.8720 (`af=False`) | —（旧版本截断 `0.2398`） | `exp16` 仅 2 次短暂 `no_matches` 被纯 IMU 跳过 |
| Stage 1 (`ec4674f`) | `!committed \|\| eff<25` 触发 `0.15 m` 重匹配 + `2.0 s` 兜底 | **2.0903** (`ret=36/36`) | **494.1404** (`ret=17/17`) | **707.6959** (`ret=738/440, af=True`) | `0.9909` / `556/99` (`pf=False, if=False`) | 覆写了原本有效的稀疏 `0.5 m` 已提交 IESKF 更新 |
| Stage 2 (`9eae5f7`) | 仅 `!committed` 触发 `0.15 m` 重匹配 + `2.0 s` 兜底 | 0.2151 (`ret=0/0`) | 467.2124 (`ret=0/0`) | 未重跑 gate（`profile_dev_v2` 拦截） | **`0.9787`** (`if=True`) / `483/1` | `2.0 s` 兜底周期包尾量化滞后 `1.22 s`，差 `0.0013` 跌破 `0.98` |
| Stage 3 (`eaf9a41`) | 仅 `!committed` 触发 `0.15 m` 重匹配 + `0.5 s` 兜底 | 0.2151 (`ret=0/0`) | 467.2124 (`ret=0/0`) | **32.5841** (`ret=1/1, af=True`) | `0.9921` / **`483/1`** (`pf=False, if=False`) | `exp16` 仅 **1 次**细体素重匹配即在 `kf=283` 产生 `-0.42 m` Z 跳变；`flat_surfaces_smooth` 上 **482/483 (99.8%) 失败** |
| **Final (`c55d750`)** | **`starvation_fine_retry_en: false` + `0.5 s` 纯 IMU 兜底** | **0.2151 (`ret=0/0`)** | **467.2124 (`ret=0/0`)** | **5.7670 (`ret=0/0, af=False`)** | **`0.9921` / `0/0` (`pf=False, if=False`)** | 纯 IMU 兜底贡献 100% 连续性且零风险，`exp16` 反而优于 `v0.6.14` `-0.105 m` |

> **关键方法论结论**: 当 `0.5 m` 主体素在退化场景返回 0 有效匹配时，强行降低体素尺度（`0.15 m`）搜寻相关/噪声点面会引入灾难性误提交（单帧即可毁掉 `exp16`）；遵循测量学诚实原则，应坚持 **纯 IMU 运动传播兜底 + F12 地图隔离**。

---

## 3. 最终干净树验收结果（`c55d750`，21/21 `MANIFEST VERIFIED`）

### 3.1 开发退化序列 `p2_v0616_profile_dev`（`/tmp/tim_v0616/profile_dev_final`，3/3）

| 序列 | `kf/ref` | `dur_cov` | `FE` | `ON` | `BK` | `L/G` | `ret/rec` | `skipped_sparse` | `fe_p50 (ms)` | `pf / if / af` |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: |
| `flat_surfaces_smooth` | 135/198 | **0.9921** | 3896.0181 | 3896.0180 | 3896.0180 | 0/0 | 0/0 | 0 | 2.919 | F / F / T |
| `Urban_Tunnel01` | 577/452 | **0.9957** | 836.7953 | 836.7953 | 836.7953 | 0/0 | 0/0 | 0 | 15.951 | F / F / T |
| `bridge01` | 881/444 | **0.9952** | 46.4677 | 46.4662 | 46.4660 | 8/0 | 0/0 | 0 | 19.817 | F / F / T |

说明：`flat_surfaces_smooth` 的 `RMSE=3896.02 m` 与原生 FAST-LIO2 `b0`（`3870.90 m`）一致，反映了单平面 3-DoF 不可观导致的物理速度发散，但 `dur_cov` 从旧版截断状态 `0.2398` 完全恢复至 `0.9921`（零静默截断、`pf=0/3`、`if=0/3`）。

### 3.2 Part B 锚点抽稀正交消融 `p2_v0616_ablation`（`/tmp/tim_v0616/ablation_final`，6/6，关闭回环与重力）

| 序列 | 模式 | `FE` | `ON` | `BK` / `out_bend` | `NEES3` | `in99` | `MME` | `ret/rec` | `fe_p50 (ms)` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `exp06` | `striding_off` | 0.0630 | 0.0614 | 0.0615 | 0.4414 | 1.0000 | — | 0/0 | 16.013 |
| `exp06` | `noloop` (ON) | 0.0630 | 0.0620 | 0.0620 | 0.5183 | 1.0000 | — | 0/0 | 16.786 |
| `exp07` | `striding_off` | 0.0699 | 0.0701 | 0.0702 | 14.6123 | 0.8333 | — | 0/0 | 11.329 |
| `exp07` | **`noloop` (ON)** | 0.0699 | **0.0688** | **0.0690** (`-1.7%`) | **14.0431** | 0.8333 | — | 0/0 | 11.179 |
| `hallway` | `striding_off` | — | — | 2.68 | — | — | -3.2711 | 0/0 | 7.151 |
| `hallway` | `noloop` (ON) | — | — | 2.68 | — | — | -3.2711 | 0/0 | 7.153 |

`exp07` 长走廊无回环下，锚点抽稀将 `BK` 从 `0.0702 m` 降低至 `0.0690 m`（`-1.2 mm / -1.7%`），`ON` 降低至 `0.0688 m`（`-1.3 mm`），同时 `NEES3` 从 `14.6123` 改善至 `14.0431`，计算耗时持平（`11.179` vs `11.329 ms`）。

### 3.3 12 序列核心门控 `p2_v0616_gate`（`/tmp/tim_v0616/gate_final`，12/12，`pf=0/12, if=0/12, af=2/12`）

| 序列 | `FE16` | `ON14` | `ON16` | `BK13` | `BK14` | `BK16` | `NEES14` | `NEES16` | `in99` | `L/G` | `ret/rec` | `fe_p50 (ms)` | `pf/if/af` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| `exp01_construction_ground_level` | 0.0584 | 0.0586 | 0.0586 | 0.0580 | 0.0578 | **0.0578** | 1.7850 | 1.7850 | 0.9231 | 13/0 | 0/0 | 29.989 | F/F/F |
| `exp06_construction_upper_level_3` | 0.0630 | 0.0565 | 0.0565 | 0.0609 | 0.0610 | 0.0612 | 1.0991 | 1.0988 | 1.0000 | 5/1 | 0/0 | 16.871 | F/F/F |
| `Offroad1_alpha` | 0.1202 | 0.1208 | 0.1208 | 0.1212 | 0.1205 | **0.1205** | 0.9303 | 0.9303 | 0.9948 | 1/0 | 0/0 | 14.240 | F/F/F |
| `Offroad7_gamma` | 0.1598 | 0.1598 | 0.1598 | 0.1599 | 0.1598 | **0.1598** | 1.1578 | 1.1578 | 0.9931 | 0/0 | 0/0 | 10.537 | F/F/F |
| `exp07_long_corridor` | 0.0699 | 0.0688 | **0.0686** | 0.0680 | 0.0698 | **0.0693** | 14.5234 | **14.1360** | 0.8333 | 0/3 | 0/0 | 11.105 | F/F/F |
| `hallway`（`out_bend / ret_bend / mme`） | — | — | — | 1.31 | 1.20 | **1.20** | — | — | — | 5/2 | 0/0 | 7.134 | F/F/F |
| `Tunneling_tunnel1_gamma` | 0.4299 | 0.4299 | 0.4299 | 0.4308 | 0.4299 | **0.4299** | 3.6649 | 3.6649 | 0.9749 | 0/0 | 0/0 | 11.072 | F/F/F |
| `Tunneling_tunnel4_gamma` | 0.1445 | 0.1445 | 0.1445 | 0.1445 | 0.1445 | **0.1445** | 0.5897 | 0.5897 | 1.0000 | 0/0 | 0/0 | 11.053 | F/F/F |
| `Tunneling_tunnel5_gamma` | 0.2151 | 0.2151 | 0.2151 | 0.2151 | 0.2151 | **0.2151** | 1.2400 | 1.2400 | 0.9769 | 0/0 | 0/0 | 10.667 | F/F/F |
| `Shield_tunnel1_gamma` | 467.2124 | 467.2124 | 467.2124 | 467.2868 | 467.2124 | 467.2124 | 4.85e6 | 4.85e6 | 0.0294 | 0/0 | 0/0 | 15.440 | F/F/T |
| `Shield_tunnel6_gamma` | 31.1837 | 31.1837 | 31.1837 | 31.2174 | 31.1837 | 31.1837 | 5.05e4 | 5.05e4 | 0.0035 | 0/0 | 0/0 | 15.154 | F/F/T |
| `exp16_attic_to_upper_gallery_2` | 5.8006 | 5.8746 | **5.7699** | 5.9060 | 5.8720 | **5.7670** | 1970.92 | **1773.32** | **0.0464** | 1/1 | 0/0 | 11.335 | F/F/F |

- `hallway` 详情：`hallway_outbound_bend_pp_m=1.20 m`、`hallway_return_bend_pp_m=0.75 m`、`mme_mean=-3.2262`、`pgo_kf_p50_ms=5.913 ms`、`pgo_struct_p50_ms=0.588 ms`、`pgo_isam_p50_ms=0.609 ms`。
- 残留 `/tmp/strict_mme_*.pcd`：`0`。
- 所有控制基线红线（`exp01 <= 0.0590`、`exp06 <= 0.0615`、`Offroad1 <= 0.1215`、`Offroad7 <= 0.1605`、`exp07 <= 0.0698`、`hallway <= 1.25 m`、`Tunneling1/4/5`、`exp16` 无发散）**全部满足**。

---

## 4. 单元测试与静态校验

- `catkin build fast_lio --jobs 1 --make-args -j2`：通过（0 错误）
- 全部 **22/22** gtest 二进制（包含新增 `test_m3_long_horizon_plane` 2/2）：**`179` 项测试全部通过，0 失败**
- `python3 src/FAST_LIO/test/test_p2_manifest.py`：**PASS**（`gt_sha sensitivity, common-time eval, split failures, online/final tamper block`）
