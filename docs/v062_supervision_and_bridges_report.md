# `v0.6.2` (P1.1 Three-Quantity Supervision & P1.2 3-Condition Bridge Admission) Report

> Status: **VERIFICATION COMPLETE — NOT COMMITTED / NOT TAGGED** (pending planner review of `hallway` / `exp06` / `T4` trade-offs below).
> Environment: Branch `refactor/v0.6-fidelity` (based on `v0.6.1` / `a5eca0a`), `1.0×` replay, `/tmp/tim_v062/core`, `20G` free on `/dev/nvme0n1p10` (`91%` used).

## 1. Summary of `v0.6.2` Changes
- **P1.1 Three-quantity supervision & 5-state regime classifier**:
  - [pgo_measurements.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pgo_measurements.hpp): added `SupervisionRegime` (5 states), `SupervisionConfig`, `GeometrySnapshot` read-only metadata (`mean_residual_m`, `inlier_ratio`, `meas_trust_score`, `regime`), and `classifySupervisionRegime()`.
  - [laserMapping.hpp](file:///home/sd-ub/SLAM/fastlio_ws/include/laserMapping.hpp), [laserMapping.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/laserMapping.cpp): populated `feats_down_size`, `mean_residual_m`, `inlier_ratio`, and `regime` in `finalizeGeometryAnalysis()`; wired all 14 new ROS params under `pgo_backend/`. Frontend IESKF remains untouched (`B1 == B0` unaffected).
- **P1.2 3-condition bridge admission & co-source conservative scaling**:
  - [plane_registration.hpp](file:///home/sd-ub/SLAM/fastlio_ws/include/plane_registration.hpp), [plane_registration.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/plane_registration.cpp): implemented `applyBridgeConsistencyGate()` (subspace $\chi^2$ innovation test against local graph prior in $\mathrm{span}(W_r)$ plus local odometry rotation/translation sanity bounds).
  - [structural_priors.hpp](file:///home/sd-ub/SLAM/fastlio_ws/include/structural_priors.hpp), [structural_priors.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/structural_priors.cpp): replaced single-scalar `min_mu <= cutoff` gating with `DegradedHighTrust` regime gating (planes & cylinders) when `enable_three_quantity_gate=true`; applied `plane_cosource_sigma_scale=2.0` and `bridge_cosource_sigma_scale=2.0`; wired 3-condition bridge gate (`rank + consistency + gain`) and tracked `reg_rejected_consistency`.
  - [pose_graph.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.cpp): appended trailing column `reg_rejected_consistency` to `pgo_final.csv`.
- **Platform YAMLs & eval script**: updated all 4 active YAMLs (`hesai.yaml`, `geode_gamma.yaml`, `geode_alpha.yaml`, `mid360.yaml`) and added 4-arm bridge ablation part `p1_v062_core` (18 runs @ `1.0×`) to [eval_strict_campaign.py](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/eval_strict_campaign.py).

## 2. Build & Unit Tests
- `catkin build -j 4 fast_lio` + `--make-args tests`: **PASS** (zero compiler warnings in modified files; only pre-existing `preprocess.h:60` deprecation).
- **15 / 15 gtest binaries, 140 / 140 tests PASSED (0 failures)**:
  - New suite [test_p1_supervision_and_bridges.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/test/test_p1_supervision_and_bridges.cpp): **6/6**
  - `test_pgo_measurements`: **39/39** (updated `ConfigHygiene` for 4 active platform YAMLs and `TroM4Lite` trailing CSV column `reg_rejected_consistency`)
  - Remaining 13 suites: **95/95**

## 3. Side-by-Side `v0.6.1` vs `v0.6.2` (`p1_v062_core`, `1.0×`, `noloop`)

**Global sanity checks**: **`18 / 18` `valid=True, fail=0`**, **`0` `mu_att > 50` gravity insertions**, **`0` GICP calls**, **`kf_p50 = 2.9–6.0 ms`**.

| Sequence | `v0.6.1 B0` | `v0.6.1 noloop` | `v0.6.2 nobridge` | `v0.6.2 rank_only` | `v0.6.2 rank_gain` | **`v0.6.2 noloop`** | `v0.6.2 noloop` Δ vs `v0.6.1 noloop` | `reg acc/att (lr,lg,cs)` | `grav ins/tot (max μ)` | `ff / no` | `tilt (°)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `Offroad1_alpha` | 0.1172 | 0.1261 | — | — | — | **0.1200** | **−4.8%** *(beats U0=0.1217)* | 0/0 (0,0,0) | 0/954 (-) | 955 / **1** | 0.00 |
| `exp01` | 0.0596 | 0.0623 | — | — | — | **0.0583** | **−6.4%** *(beats B0=0.0596)* | 0/0 (0,0,0) | 0/520 (-) | 563 / 22 | 0.00 |
| `exp06` | 0.0648 | 0.1133 | 0.0833 | — | — | **0.0795** | **−29.8%** *(bridge helps)* | 2/2 (0,0,0) | 14/340 (36.6) | 719 / 169 | 0.55 |
| `exp07` | 0.0710 | 0.1104 | **0.0702** | 0.0704 | 0.0704 | **0.0704** | **−36.2%** *(beats B0=0.0710)* | 9/15 (6,0,0) | 31/299 (48.4) | 1065 / 296 | 0.19 |
| `Tunneling4` | 0.1420 | 0.3428 | **0.1560** | 0.4920 | 0.4920 | **0.1908** | **−44.3%** *(−61.2% vs rank)* | 22/27 (2,0,**3**) | 20/488 (46.7) | 1475 / 470 | 6.36 |
| `Tunneling5` | 0.2382 | 0.2644 | 0.4215 | — | — | **0.3105** | +17.4% *(−26.3% vs nobridge)* | 16/19 (0,0,**3**) | 10/459 (49.6) | 1443 / 443 | 2.08 |
| `hallway` *(bend m)* | 2.76 | **0.74** | 1.32 | 1.63 | 1.63 | **1.63** | +120.3% *(still −40.9% vs B0)* | 18/18 (0,0,0) | 55/876 (47.0) | 2548 / 556 | — |

\* `hallway` reports outbound bend peak-to-peak (m). All other sequences report independent SE(3) RMSE (m). `reg_rejected_chi2 = 0` on all 18 runs.

## 4. Gate Verdicts & Key Scientific Findings

| Gate | Verdict | Evidence |
| :--- | :---: | :--- |
| 15/15 gtests, 140/140 tests pass | **PASS** | 0 failures, zero compiler warnings in modified files |
| `18/18` `valid=True, fail=0`, `0` GICP, `0` `mu>50` grav | **PASS** | All checks clean; `kf_p50 = 2.9–6.0 ms` |
| `Offroad1` (`<= 0.122 m`) | **PASS** | **`0.1200 m`** (`no=1`, `tilt=0.00°`, `front==back`) |
| `exp01` (`<= 0.060 m`) | **PASS** | **`0.0583 m`** (`no=22`, `tilt=0.00°`, beats `B0`) |
| `exp07` (`<= 0.075 m`) | **PASS** | **`0.0704 m`** (`nobridge=0.0702 m`, beats `B0`) |
| `exp06` (`<= 0.072 m`) | **MISS (large drop)** | `0.1133 → 0.0795 m` (−29.8%); `grav=14/340` (`max μ=36.6`) |
| `Tunneling4` (`<= 0.18 m`) | **MISS (large drop)** | `0.3428 → 0.1908 m` (−44.3%); `rank_only=rank_gain=0.4920 m` vs consistency gate `cs=3` **`0.1908 m`** |
| `hallway` (`<= 1.20 m`) | **MISS (trade-off)** | `0.74 m → 1.63 m` (`nobridge=1.32 m`, `reg` fell `50 → 18`, `ff` fell `3453 → 2548`) |

### Key Conclusions for Planner
1. **The 4-arm ablation proves P1.2's central thesis**: On `Tunneling4`, `rank_only` and `rank_gain` (`0.4920 m`, `lg=0`, `gain_weak_mean=3.63`) both fail to reject biased bridges; adding the **consistency gate (`cs=3`)** cuts RMSE from **`0.4920 → 0.1908 m` (−61.2%)**. On `Tunneling5`, `cs=3` also fires and bridges improve `0.4215 → 0.3105 m` (−26.3%).
2. **True native protection nearly eliminates regular-scene regression**: `Offroad1` (`0.1261 → 0.1200 m`, `no=1`), `exp01` (`0.0623 → 0.0583 m`, `no=22`), `exp07` (`0.1104 → 0.0704 m`), `exp06` (`0.1133 → 0.0795 m`).
3. **Why `hallway` weakened (`0.74 → 1.63 m`)**: Active structural interventions fell from `ff=3453, reg=50/50` to `ff=2548, reg=18/18` (`cs=0`!) due to tightened matching thresholds (`plane_max_angle_deg: 6.0 → 3.5`, `reg_max_match_angle_deg: 18 → 8`) plus `4×` variance inflation (`plane_cosource_sigma_scale=2.0`, `bridge_cosource_sigma_scale=2.0`) weakening the corridor pitch correction against uncompensated odom drift.
4. **Remaining gap on `exp06` (`0.0795 m`) and `T4/T5` (`0.1908 / 0.3105 m`)**: Sub-cutoff moving gravity factors remain active (`exp06: 14`, `T4: 20`, `T5: 10`), making **`v0.6.3` (`G-off / G-static / G-dynamic` gravity model)** the exact next lever.

## 5. Disk & Git State
- Disk: `20G` free on `/dev/nvme0n1p10` (`91%` used); no `.pcd` files left.
- Git: **Uncommitted** on `refactor/v0.6-fidelity` (HEAD = `v0.6.1` / `a5eca0a`). Note `src/FAST_LIO/test/test_p1_supervision_and_bridges.cpp` is ignored by `src/FAST_LIO/.gitignore` (`test/*`) and needs `git add -f` at commit time.
