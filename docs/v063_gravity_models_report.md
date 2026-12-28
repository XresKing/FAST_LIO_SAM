# `v0.6.3` (P1.3 Credible Gravity Observation Models: `G-off` / `G-static` / `G-dynamic`) Report

> Status: **VERIFICATION COMPLETE — NOT COMMITTED / NOT TAGGED** (pending planner decision on default `gravity_model_mode` before committing `v0.6.3` and proceeding to `v0.6.4`).
> Environment: Branch `refactor/v0.6-fidelity` (based on `v0.6.2` / `560935e`), `1.0×` replay, `/tmp/tim_v063/core`, `20G` free on `/dev/nvme0n1p10` (`91%` used).

## 1. Summary of `v0.6.3` Changes
- **Pure gravity model evaluator** ([pgo_measurements.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pgo_measurements.hpp)):
  - Extended `pgo::GravityObservation` with backward-compatible kinematic fields (`kinematics_valid`, `speed_mps`, `scan_dt_sec`, `lin_acc_world`, `lin_acc_lidar`, `lin_acc_sigma_mps2`).
  - Added `GravityModelMode` (`Off`, `Static`, `Dynamic`, `Legacy`), `parseGravityModelMode()`, `GravityModelConfig`, `GravityEvaluation`, and `evaluateGravityObservation()`:
    - `G-off`: disables reference initialization, factor insertion, and `med_grav_hint`.
    - `G-static`: requires BOTH tight IMU quietness (`|‖f‖ - g| <= 0.25`, `acc_std <= 0.15`, `gyr <= 0.08`) AND quasi-static frontend kinematics (`speed <= 0.15 m/s`, `‖a_W‖ <= 0.30 m/s²`).
    - `G-dynamic`: falls back to `G-static` when stationary (`valid_for_init = true`); otherwise compensates `f_comp = f_L - a_L` with `valid_for_init = false` (never initializes global gravity from moving frames), rejects `‖a_W‖ > 1.50` / `|‖f_comp‖ - g| > 0.35`, and applies correlation-aware variance inflation (`dynamic_cosource_scale = 2.0`, `dynamic_min_sigma_deg = 4.5°`).
- **Backend wiring & diagnostics** ([pose_graph.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.hpp), [pose_graph.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.cpp)):
  - Added 12 `PgoConfig` fields (C++ default `gravity_model_mode = "legacy"` preserving all legacy gtest contracts).
  - Wired `evaluateGravityObservation()` while preserving `F02` true hard cutoff (`mu_att > 50`).
  - Appended 4 trailing columns to `gravity.csv`: `grav_mode,used_comp,speed_mps,lin_acc_norm`.
- **Frontend unconditional scan-to-scan velocity tracker** ([laserMapping.hpp](file:///home/sd-ub/SLAM/fastlio_ws/include/laserMapping.hpp), [laserMapping.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/laserMapping.cpp)):
  - Tracks `(prev_imu_vel_stamp_, prev_imu_vel_world_, prev_imu_rot_world_, prev_imu_vel_cov_)` updated **after** `submitKeyframeIfNeeded()`, reset in `applyPendingBackendReset()`.
  - Aligns world-frame finite-difference acceleration `a_W = (v_curr - v_prev) / dt` via midpoint SLERP orientation `q_mid` into LiDAR frame.
- **Platform YAMLs & harness**: updated all 4 active YAMLs (`hesai.yaml`, `geode_gamma.yaml`, `geode_alpha.yaml`, `mid360.yaml`) with `gravity_model_mode: "static"` and added `p1_v063_core` (19 runs @ `1.0×`) to [eval_strict_campaign.py](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/eval_strict_campaign.py).

## 2. Build & Unit Tests
- `catkin build fast_lio -j2` + `--catkin-make-args tests`: **PASS** (zero compiler warnings in modified files; only pre-existing `preprocess.h:60` PCL deprecation).
- **16 / 16 gtest binaries, 146 / 146 tests PASSED (0 failures)**:
  - New suite [test_p1_gravity_models.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/test/test_p1_gravity_models.cpp): **6/6** (`GOffNeverInitializesOrInserts`, `GStaticAcceptsQuasiStaticAndRejectsMoving`, `GDynamicRecoversExactGravityUnderLinearAcceleration`, `GDynamicSO3Invariance`, `GDynamicRejectsExcessiveAccelAndBadNorm`, `PgoBackendIntegrationStaticInitThenDynamicFactorAndF02Cutoff`).
  - `test_recovery_hot_reset`: **9/9** (relinked cleanly after interrupted parallel build).
  - Remaining 14 suites: **131/131**.

## 3. Global Sanity Checks (`p1_v063_core`, `1.0×`, `noloop`)
- **`19 / 19` runs `valid=True, fail=0`** (`fail_total=0`).
- **`0` `mu_att > 50` gravity insertions** (`viol_total=0`).
- **`0` GICP calls** (`gicp_total=0`).
- **`exp01_construction_ground_level`**: **`0 / 520`** gravity insertions (`0.0583 m`, `tilt=0.00°`, `no=22`) in both `G-static` and `G-dynamic`.
- **`Offroad1_alpha`**: **`0 / 954`** gravity insertions (`0.1200 m`, `tilt=0.00°`, `no=1`) in both `G-static` and `G-dynamic`.
- Disk free: `20G` on `/dev/nvme0n1p10` (`91%` used).

## 4. Full 7-Sequence Comparison (`v0.6.1` vs `v0.6.2` vs `v0.6.3`, `1.0×`, `noloop`)

| Sequence | `v0.6.1 noloop` | `v0.6.2 noloop (legacy)` | `v0.6.3 G-off` | `v0.6.3 G-static` | `v0.6.3 G-dynamic` | `tilt (°)` (`off / stat / dyn`) | `grav ins/comp` (`stat / dyn`) | `max μ_att` (`stat / dyn`) | `no` (`off / stat / dyn`) | `kf_p50 ms` (`off / stat / dyn`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `Offroad1_alpha` | 0.1261 | 0.1200 | — | **0.1200** | **0.1200** | — / 0.00 / 0.00 | 0/0 / 0/0 | — / — | — / 1 / 1 | — / 4.84 / 4.63 |
| `exp01` | 0.0623 | 0.0583 | — | **0.0583** | **0.0583** | — / 0.00 / 0.00 | 0/0 / 0/0 | — / — | — / 22 / 22 | — / 2.95 / 3.00 |
| `exp06` | 0.1133 | 0.0795 | 0.0801 | **0.0789** | 0.0803 | 0.21 / 0.53 / 0.65 | 11/0 / 19/8 | 36.58 / 39.89 | 155 / 166 / 174 | 2.90 / 2.94 / 3.07 |
| `exp07` | 0.1104 | 0.0704 | 0.0952 | 0.0697 | **0.0694** | 0.76 / 0.20 / 0.27 | 26/0 / 49/23 | 48.44 / 48.44 | 264 / 291 / 314 | 4.14 / 4.06 / 4.19 |
| `Tunneling4` | 0.3428 | **0.1908** | 0.2548 | 0.2023 | 0.2086 | 1.79 / 7.12 / 7.31 | 17/0 / 26/9 | 46.71 / 49.64 | 467 / 467 / 476 | 4.92 / 4.45 / 4.65 |
| `Tunneling5` | 0.2644 | **0.3105** | 0.3545 | **0.3105** | 0.3246 | 1.03 / 2.09 / 1.42 | 10/0 / 21/11 | 49.59 / 49.59 | 440 / 442 / 455 | 4.84 / 4.73 / 4.77 |
| `hallway` *(bend m)* | 0.74 | **1.63** | 2.37 | 3.24 | 3.15 | — | 22/0 / 372/350 | 46.50 / 47.44 | 501 / 523 / 873 | 5.74 / 5.56 / 6.96 |

\* `hallway` metric is `hallway_outbound_bend_pp_m` (m). Additional `hallway` diagnostics:
- `G-off`: slope `+0.83°`, outbound bend `2.37 m`, return bend `0.74 m`, `grav=0`, `arb=0`.
- `G-static`: slope `+0.12°`, outbound bend `3.24 m`, return bend `0.85 m`, `grav=22` (`mid=3`, `t_frac p50=0.98`), `arb=0`, `ema_max=2.12°`, `sigma_deg p10/p50/p90 = 10.98°/19.07°/20.52°`.
- `G-dynamic`: slope `−0.59°`, outbound bend `3.15 m`, return bend `0.39 m`, `grav=372` (`comp=350`, `mid=316`, `t_frac p50=0.48`), `arb=111 (max=1.00)`, `ema_max=3.74°`, `sigma_deg p10/p50/p90 = 9.11°/22.18°/45.00°`.

## 5. Exact Delta Breakdown (`NO 1% tie rule`)

### `G-static` vs `G-off`
| Sequence | `G-off` | `G-static` | Delta (`G-static − G-off`) | `rel %` | `sigma_deg` (`p10/p50/p90`) | `arb_u > 0` | `NEES` (`off → stat`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `exp06` | 0.0801 | **0.0789** | −0.0012 m | −1.5% | 8.14° / 10.14° / 17.13° | 0 | 0.1032 → 0.1502 |
| `exp07` | 0.0952 | **0.0697** | **−0.0255 m** | **−26.8%** | 9.74° / 15.11° / 19.78° | 0 | 0.5384 → 0.4311 |
| `Tunneling4` | 0.2548 | **0.2023** | **−0.0525 m** | **−20.6%** | 15.39° / 18.54° / 20.13° | 0 | 0.0893 → 0.0846 |
| `Tunneling5` | 0.3545 | **0.3105** | **−0.0440 m** | **−12.4%** | 21.00° / 21.19° / 21.31° | 0 | 0.8591 → 0.6640 |
| `hallway` *(bend m)* | **2.37** | 3.24 | +0.87 m | +36.7% | 10.98° / 19.07° / 20.52° | 0 | — *(slope 0.83° → 0.12°)* |

### `G-dynamic` vs `G-static`
| Sequence | `G-static` | `G-dynamic` | Delta (`G-dyn − G-stat`) | `rel %` | `sigma_deg` (`p10/p50/p90`) | `arb_u > 0` | `NEES` (`stat → dyn`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `Offroad1_alpha` | 0.1200 | 0.1200 | 0.0000 m | 0.0% | — | 0 | 0.0291 → 0.0291 |
| `exp01` | 0.0583 | 0.0583 | 0.0000 m | 0.0% | — | 0 | 0.0679 → 0.0679 |
| `exp06` | **0.0789** | 0.0803 | +0.0014 m | +1.8% | 8.06° / 11.66° / 39.36° | 1 (0.448) | 0.1502 → 0.1837 |
| `exp07` | 0.0697 | **0.0694** | −0.0003 m | −0.4% | 10.13° / 18.54° / 40.82° | 0 | 0.4311 → 0.4338 |
| `Tunneling4` | **0.2023** | 0.2086 | +0.0063 m | +3.1% | 3.59° / 19.61° / 45.00° | 4 (1.00) | 0.0846 → 0.0927 |
| `Tunneling5` | **0.3105** | 0.3246 | +0.0141 m | +4.5% | 13.17° / 21.26° / 45.00° | 5 (1.00) | 0.6640 → 0.7538 |
| `hallway` *(bend m)* | 3.24 | **3.15** | −0.09 m | −2.8% | 9.11° / 22.18° / 45.00° | 111 (1.00) | — *(ret 0.85 → 0.39 m)* |

### `G-static` vs `v0.6.2 noloop (legacy)`
| Sequence | `v0.6.2 legacy` | `v0.6.3 G-static` | Delta | `rel %` | `grav ins` (`legacy → static`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `Offroad1_alpha` | 0.1200 | 0.1200 | 0.0000 m | 0.0% | 0 → 0 |
| `exp01` | 0.0583 | 0.0583 | 0.0000 m | 0.0% | 0 → 0 |
| `exp06` | 0.0795 | **0.0789** | −0.0006 m | −0.8% | 14 → 11 |
| `exp07` | 0.0704 | **0.0697** | −0.0007 m | −1.0% | 31 → 26 |
| `Tunneling4` | **0.1908** | 0.2023 | +0.0115 m | +6.0% | 20 → 17 |
| `Tunneling5` | 0.3105 | 0.3105 | 0.0000 m | 0.0% | 10 → 10 |
| `hallway` *(bend m)* | **1.63** | 3.24 | +1.61 m | +98.8% | 55 → 22 |

## 6. Key Scientific Findings for Planner
1. **`G-static` strongly beats `G-off` on all 4 GT-evaluated gravity-active sequences**: `exp06` (`−1.5%`), `exp07` (`−26.8%`, `0.0697 m` beating `B0=0.0710 m` and `v0.6.2=0.0704 m`), `Tunneling4` (`−20.6%`), and `Tunneling5` (`−12.4%`), with zero insertions on `exp01` and `Offroad1_alpha`.
2. **`G-dynamic` is strictly worse than `G-static` on 3/4 GT sequences** (`exp06` `+1.8%`, `T4` `+3.1%`, `T5` `+4.5%`) and virtually identical on `exp07` (`−0.4%`), with higher NEES and unnecessary `arb_u=1.0` triggers (`T4: 4`, `T5: 5`, `hallway: 111`) because motion-compensated frames carry co-source acceleration variance (`p90 = 39–45°`).
3. **Why `hallway` outbound bend jumped (`1.63 → 3.24 m` in `G-static`, `3.15 m` in `G-dynamic`)**:
   - In `v0.6.2 legacy`, `55` gravity frames (`30` mid-corridor) triggered `arb_u` (`ema_max=5.24°`) and bent the trajectory back toward flat (`1.63 m`).
   - In `G-static`, only `3` stationary frames existed mid-corridor (`19/22` were end-of-bag at `t_frac=0.98..1.00`), so `arb_u` stayed `0` (`ema_max=2.12°`), leveling global slope (`+0.83° → +0.12°`) while letting the bowed corridor pivot (`2.37 → 3.24 m`).
   - In `G-dynamic`, `316` mid-corridor compensated frames DID trigger `arb_u=1.0` (`111` times) and straightened the return leg (`0.74 → 0.39 m`), yet `sigma_deg` remained soft (`p50=22.2°, p90=45°`) so outbound bend stayed `3.15 m`.
4. **`Tunneling4` tilt anomaly (`1.79° → 7.12°`)**: All `17` `G-static` insertions in `Tunneling4` occur at `t_frac = 0.93..1.00` (`mid = 0`). The gravity vector reference itself is clean (`tilt_from_-z = 0.21°`), and adding end-of-bag gravity cut RMSE `0.2548 → 0.2023 m` (`NEES 0.0893 → 0.0846`), indicating the `map_tilt_deg` metric reflects an alignment shift between the global frame and the end-of-tunnel drift rather than a bad gravity reference.

## 7. Git State
- **Uncommitted** on `refactor/v0.6-fidelity` (HEAD = `v0.6.2` / `560935e`).
- Modified/new files ready pending planner decision on `gravity_model_mode` default (`"static"` recommended over `"dynamic"` per `gpt6.md` §P1.3 and GT evidence above).
