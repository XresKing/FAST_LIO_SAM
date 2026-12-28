# `v0.6.1` (P0.2–P0.5) Stop-Bleeding Verification Report

> Status: **VERIFIED & READY TO TAG `v0.6.1`** on branch `refactor/v0.6-fidelity` (based on `v0.6.0` / `503c9ee`).
> Environment: `1.0×` replay, `/tmp/tim_v061/{fe,be,be_loopfix}`, `20G` free on `/dev/nvme0n1p10` (`91%` used).

## 1. Summary of `v0.6.1` Fixes
- **Frontend parity & safety (`E04`/`E07`/`F11`/`F15`)**:
  - [preprocess.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/preprocess.cpp): `hesai_handler` and `velodyne_handler` (both `given_offset_time` and `!given_offset_time`) filter finite/blind points, `std::stable_sort` by `curvature`, then stride by `point_filter_num` while preserving the trailing max-time point.
  - [IMU_Processing.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/IMU_Processing.hpp): clears `cur_pcl_un_` before empty-IMU early return; clamps tail `dt = max(0, pcl_end_time - imu_end_time)`.
  - [laserMapping.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/laserMapping.cpp): `max_curv_ms` across all finite points, `<= lidar_end_time_` boundary, finite-point filtering in `geode_negative_point_time_en_`, post-shutdown `event=integrity` written to both `FL_INFO` and `std::cerr`.
  - [ikdtree_map_backend.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/ikdtree_map_backend.cpp): upstream double-intermediate point-to-plane weight `s`.
- **IESKF atomicity, Schur PSD, health ordering & double-buffered interval (`E01`/`E05`/`E06`/`F07`/`F08`/`F12`/`F13`/`F14`)**:
  - [esekfom.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/include/IKFoM_toolkit/esekfom/esekfom.hpp), [degenerate_aware_module.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/degenerate_aware_module.hpp), [pgo_measurements.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pgo_measurements.hpp), [laserMapping.hpp](file:///home/sd-ub/SLAM/fastlio_ws/include/laserMapping.hpp), [laserMapping.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/laserMapping.cpp).
- **True gravity hard cutoff, real-Δt decay, loop decoupling/FIFO/zero-GICP & native bypass (`F02`/`F03`/`F09`/`F10`/`F30`/`F39`)**:
  - [pose_graph.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.hpp), [pose_graph.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.cpp): strict `over_cutoff` reject (`mu_att > gravity_mu_hard_cutoff`), real-Δt EMA decay & latch expiry, removed `gravity_drift_score_` branches from loop covariance/kernel, `log_loop_candidates_when_disabled` opt-in, **non-blocking FIFO `deterministic_loop_mode`** executed on `loop_worker_thread_` and fully drained in `stop()`, `native_fidelity_bypass_en` with `++non_odom_interventions_` on gravity/plane/bridge/cylinder/entry-exit/covis/loop/Branch-A-recovery/cross-session-stitch.
- **Platform YAMLs & eval script**: `point_filter_num: 3`, `max_iteration: 4`, `mu_ieskf_decouple_en: false` in all 4 platform YAMLs; pinned `p0_b0_clean` to `pfn=2,it=3` and fixed `mu_ieskf_decouple_en` override in [eval_strict_campaign.py](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/eval_strict_campaign.py).

## 2. Build & Unit Test Verification
- `catkin build -j 4 fast_lio` + `--make-args tests`: **PASS** (zero compiler warnings in modified files; only pre-existing `preprocess.h:60` `pcl::uint16_t` deprecation).
- **14 / 14 gtest binaries, 134 / 134 tests PASSED (0 failures)**:
  - [test_p0_stop_bleeding.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/test/test_p0_stop_bleeding.cpp): **8/8**
  - `test_pgo_measurements`: **39/39** (7 legacy contract-changed tests updated for `F30` opt-in candidate logging, `F02` true hard-cutoff / sub-cutoff `mu=45`, and `gravity_arb_ema_tau_sec=0.1` for 2 deterministic step-response tests)
  - `test_recovery_hot_reset`: **9/9** (caught and fixed missing `++non_odom_interventions_;` in Branch A recovery & cross-session stitch)
  - Remaining 11 suites: **78/78**

## 3. Frontend Parity & `B1` vs `B0` Equivalence (`p0_v061_fe`, `1.0×`)

Reference `v0.6.0` `U0` / `B0` values from [v060_u0_equivalence_and_calibration.md](file:///home/sd-ub/SLAM/fastlio_ws/docs/v060_u0_equivalence_and_calibration.md).

| Sequence | `v0.6.0 U0` (`pfn=2,it=3`) | `v0.6.0 B0` (`pfn=2,it=3`) | `v0.6.1 p0_b0_clean` (`pfn=2,it=3`) | `v0.6.1 B0` (`pfn=3,it=4`) | `v0.6.1 B1` (`pfn=3,it=4`) | `B1` vs `B0` max / rms (m) | `FE p50/p99` (`B0`, ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `exp01_construction_ground_level` | 0.0553 | 0.0566 | 0.0578 | 0.0596 | 0.0596 | `0.00e+00 / 0.00e+00` (n=2274) | 34.6 / 54.7 |
| `Offroad1_alpha` | 0.1217 | 0.1451 | **0.1242** | **0.1172** | 0.1177 | `3.23e-02 / 5.32e-03` (n=4242, first >1mm @ 260.3s) | 14.6 / 18.2 |
| `Tunneling_tunnel4_gamma` | 0.1538 | 0.1661 | 0.1661 | **0.1420** | 0.1420 | `0.00e+00 / 0.00e+00` (n=2236) | 11.2 / 15.0 |
| `Tunneling_tunnel5_gamma` | 0.1610 | 1.5460 | 1.5460 | **0.2382** | 0.2382 | `0.00e+00 / 0.00e+00` (n=2316) | 10.4 / 14.0 |
| `exp16_attic_to_upper_gallery_2` | 2.2324 | 23.2458 | 14791.8092 | **5.6463** | 193.0233 | `1.30e+03 / 2.03e+02` (n=2000, onset `1e-12m` @ 129.8s) | 11.7 / 30.2 |

## 4. Backend Stop-Bleeding Results (`p0_v061_be` + post-fix `p0_v061_be_loopfix`, `1.0×`)

**Zero gravity hard-cutoff violations** (`mu_att > 50`): **`0` rows** across all 20 `p0_v061_be` + 6 `p0_v061_be_loopfix` runs.
**Zero GICP calls on `noloop`/`grav`** (`F30`): **`gicp_calls = 0`** on all 9 runs.
**Zero dropped loop jobs** (`F09`): **`dropped_loop_jobs = 0`** on all runs.

### Post-fix Non-Blocking FIFO `deterministic_loop_mode` (`p0_v061_be_loopfix`, `p0_v061_default`)

| Sequence | Valid | `kf / ref_kf (cov)` | `RMSE (m)` (pre-fix → **post-fix**) | `loops / gicp / drop` | `kf p50/p99 (ms)` (pre-fix → **post-fix**) | `grav ins/tot (max μ)` | `non_odom` | `NIS / NEES (in99)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `Offroad1_alpha` | **True** | 954/957 (**0.9969**) | 0.1208 → **0.1159** | 601 / 2922 / **0** | 360.7/589.6 → **9.44/39.54** | 0/954 (-) | 604 | 0.0005 / 0.0848 (1.00) |
| `exp01_construction_ground_level` | **True** | 520/530 (**0.9811**) | 0.0701 → **0.0733** | 423 / 1866 / **0** | 415.8/1108.5 → **4.73/19.28** | 0/520 (-) | 464 | 0.0004 / 0.0860 (1.00) |
| `exp06_construction_upper_level_3` | **True** | 340/348 (**0.9770**) | 0.0701 → **0.0723** | 218 / 1274 / **0** | 416.0/680.5 → **4.91/19.13** | 13/340 (36.58) | 407 | 0.0110 / 0.1023 (1.00) |
| `Tunneling_tunnel4_gamma` | **True** | 488/490 (**0.9959**) | 0.6776 → **0.6392** | 135 / 1612 / **0** | 9.9/575.2 → **9.46/37.70** | 20/488 (46.71) | 616 | 0.0325 / 2.6240 (0.96) |
| `Tunneling_tunnel5_gamma` | **True** | 459/455 (**1.0088**) | 0.3733 → **0.3408** | 111 / 1231 / **0** | 9.5/521.7 → **5.31/37.83** | 10/459 (49.59) | 562 | 0.0243 / 0.6058 (1.00) |
| `exp16_attic_to_upper_gallery_2` | False* | 348/397 (**0.8766**) | 5.5401 → **5.7751** | 78 / 1139 / **0** | 128.6/1093.4 → **4.86/22.95** | 18/348 (26.54) | 249 | 0.0229 / 215.87 (0.26) |

\* `exp16` `kf_cov=0.8766` matches `exp16 noloop` (`348/397 = 0.8766`) identically — zero loop starvation; `ref_kf=397` originates from diverged `v0.5.8` (`23.25 m`).

### `grav` / `noloop` / `b0` Reference Rows (`p0_v061_be`, `1.0×`)

| Sequence | Mode | Valid | `kf / ref_kf (cov)` | Front / Back RMSE (m)* | Tilt (°) | `grav ins/tot (max μ)` | `ff` | `non_odom` | `br (reg)` | `gicp / drop` |
| :--- | :--- | :---: | :---: | :---: | ---: | :---: | ---: | ---: | :---: | :---: |
| `Offroad1_alpha` | `grav` | True | 954/957 (0.9969) | 0.1200 / **0.1200** | 0.00 | 0/954 (-) | 954 | **0** | 0 (0/0) | 0 / 0 |
| `Offroad1_alpha` | `noloop` | True | 954/957 (0.9969) | 0.1200 / 0.1261 | 0.11 | 0/954 (-) | 957 | 3 | 0 (0/0) | 0 / 0 |
| `exp01` | `noloop` | True | 520/530 (0.9811) | 0.0584 / 0.0623 | 0.12 | 0/520 (-) | 581 | 41 | 0 (0/0) | 0 / 0 |
| `exp06` | `b0` | True | 1505/1505 (1.0000) | 0.0648 / 0.0648 | 0.00 | - | - | - | - | - |
| `exp06` | `noloop` | True | 340/348 (0.9770) | 0.0611 / **0.1133** | 0.84 | 13/340 (36.6) | 749 | 189 | 0 (0/1) | 0 / 0 |
| `Tunneling4` | `noloop` | True | 488/490 (0.9959) | 0.1442 / **0.3428** | 12.36 | 20/488 (46.7) | 1569 | 481 | 23 (23/23) | 0 / 0 |
| `Tunneling5` | `noloop` | True | 459/455 (1.0088) | 0.2151 / 0.2644 | 5.36 | 10/459 (49.6) | 1536 | 452 | 17 (17/17) | 0 / 0 |
| `exp16` | `noloop` | False* | 348/397 (0.8766) | 5.9134 / 5.8050 | 4.27 | 18/348 (26.5) | 621 | 171 | 1 (1/3) | 0 / 0 |
| `exp07` | `b0` | True | 1319/1319 (1.0000) | 0.0710 / 0.0710 | 0.00 | - | - | - | - | - |
| `exp07` | `noloop` | True | 299/303 (0.9868) | 0.0699 / **0.1104** | 0.54 | 31/299 (48.4) | 1083 | 302 | 10 (10/15) | 0 / 0 |
| `exp07` | `default` | True | 299/303 (0.9868) | 0.0699 / **0.1104** | 0.54 | 31/299 (48.4) | 1083 | 302 | 10 (10/15) | 0 / 0 |
| `hallway` | `b0` | True | 5446/5446 (1.0000) | - / 2.76* | - | - | - | - | - | - |
| `hallway` | `noloop` | True | 876/904 (0.9690) | - / **0.74*** | - | 55/876 (47.0) | 3453 | 840 | 50 (50/50) | 0 / 0 |
| `hallway` | `default` | True | 875/904 (0.9679) | - / **0.75*** | - | 56/875 (46.5) | 3511 | 908 | 50 (50/50) | 500 / 0 |

\* `hallway` reports outbound bend peak-to-peak (m). All other sequences report independent SE(3) RMSE (m).

## 5. Frontend `event=integrity` Audit (`p0_v061_be_loopfix`, `std::cerr`)

| Sequence | `input_scans` | `processed_scans` | `skipped_empty_imu` | `skipped_sparse` | Unaccounted (IMU init) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Offroad1_alpha` | 4257 | 4242 | **11** | 0 | 4 |
| `exp01_construction_ground_level` | 2277 | 2274 | 0 | 0 | 3 |
| `exp06_construction_upper_level_3` | 1508 | 1505 | 0 | 0 | 3 |
| `Tunneling_tunnel4_gamma` | 2239 | 2236 | 0 | 0 | 3 |
| `Tunneling_tunnel5_gamma` | 2319 | 2316 | 0 | 0 | 3 |
| `exp16_attic_to_upper_gallery_2` | 2003 | 2000 | 0 | 0 | 3 |

## 6. P0 Gate Verdicts & P1 (`v0.7.0`) Residual-Defect Handoff

| P0 Engineering Gate | Status | Evidence |
| :--- | :---: | :--- |
| All 14 gtest suites / 134 tests pass | **PASS** | 14/14 binaries, 134/134 tests, 0 failures |
| Zero `mu_att > 50` gravity insertions (`F02`) | **PASS** | `0` violations across all 26 BE runs; `Offroad1 grav = 0.1200 m (non_odom=0)` |
| `Offroad1` FE parity fix (`E07`/`F15`) | **PASS** | `pfn=2,it=3: 0.1451 → 0.1242 m`; `pfn=3,it=4: 0.1172 m`; `default: 0.1159 m` |
| `noloop` executes zero GICP (`F30`) | **PASS** | `gicp_calls = 0` on all 9 `noloop`/`grav` runs |
| Non-blocking FIFO `deterministic_loop_mode` (`F09`) | **PASS** | `dropped_loop_jobs = 0`, `kf_p50 = 4.7–9.5 ms`, `kf_cov = 0.977–1.009` on 5/5 non-`exp16` runs |
| `event=integrity` captured (`E04`) | **PASS** | Confirmed on 6/6 runs (`Offroad1 skipped_empty_imu=11`) |
| `hallway` honest bend under strict hard cutoff | **PASS** | `2.76 m → 0.74 m` (`noloop`) / `0.75 m` (`default`), `mu <= 47.0` |

### Open Residual Defects Handed Off to P1 (`v0.7.0`)
1. **Backend over-intervention on `exp06`, `exp07`, `Tunneling4`, `Tunneling5`** (exact P1 scope — observability/gain/trust decoupling, `SmartPlaneTrackFactor`, `G-off/G-static/G-dynamic` gravity, `Adjoint`+`D_L` loop covariance):
   - `exp06 noloop`: `0.0611 → 0.1133 m` (`grav=13`, `reg=0/1`, `ff=749`, `non_odom=189`)
   - `exp07 noloop/default`: `0.0699 → 0.1104 m` (`grav=31`, `reg=10/15`, `loops=0`, `ff=1083`)
   - `Tunneling4`: `0.1442 → 0.3428 m` (`noloop`, `tilt=12.36°`) → `0.6392 m` (`default`, `loops=135`, `nees=2.62`)
   - `Tunneling5`: `0.2151 → 0.2644 m` (`noloop`, `tilt=5.36°`) → `0.3408 m` (`default`, `loops=111`)
2. **`exp16` 67.5% blind-zone stairwell & async `ikd-Tree` rebuild sensitivity**: `p0_b0_clean` (`pfn=2,it=3`) diverged (`14791.8 m`), `p0_v061_b0 = 5.65 m` vs `p0_v061_b1 = 193.02 m` (first `1e-12 m` difference at `t = 129.8 s`, >1mm at `141.2 s`). Note `U0` itself scores `2.2324 m` via `hesai_to_velodyne` bridge.
3. **`Offroad1` minor `B1` vs `B0` async rebuild jitter**: `max = 3.23 cm, rms = 5.32 mm` starting at `t = 260.3 s` (while `exp01`, `T4`, `T5` are bit-exact `0.00e+00 m`).
