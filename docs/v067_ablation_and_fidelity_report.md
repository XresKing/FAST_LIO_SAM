# `v0.6.7` (P2.2 Frozen-Frontend `G0/G1/S1/S2` Causal Ablation & Backend Fidelity Gating) Report

> Status: **VERIFIED, COMMITTED & TAGGED as `v0.6.7`** on branch `refactor/v0.6-fidelity` (4 residual sequences handed to `v0.6.8`).
> Environment: `1.0×` replay, `/tmp/tim_v067/ablation` (25 runs) + `/tmp/tim_v067/gate` (14 runs), `20G` free on `/dev/nvme0n1p10` (`91%` used).

## 1. Stage A — Frozen-Frontend `G0/G1/S1/S2` Causal Ablation (`p2_v067_ablation`, `25/25` consistent)
- **Global integrity**: `MANIFEST VERIFIED: 25 runs consistent.`, `fail_tot = 0`, `viol_tot = 0`, `gicp_tot = 0`, `drop_tot = 0`.
- **Frontend parity**: `FE` is **bit-exact identical** across `G0 / G1 / S1 / S2 / NL / F` on all 7 ablated sequences.
- **Key discoveries**:
  1. **`G0` leak found**: `dynamic_keyframe_en: true` emitted `entry_anchor`/`exit_anchor` events, firing `InsertExitAnchor` (`entry_exit_bridge` at `pose_graph.cpp:1334-1368`) even when gravity/planes/bridges/cylinders/loops were all disabled (`exp06: no=2, BK=0.0631 vs FE=0.0630`; `exp07: no=1, BK=0.0700 vs FE=0.0699`).
  2. **Cylinder priors inactive**: `S2 (cyl=off)` matched `v0.6.6 noloop (cyl=on)` identically on `Offroad7` (`0.1651`) and `Tunneling1` (`0.4954`).
  3. **Exact `FE → BK` attribution**:

| Sequence | `B0` | `FE` | `G0` | `G1` | `S1` | `S2` | `v0.6.6 F` | Primary Driver of Regression |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `exp06` | 0.0648 | 0.0630 | 0.0631 *(no=2)* | 0.0686 *(+0.0055)* | 0.0834 *(+0.0148)* | — | 0.0730 | `S1` planes (`+0.0148 m`) + `G1` (`+0.0055 m`) |
| `Offroad7` | 0.1535 | 0.1598 | 0.1598 *(no=0)* | — | 0.1651 *(+0.0053)* | 0.1651 *(br=0/7)* | 0.1651 | 100% `S1` rigid planes on uneven terrain |
| `exp07` | 0.0710 | 0.0699 | 0.0700 *(no=1)* | **0.0693** *(−0.0007)* | 0.0702 *(+0.0009)* | **0.0697** *(−0.0005)* | 0.0697 | Positive gain (`G1` + `S2`) |
| `hallway` *(ob m)* | 2.76 | — | — | 3.25 | 3.14 | 3.24 | **1.09** | `61` genuine loop closures |
| `Tunneling1` | 0.4261 | 0.4299 | 0.4299 *(no=0)* | 0.4349 *(+0.0050)* | 0.4378 *(+0.0029)* | 0.4954 *(+0.0576)* | 0.4954 | `S2` bridges (`tilt 3.65° → 26.54°`) |
| `Tunneling4` | 0.1420 | 0.1442 | 0.1442 *(no=0)* | 0.1886 *(+0.0444)* | **0.1669** *(−0.0217)* | 0.2023 *(+0.0354)* | 0.2023 | `G1` end-of-bag grav + `S2` bridges |
| `Tunneling5` | 0.2382 | 0.2151 | 0.2151 *(no=0)* | 0.2154 *(+0.0003)* | 0.4414 *(+0.2260)* | 0.3105 *(−0.1309)* | 0.3105 | `S1` rigid planes on curved wall |

## 2. Stage B — 4 First-Principles Backend Fidelity Fixes
1. **Fix 1 (True `G0`)**: Added `enable_entry_exit_bridge = false` and gated `InsertExitAnchor` on `enable_entry_exit_bridge && enable_loop_factors`.
2. **Fix 2 (Gravity stationary-cluster dedup)**: Added `gravity_min_keyframe_gap: 10`, `gravity_min_arc_gap_m: 3.0`, and lowered `gravity_mu_hard_cutoff: 50.0 → 15.0` across all 4 active YAMLs.
3. **Fix 3 (`plane_mu_hard_cutoff` AND-gate + pre-factor residual check)**: Restored `plane_mu_hard_cutoff` / `cylinder_mu_hard_cutoff` AND-gate inside `enable_three_quantity_gate`, added `plane_max_obs_norm_res: 0.65` (checked BEFORE mutating track state), tightened `finalizeSegmentConstellation` cluster tolerances and RMS residual check, tightened bridge sanity bounds (`reg_max_prior_rot_diff_deg: 1.5`, `reg_max_prior_trans_diff_m: 0.12`), and set `enable_cylinder_priors: false`.
4. **Fix 4 (Loop submap non-overlap cooldown)**: Added `loop_cooldown_kfs: 10` (enforced at both enqueue and FIFO drain), `loop_min_info_gain: 0.5`, and `loop_mu_min_thresh: 0.10`.

## 3. Build & Unit Tests
- `catkin build fast_lio -j2` + `--catkin-make-args tests`: **PASS** (zero warnings in modified files; only pre-existing `preprocess.h:60`).
- **19 / 19 gtest binaries, 163 / 163 tests PASSED** (including new [test_p2_fidelity_gating.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/test/test_p2_fidelity_gating.cpp): **5/5**).
- `python3 src/FAST_LIO/test/test_p2_manifest.py`: **PASS**.

## 4. Stage B Frozen 14-Run Gate (`p2_v067_gate`, `/tmp/tim_v067/gate`, `1.0×`)
- **Hard gates**: `MANIFEST VERIFIED: 14 runs consistent.`, `fail_tot = 0`, `viol_tot(mu>15) = 0`, `drop_tot = 0`.
- **Fix 1 `G0` check**: `exp06` `FE = BK = 0.0630, no = 0, tilt = 0.0`; `exp07` `FE = BK = 0.0699, no = 0, tilt = 0.0`.

| Sequence | `B0` | `FE` | `v0.6.6` | **`v0.6.7`** | Δ vs `B0` | Δ vs `v0.6.6` | `lp / gr / br / no` | `jobs` (`66→67`) | `tilt (°)` | `lev_nees` | `wk_nees` |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `exp01` | 0.0596 | 0.0584 | 0.0689 | **0.0598** | +0.0002 (+0.3%) | **−0.0091 (−13.2%)** | `42 / 0 / 0 / 60` | 425→337 | 0.04 | `0.054 / 1.0` | `0.0039 / 1.0` |
| `exp06` | 0.0648 | 0.0630 | 0.0730 | **0.0653** | +0.0005 (+0.8%) | **−0.0077 (−10.5%)** | `14 / 1 / 0 / 127` | 276→184 | 0.24 | `0.064 / 1.0` | `0.0052 / 1.0` |
| `Offroad1` | 0.1177 | 0.1200 | 0.1292 | **0.1278** | +0.0101 (+8.6%) | −0.0014 (−1.1%) | `8 / 0 / 0 / 9` | 612→578 | 0.04 | `0.057 / 1.0` | `0.0294 / 1.0` |
| `Offroad7` | 0.1535 | 0.1598 | 0.1651 | 0.1661 | +0.0126 (+8.2%) | +0.0010 (+0.6%) | `0 / 0 / 0 / 140` | 308→308 | 0.48 | `0.111 / 1.0` | `0.0079 / 1.0` |
| `exp07` | 0.0710 | 0.0699 | 0.0697 | 0.0770 | +0.0060 (+8.5%) | +0.0073 (+10.5%) | `0 / 3 / 8 / 250` | 0→0 | 0.16 | `0.464 / 1.0` | `0.0307 / 1.0` |
| `hallway` *(ob m)* | 2.76 | — | 1.09 | **1.13** | **−1.63 (−59.1%)** | +0.04 (+3.7%) | `7 / 2 / 18 / 502` | 87→32 | *(rb=0.69)* | — | — |
| `Tunneling1` | 0.4261 | 0.4299 | 0.4954 | 0.4945 | +0.0684 (+16.1%) | −0.0009 (−0.2%) | `0 / 0 / 11 / 263` | 223→223 | **33.37** | `0.260 / 1.0` | `0.0753 / 1.0` |
| `Tunneling4` | 0.1420 | 0.1442 | 0.2023 | 0.2245 | +0.0825 (+58.1%) | +0.0222 (+11.0%) | `0 / 0 / 14 / 336` | 230→230 | 7.02 | `0.146 / 1.0` | `0.0144 / 1.0` |
| `Tunneling5` | 0.2382 | 0.2151 | 0.3105 | **0.2400** | +0.0018 (+0.8%) | **−0.0705 (−22.7%)** | `0 / 0 / 10 / 317` | 242→242 | 0.62 | `0.155 / 1.0` | `0.0248 / 1.0` |
| `Shield1` | 462.75 | 467.14 | 467.17 | 467.13 | +4.38 (+0.9%) | −0.04 (−0.0%) | `0 / 0 / 8 / 78` | 671→670 | 0.39 | `274455 / 0.21` | `98203 / 0.55` |
| `Shield6` | 31.54 | 31.25 | 31.25 | 31.25 | −0.29 (−0.9%) | −0.00 (−0.0%) | `0 / 0 / 13 / 325` | 478→478 | 6.95 | `11403 / 0.02` | `11295 / 0.06` |
| `exp16` | 5.6463 | 5.9134 | 5.9045 | 6.0026 | +0.3563 (+6.3%) | +0.0981 (+1.7%) | `10 / 2 / 0 / 77` | 213→161 | 4.22 | `139.6 / 0.27` | `45.1 / 0.59` |

## 5. Remaining Gaps Handed to `v0.6.8`
1. `Tunneling1` (`0.4945, tilt=33.37°, br=11/31`) and `Tunneling4` (`0.2245, tilt=7.02°, br=14/32`): inter-segment `plane_bridges` still accumulate tilt on curved tunnels.
2. `Offroad7` (`0.1661, no=140`) and `exp07` (`0.0770, br=8/13, no=250`): scalar `min_mu` admission admits orthogonal strong ground planes, and inflated `mu_scale * floor_scale` normalization lets uneven terrain pass `norm_res <= 0.65`.
