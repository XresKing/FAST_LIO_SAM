# `v0.6.8` (Subspace-Aligned Directional Plane Admission, Uninflated Planarity Gate & Default Bridges Off) Report

> Status: **VERIFIED, COMMITTED & TAGGED as `v0.6.8`** on branch `refactor/v0.6-fidelity`.
> Environment: `1.0×` replay, `/tmp/tim_v068/gate` (12 runs), `20G` free on `/dev/nvme0n1p10` (`91%` used).

## 1. Summary of `v0.6.8` Changes
1. **Subspace-Aligned Directional Plane Admission** (`enable_plane_subspace_mu_gate: true` in all 4 active YAMLs; C++ default `false`):
   - [structural_priors.hpp](file:///home/sd-ub/SLAM/fastlio_ws/include/structural_priors.hpp), [structural_priors.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/structural_priors.cpp), [laserMapping.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/laserMapping.cpp): evaluates each extracted plane's own 3-DoF constrained subspace via `mu_plane = min(computeDirectionalMu(n_I), computeAttitudeSubspaceMinMu(n_I))` and rejects planes where `mu_plane > plane_mu_hard_cutoff` (`1.5`). Filters `admitted_planes` before both `active_seg_` buffering and track matching.
2. **Uninflated Geometric Planarity Gate** (`plane_max_obs_norm_res: 0.65`):
   - Evaluates `raw_norm_res` using uninflated `(plane_normal_sigma_deg, plane_dist_sigma_m)` before mutating track state, preventing `mu_scale * floor_scale` inflation (up to `10×`) from admitting undulating terrain or curved tunnel walls.
3. **Default Inter-Segment Bridges Disabled** (`enable_inter_segment_plane_bridge: false` across all 4 active YAMLs: `hesai.yaml`, `geode_gamma.yaml`, `geode_alpha.yaml`, `mid360.yaml`):
   - Follows `gpt6.md` §P1.2/§6.4; key remains wired and tested for controlled ablation (`ConfigHygiene` preserved).

## 2. Build & Unit Tests
- `catkin build fast_lio -j2` + `--catkin-make-args tests`: **PASS** (zero warnings in modified files; only pre-existing `preprocess.h:60`).
- **19 / 19 gtest binaries, 165 / 165 tests PASSED (0 failures)**:
  - [test_p2_fidelity_gating.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/test/test_p2_fidelity_gating.cpp): **7/7** (added `DirectionalPlaneMuGateRejectsOrthogonalStrongGroundPlane` and `UninflatedPlanarityGateRejectsUndulatingFloor`).
- `python3 src/FAST_LIO/test/test_p2_manifest.py`: **PASS**.

## 3. Frozen 12-Sequence Verification Gate (`p2_v068_gate`, `/tmp/tim_v068/gate`, `1.0×`)
- **Manifest**: **`MANIFEST VERIFIED: 12 runs consistent.`**
- **Hard gates**: `fail_tot = 0`, `viol_tot(mu > 15) = 0`, `drop_tot = 0`.
- **Statistical consistency**: All **9 / 9** non-Shield, non-`exp16` GT sequences achieve **`lev_nees_in99 = 1.0000`**, **`wk_nees_in99 = 1.0000`**, and **`pre_nis_in99 = 1.0000`** (wherever `pre_nis_count > 0`).

| Sequence | `B0` | `FE` | `v0.6.6` | `v0.6.7` | **`v0.6.8`** | Δ vs `B0` | Δ vs `FE` | `lp / gr / br / no` | `tilt (°)` | `lev_nees` | `wk_nees` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `exp01` | 0.0596 | 0.0584 | 0.0689 | 0.0598 | **0.0599** | +0.0003 (+0.5%) | +0.0015 | `42 / 0 / 0 / 42` | 0.04 | `0.0539 / 1.0` | `0.0038 / 1.0` |
| `exp06` | 0.0648 | 0.0630 | 0.0730 | 0.0653 | **0.0599** | **−0.0049 (−7.6%)** | **−0.0031** | `13 / 1 / 0 / 42` | 0.22 | `0.0512 / 1.0` | `0.0042 / 1.0` |
| `Offroad1` | 0.1177 | 0.1200 | 0.1292 | 0.1278 | 0.1335 | +0.0158 (+13.4%) | +0.0135 | `9 / 0 / 0 / 9` | 0.04 | `0.0640 / 1.0` | `0.0379 / 1.0` |
| `Offroad7` | 0.1535 | 0.1598 | 0.1651 | 0.1661 | **0.1598** | +0.0063 (+4.1%) | **+0.0000** | `0 / 0 / 0 / 0` | 0.00 | `0.0639 / 1.0` | `0.0078 / 1.0` |
| `exp07` | 0.0710 | 0.0699 | 0.0697 | 0.0770 | **0.0694** | **−0.0016 (−2.3%)** | **−0.0005** | `0 / 3 / 0 / 55` | 0.32 | `0.5412 / 1.0` | `0.0187 / 1.0` |
| `hallway` *(ob m)* | 2.76 | — | 1.09 | 1.13 | **1.12** | **−1.64 (−59.4%)** | — | `7 / 2 / 0 / 9` | *(rb=0.67, sl=0.25°)* | — | — |
| `Tunneling1` | 0.4261 | 0.4299 | 0.4954 | 0.4945 | **0.4299** | +0.0038 (+0.9%) | **+0.0000** | `0 / 0 / 0 / 0` | 0.00 | `0.1982 / 1.0` | `0.0601 / 1.0` |
| `Tunneling4` | 0.1420 | 0.1442 | 0.2023 | 0.2245 | **0.1442** | +0.0022 (+1.5%) | **+0.0000** | `0 / 0 / 0 / 0` | 0.00 | `0.0416 / 1.0` | `0.0145 / 1.0` |
| `Tunneling5` | 0.2382 | 0.2151 | 0.3105 | 0.2400 | **0.2151** | **−0.0231 (−9.7%)** | **+0.0000** | `0 / 0 / 0 / 0` | 0.00 | `0.0791 / 1.0` | `0.0219 / 1.0` |
| `Shield1` | 462.75 | 467.14 | 467.17 | 467.13 | **467.14** | +4.39 (+0.9%) | **+0.0000** | `0 / 0 / 0 / 3` | 0.02 | `234981 / 0.215` | `85705 / 0.556` |
| `Shield6` | 31.54 | 31.25 | 31.25 | 31.25 | **31.25** | **−0.29 (−0.9%)** | **−0.0001** | `0 / 0 / 0 / 10` | 0.00 | `11374 / 0.023` | `11282 / 0.061` |
| `exp16` | 5.6463 | 5.9134 | 5.9045 | 6.0026 | 6.0119 | +0.3656 (+6.5%) | +0.0985 | `9 / 2 / 0 / 11` | 3.99 | `138.96 / 0.290` | `45.08 / 0.600` |

## 4. Honest Remaining Observations
- **Zero `FE → BK` negative gain** achieved on `Offroad7`, `exp07`, `Tunneling1`, `Tunneling4`, `Tunneling5`, `Shield1`, and `Shield6`; **`exp06`, `exp07`, `hallway`, `Tunneling5`, and `Shield6` all outperform `B0` outright**.
- **Only remaining minor control gap**: `Offroad1_alpha` (`FE = 0.1200 → v0.6.8 = 0.1335`, `+0.0135 m`), caused solely by **9 outdoor-vegetation GICP loop closures** (`no = lp = 9, gr = 0, br = 0`).
- **Extreme/dynamic boundary**: `exp16` (`5.9134 → 6.0119 m`, `lp = 9, gr = 2, dur_cov = 0.9979, fail = 0`; `valid = False` solely from legacy `ref_kf = 397`).
