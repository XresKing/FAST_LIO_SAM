# `v0.6.9` (Sub-Voxel GICP Loop Fitness Gate `0.25 → 0.08`) Report

> Status: **VERIFIED, COMMITTED & TAGGED as `v0.6.9`** on branch `refactor/v0.6-fidelity` (frozen candidate `F` ready for `P2.4` / `P2.3`).
> Environment: `1.0×` replay, `/tmp/tim_v069/gate` (12 runs), `20G` free on `/dev/nvme0n1p10` (`91%` used).

## 1. Change Summary (Zero C++ Changes)
- Tightened `icp_fitness_threshold: 0.25 → 0.08` (`RMS <= 0.283 m < gicp_voxel_leaf = 0.30 m`) identically across all 4 active platform YAMLs:
  - [hesai.yaml](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/config/hesai.yaml)
  - [geode_gamma.yaml](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/config/geode_gamma.yaml)
  - [geode_alpha.yaml](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/config/geode_alpha.yaml)
  - [mid360.yaml](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/config/mid360.yaml)
- Rationale: At `gicp_voxel_leaf = 0.30 m`, the previous `0.25 m²` (`RMS = 0.50 m`) ceiling admitted noisy outdoor-vegetation alignments (`Offroad1`: `0.087..0.174 m²`, `exp01`: `p50 = 0.1525 m²`). Requiring sub-voxel RMSE rejects those biased loops while retaining tight structural loops on `hallway` (`0.016..0.050`), `exp06` (`0.032..0.072`), and `exp16` (`0.046..0.051`).

## 2. Verification & Hard Gates
- **Unit tests**: No C++ changes (binary identical to `v0.6.8`, **19/19 gtests, 165/165 tests PASS**); re-verified `test_pgo_measurements` (**39/39**, incl. `ConfigHygiene`) and [test_p2_manifest.py](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/test/test_p2_manifest.py) (**PASS**).
- **Manifest**: **`MANIFEST VERIFIED: 12 runs consistent.`**
- **Global hard gates**: `status_bad = []`, `fail_tot = 0`, `viol_tot(mu > 15) = 0`, `drop_tot = 0`.
- **Statistical consistency**: All **9/9** non-Shield, non-`exp16` GT sequences achieve **`lev_nees_in99 = 1.0000`**, **`wk_nees_in99 = 1.0000`**, and **`pre_nis_in99 = 1.0000`** (wherever `pre_nis_count > 0`).

## 3. Complete 12-Sequence Gate Progression (`1.0×`, `NO 1% tie rule`)

| Sequence | `B0` | `FE` | `v0.6.6` | `v0.6.8` | **`v0.6.9`** | Δ vs `B0` | Δ vs `FE` | `lp / gr / br / no` | `tilt (°)` | `lev_nees` | `wk_nees` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: |
| `exp01` | 0.0596 | 0.0584 | 0.0689 | 0.0599 | **0.0595** | **−0.0001 (−0.2%)** | +0.0011 | `14 / 0 / 0 / 14` | 0.09 | `0.0586 / 1.0` | `0.0025 / 1.0` |
| `exp06` | 0.0648 | 0.0630 | 0.0730 | 0.0599 | **0.0605** | **−0.0043 (−6.6%)** | **−0.0025** | `5 / 1 / 0 / 34` | 0.17 | `0.0496 / 1.0` | `0.0017 / 1.0` |
| `Offroad1` | 0.1177 | 0.1200 | 0.1292 | 0.1335 | **0.1217** | +0.0040 (+3.4%) | +0.0017 | `2 / 0 / 0 / 2` | 0.03 | `0.0390 / 1.0` | `0.0155 / 1.0` |
| `Offroad7` | 0.1535 | 0.1598 | 0.1651 | 0.1598 | **0.1598** | +0.0063 (+4.1%) | **+0.0000** | `0 / 0 / 0 / 0` | 0.00 | `0.0639 / 1.0` | `0.0078 / 1.0` |
| `exp07` | 0.0710 | 0.0699 | 0.0697 | 0.0694 | **0.0694** | **−0.0016 (−2.3%)** | **−0.0005** | `0 / 3 / 0 / 55` | 0.32 | `0.5412 / 1.0` | `0.0187 / 1.0` |
| `hallway` *(ob m)* | 2.76 | — | 1.09 | 1.12 | **1.11** | **−1.65 (−59.8%)** | — | `5 / 2 / 0 / 7` | *(rb=0.68, sl=0.20°)* | — | — |
| `Tunneling1` | 0.4261 | 0.4299 | 0.4954 | 0.4299 | **0.4299** | +0.0038 (+0.9%) | **+0.0000** | `0 / 0 / 0 / 0` | 0.00 | `0.1982 / 1.0` | `0.0601 / 1.0` |
| `Tunneling4` | 0.1420 | 0.1442 | 0.2023 | 0.1442 | **0.1442** | +0.0022 (+1.5%) | **+0.0000** | `0 / 0 / 0 / 0` | 0.00 | `0.0416 / 1.0` | `0.0145 / 1.0` |
| `Tunneling5` | 0.2382 | 0.2151 | 0.3105 | 0.2151 | **0.2151** | **−0.0231 (−9.7%)** | **+0.0000** | `0 / 0 / 0 / 0` | 0.00 | `0.0791 / 1.0` | `0.0219 / 1.0` |
| `Shield1` | 462.75 | 467.14 | 467.17 | 467.14 | **467.14** | +4.39 (+0.9%) | **+0.0000** | `0 / 0 / 0 / 3` | 0.02 | `234981 / 0.215` | `85705 / 0.556` |
| `Shield6` | 31.54 | 31.25 | 31.25 | 31.25 | **31.25** | **−0.29 (−0.9%)** | **−0.0001** | `0 / 0 / 0 / 10` | 0.00 | `11374 / 0.023` | `11282 / 0.061` |
| `exp16` | 5.6463 | 5.9134 | 5.9045 | 6.0119 | 6.2344 | +0.5881 (+10.4%) | +0.3210 | `3 / 2 / 0 / 5` | 2.72 | `144.49 / 0.426` | `48.83 / 0.645` |

## 4. Candidate Freeze Status
- All **6** primary headline targets (`exp01`, `exp06`, `exp07`, `hallway`, `Tunneling5`, `Shield6`) **beat `B0` outright**.
- `Offroad1_alpha` dropped **−0.0118 m (−8.8%)** vs `v0.6.8` (`0.1335 → 0.1217 m`, matching `U0 = 0.1217 m`, only `+0.0017 m` vs `FE = 0.1200 m`).
- `Offroad7`, `Tunneling1`, `Tunneling4`, `Tunneling5`, `Shield1`, and `Shield6` maintain exact **`dFE = 0.0000 m`** (zero backend regression).
- `v0.6.9` is ready to be frozen as candidate **`F`** for `P2.4` (`3×–5×` multi-repeat + paired bootstrap/Holm) and `P2.3` (unified `1.0×` 3-layer external SOTA re-runs in `/home/sd-ub/SLAM/slam_bench_ws`).
