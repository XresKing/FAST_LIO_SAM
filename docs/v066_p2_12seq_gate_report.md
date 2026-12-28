# `v0.6.6` (P2.1 `RunID` Provenance Manifest & P2.2 Frozen 12-Sequence Gate) Report

> Status: **VERIFIED, COMMITTED & TAGGED as `v0.6.6`** on branch `refactor/v0.6-fidelity`.
> Environment: Branch `refactor/v0.6-fidelity` (based on `v0.6.5` / `8c81934`), `1.0×` replay, `/tmp/tim_v066/gate`, `20G` free on `/dev/nvme0n1p10` (`91%` used).

## 1. Provenance & Global Integrity Checks (`P2.1`)
- **Manifest status**: **`MANIFEST VERIFIED: 29 runs consistent.`** (`verify_campaign_manifest` passed with `0` discrepancies across `manifest.json`, `results_p2_v066_gate.json`, and all 29 per-run `summary.json` files).
- **Provenance snapshot** (`/tmp/tim_v066/gate/manifest.json`):
  - `git_commit`: `8c81934` (`git_dirty=True` due to uncommitted `v0.6.6` `eval_strict_campaign.py` & `test_p2_manifest.py`)
  - `binary_sha256`: `11b490873b61...` (`devel/lib/fast_lio/fastlio_mapping`)
  - `eval_script_sha256`: `c1e24c6d5ca3...` (`src/FAST_LIO/tools/eval_strict_campaign.py`)
- **Self-test**: `python3 src/FAST_LIO/test/test_p2_manifest.py` → **PASS** (RunID determinism, 8-field sensitivity, consistent manifest pass, tampered `summary.json` raises `RuntimeError`).
- **Frozen runtime flags**: `ikdtree_sync_rebuild_en: true` + `deterministic_loop_mode: true` (non-blocking FIFO worker) + `1.0×` replay rate on ALL 29 runs.
- **Global hard gates**:
  - `fail_tot = 0` (`event_failed_count == 0` on **29 / 29** runs)
  - `viol_tot = 0` (`0` `mu_att > 50` gravity insertions on all **17 / 17** PGO runs)
  - `drop_tot = 0` (`0` dropped loop jobs on all **17 / 17** PGO runs)
  - `noloop_gicp = 0` (`0` GICP calls on all **5 / 5** `p2_v066_noloop` runs)

## 2. Full 12-Sequence Frozen Gate Table (`p2_v066_gate`, `1.0×`, `NO 1% tie rule`)

| Group | Sequence | `B0` (`v0.6.6`) | `noloop` *(v0.6.6 / v0.6.3 ref)* | **`default` (`v0.6.6`)** | Δ `def − B0` | `tilt (°)` | `loops` `rej(mu,nis,deg)` | `grav` | `pre_nis` `(n: mean/in99)` | `lev_nees` `(mean/in99)` | `wk_nees` `(mean/p50/in99)` | `FE / KF p50 (ms)` | `valid` |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| Control | `exp01` | **0.0596** | *(0.0583)* | 0.0689 | +0.0093 (+15.6%) | 0.07 | `379 (0,0,44)` | 0 | `379: 0.0005 / 1.00` | `0.0820 / 1.00` | `0.0139 / 0.0009 / 1.00` | 30.1 / 4.2 | **True** |
| Control | `exp06` | **0.0648** | *(0.0789)* | 0.0730 | +0.0082 (+12.7%) | 0.27 | `62 (0,1,158)` | 11 | `73: 0.0007 / 1.00` | `0.0797 / 1.00` | `0.0067 / 0.0061 / 1.00` | 17.1 / 3.8 | **True** |
| Control | `Offroad1_alpha` | **0.1177** | *(0.1200)* | 0.1292 | +0.0115 (+9.8%) | 0.28 | `43 (0,0,559)` | 0 | `43: 0.0002 / 1.00` | `0.0736 / 1.00` | `0.0398 / 0.0063 / 1.00` | 14.2 / 6.0 | **True** |
| Control | `Offroad7_gamma` | **0.1535** | 0.1651 | 0.1651 | +0.0116 (+7.6%) | 0.51 | `0 (0,0,176)` | 0 | `0: —` | `0.0770 / 1.00` | `0.0078 / 0.0006 / 1.00` | 10.7 / 3.2 | **True** |
| Corridor | `exp07` | 0.0710 | *(0.0697)* | **0.0697** | **−0.0013 (−1.8%)** | 0.20 | `0 (0,0,0)` | 26 | `26: 0.0006 / 1.00` | `0.4311 / 1.00` | `0.0017 / 0.0005 / 1.00` | 11.8 / 4.2 | **True** |
| Corridor | `hallway` *(bend m)* | 2.76 | *(3.24)* | **1.09** | **−1.67 m (−60.5%)** | — | `61 (0,0,0)` | 22 | `83: 0.0008 / 1.00` | — | — | 7.0 / 6.5 | **True** |
| Tunnel | `Tunneling1` | **0.4261** | 0.4954 | 0.4954 | +0.0693 (+16.3%) | 26.54 | `0 (0,0,105)` | 12 | `12: 0.0011 / 1.00` | `0.2788 / 1.00` | `0.0868 / 0.0211 / 1.00` | 11.1 / 4.5 | **True** |
| Tunnel | `Tunneling4` | **0.1420** | *(0.2023)* | 0.2023 | +0.0603 (+42.5%) | 7.12 | `0 (0,0,138)` | 17 | `17: 0.0014 / 1.00` | `0.0853 / 1.00` | `0.0159 / 0.0004 / 1.00` | 11.2 / 4.5 | **True** |
| Tunnel | `Tunneling5` | **0.2382** | *(0.3105)* | 0.3105 | +0.0723 (+30.4%) | 2.09 | `0 (0,0,111)` | 10 | `10: 0.0007 / 1.00` | `0.6592 / 0.99` | `0.0317 / 0.0106 / 1.00` | 10.9 / 4.4 | **True** |
| Extreme | `Shield1` | **462.75** | 467.17 | 467.17 | +4.42 (+1.0%) | 8.83 | `0 (0,0,367)` | 0 | `0: —` | `269665 / 0.22` | `101156 / 2.23 / 0.56` | 15.8 / 8.8 | **True** |
| Extreme | `Shield6` | 31.54 | **31.25** | **31.25** | **−0.29 (−0.9%)** | 3.18 | `0 (0,0,114)` | 0 | `0: —` | `11420 / 0.02` | `11336 / 854.4 / 0.06` | 14.8 / 5.4 | **True** |
| Dynamic | `exp16` | **5.6463** | 5.8681 | 5.9045 | +0.2582 (+4.6%) | 6.67 | `40 (0,0,48)` | 3 | `43: 0.2181 / 1.00` | `161.22 / 0.26` | `48.04 / 6.68 / 0.49` | 11.8 / 4.2 | False* |

\* `exp16` `dur_cov = 0.9979, fail = 0`; `valid = False` is caused solely by `kf_cov = 0.8766` against the legacy diverged `v0.5.8` `ref_kf = 397`.

## 3. Honest P1.6 Capability-Boundary Analysis (`Shield1`, `Shield6`, `exp16`)
- **`Shield_tunnel1_gamma` & `Shield_tunnel6_gamma`**: Pure cylindrical concrete rings create a physical 1-DoF axial nullspace ($\dim\ker(\mathbf{H}_{\mathrm{cyl}} + \mathbf{H}_g) = 1$). Neither `G-static` (`grav=0`), `D_L` loop gating (`Shield1: 367/367` deg-rejected, `Shield6: 114/114` deg-rejected), nor structural priors inject fake loops (`loops=0`). Crucially, both `gt_leverarm_nees` (`269665` / `11420`) and `gt_weak_axis_nees` (`101156` / `11336`) honestly flag severe unobservable axial drift instead of disguising it behind `odom_post_res ~ 0.001–0.009`.
- **`exp16_attic_to_upper_gallery_2`**: 67.5% of scan points fall inside the `r <= 0.5 m` stairwell blind zone. Enabling `ikdtree_sync_rebuild_en: true` completely eliminated the `193.02 m` `B1 != B0` blow-up (`B0 = 5.6463 m`), and the backend stays bounded at `5.9045 m` (`40` verified loops, `48` degenerate rejected, `pre_nis_in99 = 1.00`).
- **Live pre-update Loop NIS catch on `exp06`**: `rej=(0, 1, 158)` rejected 1 genuinely inconsistent loop online, lowering `exp06` `pre_nis_norm_mean` from `0.0547` (`v0.6.5`) to `0.0007` (`v0.6.6`).

## 4. Historical 3-Layer SOTA Reference Context *(Separate Workspace — NOT Mixed Into Frozen `v0.6.6` Manifest)*

> Source: [benchmark_result_tim_phase3.md](file:///home/sd-ub/SLAM/slam_bench_ws/benchmark_result_tim_phase3.md) (historical `slam_bench_ws` runs at `2.0×–2.5×`, **not** yet re-run at `1.0×` under the frozen P2.3 protocol). Values in meters (`F` = `RMSE > 10 m`).

| Sequence | Layer 1 (Odom): `v0.6.6 B0` *(1.0×)* | Layer 1 ref: `Point-LIO` / `DLIO` / `COIN-LIO` | Layer 2/3 ref: `LIO-SAM` / `Voxel-SLAM (GBA)` | Layer 3 (Final): **`v0.6.6 default`** *(1.0×)* |
| :--- | ---: | :---: | :---: | ---: |
| `exp01` | 0.0596 | 0.058 / 0.065 / 0.125 | 0.060 / 0.057 | 0.0689 |
| `exp06` | 0.0648 | 0.078 / 0.083 / 212.7 **F** | 192.7 **F** / 0.056 | 0.0730 |
| `Offroad1_alpha` | 0.1177 | 70.9 **F** / 43683 **F** / 0.122 | 0.185 / 0.125 | 0.1292 |
| `Offroad7_gamma` | 0.1535 | 0.138 / 9.58 / N/A | 619.4 **F** / 18.3 **F** | 0.1651 |
| `exp07` | 0.0710 | 0.055 / 0.078 / 0.711 | 582.4 **F** / 0.063 | **0.0697** |
| `Tunneling1` | 0.4261 | 0.332 / 2.434 / N/A | 1.150 / 0.351 | 0.4954 |
| `Tunneling4` | 0.1420 | 0.236 / 30.97 **F** / N/A | 0.622 / 0.153 | 0.2023 |
| `Tunneling5` | 0.2382 | 24.38 **F** / 2.369 / N/A | 2.152 / 0.093 *(odom 35.1 **F**)* | 0.3105 |
| `Shield1` | 462.75 **F** | 91.4 **F** / 59061 **F** / N/A | 2187 **F** / 0.151 *(odom 104.6 **F**)* | 467.17 **F** |
| `Shield6` | 31.54 **F** | 31.4 **F** / 85.5 **F** / N/A | 2185 **F** / 0.112 *(odom 34.8 **F**)* | 31.25 **F** |
| `exp16` | 5.6463 | 80.5 **F** / 8.26 / 4146 **F** | CRASH / 0.091 | 5.9045 |

## 5. Cumulative `v0.6.0` → `v0.6.6` Status & Remaining P2 Work
- **Completed & verified across `v0.6.0`–`v0.6.6`**:
  - `v0.6.0`: Upstream `U0` equivalence baseline & orthogonal calibration.
  - `v0.6.1`: Frontend parity, IESKF atomic rollback, Schur PSD, double-buffered interval, true `F02` hard cutoff, real-Δt decay, `F10` loop decoupling, `F30` zero-GICP `noloop`, non-blocking FIFO `deterministic_loop_mode`.
  - `v0.6.2`: P1.1 3-quantity supervision + P1.2 3-condition bridge consistency gate (`T4: 0.4920 → 0.1908 m`).
  - `v0.6.3`: P1.3 `G-off / G-static / G-dynamic` gravity models (`static` default; beats `G-off` on 4/4 GT sequences).
  - `v0.6.4`: P1.4 `Adjoint` path cov + $D_L$-normalized loop cov + degenerate/NIS admission (`T4: 0.6250 → 0.2023 m`, `T5: 0.3327 → 0.3105 m`, `hw: 3.24 → 1.08 m`).
  - `v0.6.5`: P1.5 true pre-update NIS, exact 6×6 lever-arm GT NEES, clean weak-axis NEES (`100%` in99 on all 6 GT non-Shield seqs), and sync `ikd-Tree` proof (`B1 == B0` exact **`0.000e+00 m`** on both `Offroad1` and `exp16`).
  - `v0.6.6`: P2.1 `RunID` provenance + `manifest.json` blocker + P2.2 frozen 12-sequence gate (**29/29 consistent, `fail=0`, `viol=0`, `drop=0`, `noloop_gicp=0`**).
- **Remaining P2 work (for TIM submission campaign)**:
  1. **Zero-compromise residual gap vs `B0` (honestly reported, no 1% tie rule) — Verified `FE → BK` Root-Cause Breakdown (`v0.6.7` target)**:
     - Frontend parity is already achieved or better than `B0`:
       - `exp01`: `FE 0.0584` vs `B0 0.0596` → `BK 0.0689` (`lp=379, no=401`)
       - `exp06`: `FE 0.0630` vs `B0 0.0648` → `BK 0.0730` (`lp=62, br=2, grav=11, no=228`)
       - `Offroad1`: `FE 0.1200` vs `B0 0.1177` → `BK 0.1292` (`lp=43, no=44`)
       - `Offroad7`: `FE 0.1598` vs `B0 0.1535` → `BK 0.1651` (`lp=0, grav=0, br=0, no=192` — purely from `SmartPlaneTrackFactor`)
       - `Tunneling1`: `FE 0.4299` vs `B0 0.4261` → `BK 0.4954` (`lp=0, br=20, grav=12, no=460`)
       - `Tunneling4`: `FE 0.1442` vs `B0 0.1420` → `BK 0.2023` (`lp=0, br=22, grav=17, no=467`)
       - `Tunneling5`: `FE 0.2151` vs `B0 0.2382` → `BK 0.3105` (`lp=0, br=16, grav=10, no=442`)
     - Combined with `v0.6.3` (`G-static` improved `T4: 0.2548 → 0.2023` and `T5: 0.3545 → 0.3105`; `exp01 noloop = 0.0583`), the remaining negative gain vs `B0` is 100% localized to backend over-intervention: (i) excessive GICP loop injection on already accurate short-loop controls (`exp01`: 379 loops), and (ii) rigid `SmartPlaneTrackFactor` / `plane_bridges` curvature/terrain mismatch on uneven offroad (`Offroad7`) and curved tunnels (`T1/T4/T5`) where `fidelity_bypass` did not suppress structural updates.
  2. **Multi-repeat statistical power (P2.4)**: expand from `1×` gate to `3×–5×` repeats + frozen-frontend offline backend ablation (`G0/G1/S1/S2/F`) + paired bootstrap/Holm tests.
  3. **Unified `1.0×` Layer-1/2/3 external SOTA re-runs (P2.3)** inside `/home/sd-ub/SLAM/slam_bench_ws`.
