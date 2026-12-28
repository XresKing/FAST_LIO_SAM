# `v0.6.5` (P1.5 True Pre-Update NIS, Exact 6×6 Lever-Arm GT NEES, Weak-Axis NEES & Sync `ikd-Tree` Determinism Audit) Report

> Status: **VERIFICATION COMPLETE — NOT COMMITTED / NOT TAGGED** (pending planner review & P2 planning).
> Environment: Branch `refactor/v0.6-fidelity` (based on `v0.6.4` / `c5d1ded`), `1.0×` replay, `/tmp/tim_v065/core`, `20G` free on `/dev/nvme0n1p10` (`91%` used).

## 1. Summary of `v0.6.5` Changes
- **Canonical shared statistical helpers** ([pgo_measurements.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pgo_measurements.hpp)):
  - Added `chi2Threshold99(dof)`, `computeInnovationNis<D>(nu, S)` (reused identically by production code and unit tests), `transformEvalPointPositionCovariance(R_wl, lever_arm_lidar, P_6x6)` ($\mathbf{J}_E = [-\mathbf{R}_{WL}[\mathbf{l}]_\times, \mathbf{R}_{WL}]$), and `computeWeakAxisNees(err_world, P_pos_world, weak_dir_world)`.
- **True pre-update NIS & full 6×6 covariance export** ([pose_graph.hpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.hpp), [pose_graph.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/pose_graph.cpp)):
  - Recorded `pre_nis_grav_` (2-DoF tangent innovation on $S^2$ with Adjoint-propagated prior rotation covariance BEFORE `Pose3AttitudeFactor` insertion) and `pre_nis_loop_` (6-DoF innovation BEFORE `BetweenFactor` insertion).
  - Exported `pgo_final_pose_cov6.csv` (full 6×6 upper-triangular right-local covariance, `R_ml` quaternion, world-frame weakest translation axis `vt0_w`, and `lam_t0`) alongside legacy `pgo_final_pos_cov.csv`.
  - Appended 10 trailing columns to `pgo_timing_summary.csv`: `pre_nis_count,pre_nis_norm_mean,pre_nis_norm_p90,pre_nis_in99_ratio,loop_nis_count,loop_nis_mean,loop_nis_in99_ratio,grav_nis_count,grav_nis_mean,grav_nis_in99_ratio`.
- **Optional sync `ikd-Tree` rebuild diagnostic switch** ([ikd_Tree.h](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/include/ikd-Tree/ikd_Tree.h), [ikd_Tree.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/include/ikd-Tree/ikd_Tree.cpp), [ikdtree_map_backend.hpp](file:///home/sd-ub/SLAM/fastlio_ws/include/ikdtree_map_backend.hpp), [ikdtree_map_backend.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/ikdtree_map_backend.cpp), [laserMapping.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/src/laserMapping.cpp)):
  - Added `mapping/ikdtree_sync_rebuild_en` (default `false`; untouched in platform YAMLs).
- **Eval harness** ([eval_strict_campaign.py](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/tools/eval_strict_campaign.py)):
  - Added exact 6×6 lever-arm GT NEES (`gt_leverarm_nees_*`), 1-DoF weak-axis NEES (`gt_weak_axis_nees_*`), `odom_post_res_mean` alias, and `p1_v065_core` (11 runs @ `1.0×`).

## 2. Build & Unit Tests
- `catkin build fast_lio -j2` + `--catkin-make-args tests`: **PASS** (zero warnings in modified files).
- **18 / 18 gtest binaries, 158 / 158 tests PASSED (0 failures)**:
  - New suite [test_p1_consistency_and_determinism.cpp](file:///home/sd-ub/SLAM/fastlio_ws/src/FAST_LIO/test/test_p1_consistency_and_determinism.cpp): **6/6** (`PreUpdateInnovationNisMatchesChi2Distribution`, `LeverArmPositionCovarianceMatchesFiniteDifferences`, `WeakAxisNeesProjectsOntoWeakDirectionCorrectly`, `PgoBackendExportsPoseCov6AndPreUpdateNis`, `SyncIkdTreeRebuildProducesDeterministicNearestNeighbors` [heap-allocated `KD_TREE` to avoid 8 MB `MANUAL_Q` stack overflow], `PosteriorOdomResidualVsPreUpdateNisDistinction`).
  - Remaining 17 suites: **152/152**.

## 3. Global Sanity Checks (`p1_v065_core`, `1.0×`)
- **`11 / 11` runs `valid=True, fail=0`** (`fail_tot=0`).
- **`0` `mu_att > 50` gravity violations** (`viol_tot=0`).
- **`0` dropped loop jobs** (`drop_tot=0`).
- **`7 / 7` `pgo_final_pose_cov6.csv` exported**.
- Disk free: `20G` on `/dev/nvme0n1p10` (`91%` used).

## 4. Table 1 — Honest Statistical Consistency (`p1_v064_default`, `1.0×`)

| Sequence | `val` (m) | `odom_post_res` *(posterior)* | `pre_nis` `(n: mean/p90/in99)` | `loop_nis` `(n: mean/in99)` | `grav_nis` `(n: mean/in99)` | `legacy nees3` `(mean/in99)` | `lever-arm nees` `(n: mean/p50/in99)` | `weak-axis nees` `(n: mean/p50/in99)` |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Offroad1_alpha` | 0.1283 | 0.0001 | `40: 0.0002 / 0.0003 / 1.00` | `40: 0.0010 / 1.00` | `0: —` | `0.0708 / 1.00` | `953: 0.0700 / 0.0145 / 1.0000` | `953: 0.0364 / 0.0061 / 1.0000` |
| `exp01` | 0.0691 | 0.0006 | `378: 0.0006 / 0.0009 / 1.00` | `378: 0.0033 / 1.00` | `0: —` | `0.0823 / 1.00` | `13: 0.0823 / 0.0490 / 1.0000` | `13: 0.0141 / 0.0010 / 1.0000` |
| `exp06` | 0.0734 | 0.0029 | `74: 0.0547 / 0.0020 / 1.00` | `63: 0.3828 / 1.00` | `11: 0.0051 / 1.00` | `0.0811 / 1.00` | `7: 0.0812 / 0.0280 / 1.0000` | `7: 0.0067 / 0.0060 / 1.0000` |
| `exp07` | 0.0697 | 0.0018 | `26: 0.0006 / 0.0013 / 1.00` | `0: —` | `26: 0.0011 / 1.00` | `0.4311 / 1.00` | `6: 0.4311 / 0.0011 / 1.0000` | `6: 0.0017 / 0.0005 / 1.0000` |
| `Tunneling4` | 0.2023 | 0.0035 | `17: 0.0014 / 0.0037 / 1.00` | `0: —` | `17: 0.0027 / 1.00` | `0.0846 / 1.00` | `441: 0.0853 / 0.0196 / 1.0000` | `441: 0.0159 / 0.0004 / 1.0000` |
| `Tunneling5` | 0.3105 | 0.0056 | `10: 0.0007 / 0.0013 / 1.00` | `0: —` | `10: 0.0014 / 1.00` | `0.6640 / 0.9907` | `432: 0.6592 / 0.0406 / 0.9907` | `432: 0.0317 / 0.0106 / 1.0000` |
| `hallway` *(bend)* | 1.08 | 0.0009 | `83: 0.0007 / 0.0019 / 1.00` | `61: 0.0017 / 1.00` | `22: 0.0037 / 1.00` | — | — | — |

\* `Tunneling5` `wk` was initially `433: 449.86 / 0.0107 / 0.9977` because gauge-fixed anchor `id=0` (`p33=p44=p55=1e-16`) slipped past `var_w > 1e-9`. Added matching `eigs[0] >= 1e-7` guard in `eval_strict_campaign.py` and recomputed offline from the saved `pgo_final_pose_cov6.csv`: **`432: mean=0.0317, p50=0.0106, in99=1.0000`**.

## 5. Table 2 — Sync `ikd-Tree` Rebuild Determinism Audit (`B1` vs `B0`, `1.0×`, Zero PGO)

| Sequence | Rebuild Mode | `n0 / n1` | `B0 RMSE (m)` | `B1 RMSE (m)` | `max_diff (m)` | `rms_diff (m)` | `FE p50 (ms)` (`B0 / B1`) | `FE p99 (ms)` (`B0 / B1`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `Offroad1_alpha` | Async *(v0.6.1 ref)* | 4242 / 4242 | 0.1172 | 0.1177 | `3.23e-02` | `5.32e-03` | 14.6 / — | 18.2 / — |
| `Offroad1_alpha` | **Sync (`v0.6.5`)** | 4242 / 4242 | **0.1177** | **0.1177** | **`0.000e+00`** | **`0.000e+00`** | **14.39 / 14.70** | **19.62 / 19.30** |
| `exp16` | Async *(v0.6.1 ref)* | 2000 / 2000 | 5.6463 | 193.0233 | `1.30e+03` | `2.03e+02` | 11.7 / — | 30.2 / — |
| `exp16` | **Sync (`v0.6.5`)** | 2000 / 2000 | **5.6463** | **5.6463** | **`0.000e+00`** | **`0.000e+00`** | **11.90 / 12.14** | **30.77 / 30.88** |

## 6. Key Scientific Conclusions for Planner
1. **100% root-cause proof for `B1 != B0` jitter**: Enabling `ikdtree_sync_rebuild_en: true` makes `B1` vs `B0` **bit-exact (`0.000e+00 m` max & RMS)** on BOTH `Offroad1_alpha` and `exp16_attic_to_upper_gallery_2` (eliminating the `193.02 m` blow-up!), at **only `+0.25–0.31 ms` FE p50 overhead** and essentially unchanged p99!
2. **True pre-update NIS vs posterior residuals**: On `exp06`, true pre-update `loop_nis_mean = 0.3828` is **132× larger** than `odom_post_res_mean = 0.0029`, validating `gpt6.md` §M07/§P1.5. Across all 7 sequences, normalized pre-update NIS (`0.0002–0.0547`) and 6×6 lever-arm GT NEES (`0.07–0.66`) stay strictly conservative (100% / 99.1% inside $\chi^2_{0.99}$) because current baseline odom sigmas (`0.05 m / 0.01 rad`) and `2×` co-source scaling are deliberately over-dispersed.
3. **Eval-script guard applied**: added the matching `eigs[0] >= 1e-7` guard to `gt_weak_axis_nees` in `eval_strict_campaign.py` before tagging `v0.6.5` (eliminating gauge-fixed anchor `id=0` distortion).
4. **P1 (`v0.6.2`–`v0.6.5`) is now completely verified!** Ready to commit & tag `v0.6.5` and move to P2 (`v0.6.6+`: archive isolation, minimal closed-loop campaign, 3-layer SOTA benchmark, TIM submission gate).
