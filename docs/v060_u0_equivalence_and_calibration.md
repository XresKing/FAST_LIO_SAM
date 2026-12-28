# `v0.6.0` (P0.1) Report: Upstream `FAST-LIO2` (`U0`) Equivalence, Orthogonal Calibration & Raw Bag Timestamp Audit

## 1. `U0` vs `B0` vs `B1` (Read-Only Diag) vs `B2` (`mu_ieskf_decouple_en`) at `1.0×`

| Sequence | `U0` RMSE (m) | `B0` RMSE (m) | `B1` RMSE (m) | `B2` RMSE (m) | `U0` vs `B0` max/rms (m) | `B1` vs `B0` max/rms (m) | `B2` vs `B0` max/rms (m) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `exp01_construction_ground_level` | 0.0553 (n=13) | 0.0566 (n=13) | 0.0565 (n=13) | 0.0565 (n=13) | 1.41e-02/4.84e-03 (n=2274) | 2.85e-03/3.30e-04 (n=2274) | 2.85e-03/3.30e-04 (n=2274) |
| `exp07_long_corridor` | 0.0753 (n=6) | 0.0737 (n=6) | 0.0737 (n=6) | 0.0738 (n=6) | 1.04e-01/2.35e-02 (n=1319) | 0.00e+00/0.00e+00 (n=1319) | 6.95e-02/1.38e-02 (n=1319) |
| `Offroad1_alpha` | 0.1217 (n=4242) | 0.1451 (n=4242) | 0.1451 (n=4242) | 0.1451 (n=4242) | 3.37e+00/1.53e+00 (n=4242) | 0.00e+00/0.00e+00 (n=4242) | 0.00e+00/0.00e+00 (n=4242) |
| `Tunneling_tunnel4_gamma` | 0.1538 (n=1854) | 0.1661 (n=1854) | 0.1661 (n=1854) | 0.1661 (n=1854) | 6.87e-01/2.03e-01 (n=2236) | 0.00e+00/0.00e+00 (n=2236) | 0.00e+00/0.00e+00 (n=2236) |
| `Tunneling_tunnel5_gamma` | 0.1610 (n=2054) | 1.5460 (n=2054) | 1.5460 (n=2054) | 1.8091 (n=2054) | 3.14e+00/1.94e+00 (n=2316) | 0.00e+00/0.00e+00 (n=2316) | 6.52e-01/3.48e-01 (n=2316) |
| `exp16_attic_to_upper_gallery_2` | 2.2324 (n=1008) | 23.2458 (n=1008) | 23.2458 (n=1008) | 155.4221 (n=1008) | 8.87e+01/3.09e+01 (n=2000) | 0.00e+00/0.00e+00 (n=2000) | 9.40e+02/1.67e+02 (n=2000) |

## 2. `U0` Upstream `avia.yaml` Defaults (`pfn=3, it=4, s=0.5, fov=180`, `1.0×`)

| Sequence | `U0` (`pfn=2,it=3`) | `U0` (`avia default`) | `B0` (`pfn=3,it=4,fov=180`) |
| :--- | ---: | ---: | ---: |
| `Tunneling_tunnel4_gamma` | 0.1538 | 0.1560 | 0.1420 |
| `Tunneling_tunnel5_gamma` | 0.1610 | 0.5040 | 0.2382 |

## 3. Platform-Level Orthogonal Sampling Calibration (`B0`, `1.0×`)

| Mode | Params | `exp01` (Hesai) | `Offroad1` (VLP-16) | `Tunneling4` (Avia) | `Tunneling5` (Avia) | `FE p50/p99` (`T5`, ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `p0_b0_clean` | pfn=2,it=3,s=0.5 (cur) | 0.0566 | 0.1451 | 0.1661 | 1.5460 | 13.2/22.0 |
| `p0_cal_pfn1_it3_s05` | pfn=1,it=3,s=0.5 | 0.0575 | 0.1242 | 0.1404 | 0.5741 | 19.1/29.2 |
| `p0_cal_pfn3_it3_s05` | pfn=3,it=3,s=0.5 | 0.0581 | 0.1219 | 0.1456 | 0.1884 | 10.7/19.2 |
| `p0_cal_pfn2_it4_s05` | pfn=2,it=4,s=0.5 | 0.0563 | 0.1437 | 0.1476 | 0.1645 | 13.2/19.4 |
| `p0_cal_pfn3_it4_s05` | pfn=3,it=4,s=0.5 | 0.0583 | 0.1219 | 0.1420 | 0.2382 | 10.7/18.2 |
| `p0_cal_pfn2_it3_s03` | pfn=2,it=3,s=0.3 | 0.0587 | 0.1397 | 0.1474 | 0.1617 | 21.5/32.7 |
| `p0_cal_pfn3_it4_s03` | pfn=3,it=4,s=0.3 | 0.0580 | 0.1231 | 0.1398 | 0.1466 | 17.0/24.9 |
| `p0_cal_pfn3_it4_s05_fov180` | pfn=3,it=4,s=0.5,fov=180 | 0.0587 | 0.1224 | 0.1420 | 0.2382 | 10.7/16.4 |

## 4. Raw Bag Timestamp & Empty-IMU Audit (`E07` & `E04`)

| Sequence | Platform | Scans | `Δt_tail` mean/p99/max (ms) | `>1 ms` (%) | Neg-t scans | IMU n | IMU gap p99/max (ms) | Empty-IMU scans (`E04`) |
| :--- | :---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: |
| `exp16_attic_to_upper_gallery_2` | hesai | 2003 | 0.00/0.00/0.00 | 0.0% | 0 | 79958 | 2.5/2.5 | 0 |
| `exp01_construction_ground_level` | hesai | 2277 | 0.00/0.00/0.00 | 0.0% | 0 | 90917 | 2.5/2.5 | 0 |
| `Offroad1_alpha` | alpha | 4257 | 0.00/0.00/0.00 | 0.0% | 4257 | 42450 | 10.8/15.8 | 11 |
| `Tunneling_tunnel5_gamma` | gamma | 2319 | 0.00/0.00/0.00 | 0.0% | 0 | 23194 | 10.7/15.8 | 0 |
| `Shield_tunnel1_gamma` | gamma | 5427 | 0.00/0.00/0.00 | 0.0% | 0 | 54276 | 10.8/15.9 | 0 |
