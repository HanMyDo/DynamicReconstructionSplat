# Ablation: `ours` minus `van`  (tag `cmp8`)

One system, one group of flags switched off. Sequence, windows, views, masks
and weights are identical between the two arms; the join is per (window, view),
so `n` is a real paired-sample count and the win rate is exact.

⚠️ `dynamic` and `static` are differences of run-level means (they are not in
per_window.json), so they carry no win rate. For LPIPS, negative favours `ours`.

## What `van` actually is

| flag | `ours` | `van` |
|---|---|---|
| `dyn_conf_opacity` | `4.0` | `0.0` |
| `dyn_motion_knn` | `8` | `0` |
| `dyn_motion_max_disp_mult` | `3.0` | `0.0` |
| `dyn_motion_pred_bandwidth` | `1.5` | `0.0` |
| `dyn_motion_strict` | `True` | `False` |
| `dyn_motion_tracker` | `'raft'` | `'vggt'` |
| `dyn_nearest_source` | `4` | `0` |
| `dyn_opacity_comp` | `1.0` | `0.0` |
| `dyn_opacity_gain` | `4.0` | `1.0` |
| `dyn_unsup_gain` | `0.25` | `1.0` |
| `dyn_unsupported` | `'static'` | `'drop'` |
| `per_frame_dynamic` | `True` | `False` |
| `src_window_dyn` | `8` | `-1` |
| `track_dynamic` | `True` | `False` |

## Results

| sequence | windows | n | overall | dynamic | static | SSIM | LPIPS | win rate |
|---|---|---|---|---|---|---|---|---|
| Bonn crowd | 50 | 1600 | +1.84 | +3.27 | +1.59 | +0.0399 | -0.0701 | 1376/1600 |
| crowd2 | 50 | 1600 | +2.79 | +1.35 | +4.13 | +0.1301 | -0.1606 | 1520/1600 |
| crowd3 | 50 | 1600 | +3.00 | +1.29 | +4.51 | +0.0997 | -0.1370 | 1565/1600 |
| moving_obstructing_box | 50 | 1600 | +1.04 | +0.98 | +0.63 | +0.0159 | -0.0188 | 1198/1600 |
| removing_nonobstructing_box | 47 | 1504 | +2.01 | +1.38 | +2.14 | +0.0243 | -0.0403 | 1203/1504 |
| removing_obstructing_box | 50 | 1600 | -0.52 | -1.32 | +0.16 | -0.0144 | +0.0188 | 495/1600 |
| TUM walking halfsphere | 50 | 1600 | +1.17 | +0.66 | +1.32 | +0.0457 | -0.0529 | 1438/1600 |
| TUM walking xyz | 50 | 1600 | +0.56 | +0.74 | +0.45 | +0.0237 | -0.0289 | 1385/1600 |
| **mean** | | | **+1.49** (7/8) | **+1.04** | +1.87 | +0.0456 | -0.0612 | 10180/12704 |

