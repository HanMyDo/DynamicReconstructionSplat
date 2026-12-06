# Ablation: `ours` minus `van`  (tag `drgt4`)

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
| Dynamic Replica 0cde48 | 30 | 960 | +7.47 | +7.79 | +6.36 | +0.0871 | -0.1011 | 960/960 |
| Dynamic Replica 216ba3 | 30 | 960 | +1.48 | +0.73 | +2.04 | +0.0122 | -0.0255 | 880/960 |
| **mean** | | | **+4.48** (2/2) | **+4.26** | +4.20 | +0.0497 | -0.0633 | 1840/1920 |

