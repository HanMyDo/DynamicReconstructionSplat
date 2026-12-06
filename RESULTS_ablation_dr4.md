# Ablation: `ours` minus `van`  (tag `dr4`)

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
| Dynamic Replica 0cde48 | 30 | 960 | +7.57 | +8.01 | +6.31 | +0.0874 | -0.1018 | 960/960 |
| Dynamic Replica 216ba3 | 30 | 960 | +1.44 | +0.87 | +1.99 | +0.0119 | -0.0253 | 885/960 |
| **mean** | | | **+4.50** (2/2) | **+4.44** | +4.15 | +0.0496 | -0.0636 | 1845/1920 |

