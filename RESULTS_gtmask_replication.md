# Does the ablation survive ground-truth masks?

**Yes. +4.50 dB under our own detector, +4.48 dB under ground truth.**

## Why this run exists

Every ours-vs-vanilla number in the thesis is produced by a pipeline that
detects its own dynamic regions, and both arms are scored with a dynamic/static
split derived from those same masks. A reader is entitled to ask whether the
gain is an artefact of the detector — whether the method wins because it is
graded on its own answer sheet.

Dynamic Replica is the only dataset we have with **per-frame ground-truth
foreground masks**, so it is the only place that question can be answered.
The run is one variable: the identical two arms, the identical window grid, the
identical weights, with `--dyn_mask_dir` pointed at the ground-truth masks
instead of ours.

| arm | mask source |
|---|---|
| `dr4` | `..._cs256_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16` (ours, Oct 15 recipe) |
| `drgt4` | `mask_out/gtmask` — Dynamic Replica's own per-frame foreground masks |

Verified from each run's `eval_config.json`, not from the submit command.
Stride 4, 30 windows × 32 views = 960 paired samples per scene
(these scenes are 300 frames, so stride 8 does not fit).

## The comparison

| | overall | dynamic | static | SSIM | LPIPS | win rate |
|---|---|---|---|---|---|---|
| **ours − van, our masks** (`dr4`) | **+4.50** | +4.44 | +4.15 | +0.0496 | −0.0636 | 1845/1920 |
| **ours − van, GT masks** (`drgt4`) | **+4.48** | +4.26 | +4.20 | +0.0497 | −0.0633 | 1840/1920 |
| difference | **−0.02** | −0.18 | +0.05 | +0.0001 | +0.0003 | −5/1920 |

Per scene:

| scene | overall, our masks | overall, GT masks |
|---|---|---|
| Dynamic Replica 0cde48 | +7.57 | +7.47 |
| Dynamic Replica 216ba3 | +1.44 | +1.48 |

Both scenes are 2/2 positive under both mask sets, and the large-margin scene
stays the large-margin scene. Full tables: `RESULTS_ablation_dr4.md`,
`RESULTS_ablation_drgt4.md`.

## What is and is not comparable across the two tables

`overall`, SSIM, LPIPS and the win rate are **full-frame** measurements and are
directly comparable — the mask changes the method's input, not the metric.
These are the columns to quote, and they move by 0.02 dB, 0.0001 and 0.0003.

`dynamic` and `static` are **not** strictly comparable: swapping the mask
changes both which Gaussians the method treats as movers *and* which pixels the
split scores, so those two columns move for two reasons at once. The 0.18 dB
drop in `dynamic` is within that confound and should not be read as a loss.

## Why the two arms barely differ

The detector is accurate on these scenes — IoU 0.939 and 0.894, precision and
recall 0.92–0.97 (`tools/mask_iou.py`, `RESULTS_masks.md`). The remaining disagreement is mostly a
slight dilation: mean dynamic fraction 0.1076 vs 0.1069 on 0cde48 and
0.0995 vs 0.0937 on 216ba3. A few per cent of halo pixels do not change what
the compositing stage does.

## Renders

Checked, per the standing rule that nothing is concluded from a metric delta
alone. At matched frames the two arms are visually indistinguishable: the same
walking woman, the same sharpness, the same background. The only visible mask
difference is that the ground-truth annotation also labels a small toy animal on
the rug as foreground, which ours leaves static — and that has no effect on
either render.

## Scope of the claim

Two scenes, one dataset, stride 4. This does not show that the detector is
accurate everywhere — it is not; see the small-mover and camera-motion failures
in `RESULTS_masks.md`. What it shows
is narrower and is exactly what the objection asks for: **where the detector is
accurate, replacing it with ground truth does not change the measured benefit of
the dynamics stage.** The gain is produced by the compositing mechanism, not by
grading against our own masks.
