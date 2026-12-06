# The dynamic-region detector: how good is it, and where does it break?

The masks are an input to everything else in this project, so they need their
own evidence. This file collects it: an accuracy measurement against ground
truth, the cheap screen used to decide whether a sequence is usable at all, the
screen's one documented blind spot, and the two conditions under which the
detector fails outright.

Recipe under test throughout: flow residual + SAM 2 whole-sequence propagation,
`..._cs256_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16` (`cs128` for
tum_halfsphere). No per-dataset tuning anywhere below.

## 1. Accuracy against ground truth

Dynamic Replica is the only dataset we have with per-frame ground-truth
foreground masks. `tools/mask_iou.py`, all frames, no sampling:

| scene | IoU | precision | recall | predicted area | GT area |
|---|---|---|---|---|---|
| dynrep_0cde48 | **0.939** | 0.969 | 0.968 | 0.088 | 0.088 |
| dynrep_216ba3 | **0.894** | 0.918 | 0.972 | 0.094 | 0.089 |
| dynrep_06dcf6 | 0.000 | 0.000 | 0.000 | 0.062 | **0.003** |
| dynrep_151c87 | 0.008 | 0.008 | 0.998 | **0.966** | 0.008 |

**IoU 0.89–0.94 with precision and recall both 0.92–0.97** where the mover is a
normal size. This is the number to quote for detector quality. It supersedes an
older 0.50–0.81 figure, which measured the pre-October `cs512` mask set.

The two failures are not noise, they are the two failure *modes*, and both are
visible in the area columns: 06dcf6's mover is **0.3% of the frame** and the
detector fires on a blank wall instead; 151c87 masks **97% of the frame**.

## 2. The usability screen

Running peers and arms on a sequence costs hours of GPU, so each new sequence is
screened first on mean predicted dynamic area, which costs nothing once the
masks exist (`dyn_fraction_mean` in each mask set's `meta.json`).

Bands: **≤ 0.30 usable**, 0.30–0.47 marginal, **> 0.47 broken** (the whole frame
is being called dynamic).

| sequence | area | verdict |
|---|---|---|
| rgbd_bonn_removing_nonobstructing_box | 0.171 | usable ✅ |
| rgbd_bonn_crowd | 0.183 | usable ✅ |
| rgbd_dataset_freiburg3_walking_xyz | 0.192 | usable ✅ |
| rgbd_bonn_crowd3 | 0.216 | usable ✅ |
| rgbd_bonn_crowd2 | 0.237 | usable ✅ |
| rgbd_bonn_moving_obstructing_box | 0.299 | usable ✅ |
| rgbd_dataset_freiburg3_walking_halfsphere | 0.354 | marginal ⚠️ |
| rgbd_bonn_placing_nonobstructing_box | 0.429 | marginal ⚠️ |
| rgbd_bonn_removing_obstructing_box | 0.466 | marginal ⚠️ |
| rgbd_bonn_placing_obstructing_box | 0.491 | broken ⛔ |
| rgbd_bonn_placing_nonobstructing_box2 | 0.540 | broken ⛔ |
| rgbd_bonn_moving_nonobstructing_box2 | 0.579 | broken ⛔ |
| rgbd_bonn_moving_obstructing_box2 | 0.587 | broken ⛔ |
| rgbd_bonn_kidnapping_box2 | 0.588 | broken ⛔ |
| rgbd_bonn_removing_nonobstructing_box2 | 0.712 | broken ⛔ |
| rgbd_bonn_placing_nonobstructing_box3 | 0.747 | broken ⛔ |
| rgbd_bonn_kidnapping_box | 0.796 | broken ⛔ |
| rgbd_bonn_moving_nonobstructing_box | 0.878 | broken ⛔ |

**Ten of the fourteen Bonn sequences added in December are unusable.** That is a
result, not a setback: it is a face-valid, pre-registered exclusion criterion
applied before any score was computed, and the cause is legible — in those
sequences the camera sweeps hard while the object barely moves, so camera
parallax dominates the flow residual and the background is flagged.

The two marginal sequences that are nonetheless in the published eight deserve
naming rather than hiding: `removing_obstructing_box` at 0.466 is a ~40% false
positive on a *static* box, and it is the one sequence in the lead ablation that
goes negative (−0.52 dB). The screen predicted that.

## 3. ⛔ The screen's blind spot

**`dynrep_06dcf6` passes the screen at 0.062 and has IoU 0.000.** The ground
truth is a small dog on a carpet; our mask is a patch of blank wall. Zero
overlap, and the area statistic is perfectly healthy.

So the screen catches **over**-masking and cannot catch a **confident mis-fire
on a small mover**. Bonn has no ground truth, so the six Bonn sequences in the
published set are *screened*, not *validated*: their areas (0.171–0.299) sit
next to the two working Dynamic Replica scenes (0.088–0.094) rather than next to
06dcf6, and their overlays were inspected by eye, but the word to use in the
thesis is "screened".

## 4. Transfer to an unseen capture style

DyCheck (iPhone, portrait, object-centric hand-held captures — nothing like
Bonn's wheeled RGB-D rig) was screened with the recipe verbatim, no retuning:

| scene | frames | area | verdict |
|---|---|---|---|
| teddy | 472 | 0.257 | usable ✅ — a *cleaner* mask than most of our Bonn ones |
| spin | 426 | 0.239 | usable ✅ — some bleed onto the bench |
| space-out | 429 | 0.694 | broken ⛔ |

teddy's mask tracks the bear precisely and leaves the jacket, trousers, shoes
and bench untouched. **The detector transfers to a completely different capture
style with no retuning** — direct support for the training-free claim.

`space-out` is the best limitation figure in the project: the mask **inverts**.
The whole wall, the chairs and the floor are flagged dynamic and a halo around
the seated man is *excluded*. He is sitting still while the camera orbits. It is
the same failure as the ten broken Bonn sequences but far more legible to a
reader in a single frame.

DyCheck was screened only; no arms or peers were run on it.

## 5. The two failure conditions, stated for the limitations section

1. **Small movers.** ~9% of the frame works (IoU 0.89–0.94); 0.3–0.8% fails
   completely (IoU 0.000–0.008).
2. **Camera motion ≫ object motion.** The flow residual is dominated by
   parallax and the mask inverts onto the background. This is what removes ten
   of fourteen Bonn sequences and `space-out`.

Both are properties of a flow-residual detector, both are detectable before any
reconstruction is run (condition 2 by the screen, condition 1 only against
ground truth), and neither is hidden by the evaluation.

## 6. Does the detector's error affect the headline result?

No — see `RESULTS_gtmask_replication.md`. Swapping our masks for ground truth on
the two accurate scenes changes the ablation by 0.02 dB.
