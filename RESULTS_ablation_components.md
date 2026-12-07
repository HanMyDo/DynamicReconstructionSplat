# Component ablation: what each part of the dynamics stage contributes

**Eight sequences × seven arms**, 50 windows × 32 views per sequence (47 × 32 for
`removing_nonobstructing_box`, which is 494 frames long) = **12704 paired samples
per arm**, span 8.3 s (`frame_stride 8`, `num_frames 32`) — the rung the baseline
table is quoted at. All arms of a sequence ran in one allocation, so sequence,
windows, views, masks and weights are identical across arms and the join is exact.

Jobs 5893/5894, 5940/5941, 6022/6023, 6045/6046 (3–4 Dec 2026, the original four
sequences) and **6332–6347 (6–7 Dec 2026, the four Bonn sequences added in
December)**. The December jobs ran only the arms that were missing —
`ARMS="pfd trk gate"` filters the arm list without redefining any arm — so the
earlier rows are untouched and the new ones join them.

Tables built with `tools/make_ablation_table.py --tag cmp8 --arms <arm> van`, which
reads each arm's definition back out of `eval_config.json` and refuses to emit a row
whose arms disagree about the window grid.

## The arms

| arm | what is switched on, relative to `van` |
|---|---|
| `van` | nothing — the same system with the dynamics group off |
| `pfd` | `--per_frame_dynamic`: zero the opacity of Gaussians the mask calls dynamic |
| `trk` | `--track_dynamic` + RAFT, kNN 8, strict, bandwidth 1.5: relocate them along scene flow |
| `gate` | `pfd` + `trk` + `--dyn_motion_max_disp_mult 3.0`: flow-gated compositing |
| `samp` | `gate` + `dyn_nearest_source 4`, `src_window_dyn 8` |
| `fix` | `samp` + `dyn_unsupported static`, `dyn_unsup_gain 0.25` |
| `ours` | the adopted configuration `F` — `fix` plus the opacity group |

## Results — each arm minus `van`, mean over eight sequences

| arm | overall | dynamic | static | SSIM | LPIPS | win rate |
|---|---|---|---|---|---|---|
| `pfd` | **−1.55** (2/8) | **−4.69** | +2.13 | +0.0282 | −0.0407 | 4246/12704 = 33% |
| `samp` | −0.19 (6/8) | −2.51 | +2.19 | +0.0356 | −0.0553 | 6513/12704 = 51% |
| `fix` | +0.15 (6/8) | −1.91 | +2.23 | +0.0390 | −0.0586 | 6935/12704 = 55% |
| `gate` | +0.51 (7/8) | −1.01 | +1.95 | +0.0300 | −0.0457 | 7793/12704 = 61% |
| `trk` | +0.74 (7/8) | +0.26 | +1.13 | +0.0162 | −0.0205 | 9885/12704 = 78% |
| `ours` | **+1.49** (7/8) | **+1.04** | +1.87 | +0.0456 | −0.0612 | 10180/12704 = 80% |

Per sequence, overall / dynamic:

| arm | crowd | crowd2 | crowd3 | moving_obs | removing_non | removing_obs | halfsphere | xyz |
|---|---|---|---|---|---|---|---|---|
| `pfd` | −2.01 / −6.49 | −1.00 / −5.10 | +0.21 / −3.11 | −0.99 / −2.89 | −0.23 / −3.79 | **−7.65 / −10.75** | −0.90 / −4.33 | +0.13 / −1.10 |
| `trk` | +0.84 / +1.08 | +1.79 / −0.15 | +1.44 / −0.05 | +0.30 / +0.30 | +0.99 / +0.74 | −0.02 / −0.04 | +0.35 / +0.23 | +0.25 / +0.02 |
| `gate` | +0.56 / +0.08 | +1.34 / −1.43 | +1.36 / −1.43 | +0.08 / −0.66 | +1.74 / +0.36 | **−2.02 / −3.66** | +0.78 / −0.81 | +0.25 / −0.53 |
| `ours` | +1.84 / +3.27 | +2.79 / +1.35 | +3.00 / +1.29 | +1.04 / +0.98 | +2.01 / +1.38 | −0.52 / −1.32 | +1.17 / +0.66 | +0.56 / +0.74 |

⚠️ **Two means in this table changed sign or size when the sequence count doubled.**
`gate` was **−0.10 (3/4)** on the original four and is **+0.51 (7/8)** on all eight;
`trk` was +0.35 and is +0.74. The original four rows are byte-identical to before —
nothing was re-run — so this is the four new sequences, not drift. Section
*"Why `gate` moved"* below says what actually changed, and it is **not** that flow
gating got better at movers.

## `removing_obstructing_box` is a mask-precision failure, and it owns the mean

One sequence is negative for **every** arm. Excluding it, the seven-sequence means
are `pfd` −0.68, `samp` +0.49, `fix` +0.66, `gate` +0.87, `trk` +0.85,
**`ours` +1.77 (7/7)**.

The render says exactly what is wrong. Window 230 is a **close-up of the cardboard
box filling the entire frame, and nothing in it moves** — the person carries the box
away later in the sequence, not here. The mask calls ~40% of the frame dynamic
anyway. `van` reproduces the box essentially perfectly. `pfd` **blows the top-right
and right edge out to white** — deleting "dynamic" Gaussians punches holes in a
static box. `gate` washes a bright haze across the upper third and degrades the
lettering. **`trk` is indistinguishable from `van`**, as its −0.02 predicts.

⭐⭐ This is the sharpest statement of the robustness argument in the project:

* mechanisms that **delete** are only as good as mask precision, and fail
  catastrophically when it is wrong (−7.65, 0/1600 windows won);
* the mechanism that **relocates** degrades to a **no-op** when the mask is wrong,
  because relocating a Gaussian that did not move moves it by ≈ 0;
* the adopted configuration sits between them, losing 0.52 dB where a hard drop
  loses 7.65.

⛔ It also means `removing_obstructing_box` must not be presented as a dynamics
result. At this rung it is a *static* scene with a bad mask, and what it measures is
mask precision, not dynamic handling.

## ⭐⭐⭐ Why `gate` moved — and why it is not good news for flow gating

The four sequences added in December are three crowded lab scenes and one box
scene. In the crowded ones `van` is **catastrophic**: see
`figures/components_crowd3_w0155.png`, where `van` is an opaque soup of overlapping
translucent people covering the entire frame, the furniture barely visible behind
them. An unhandled mover is reconstructed as static geometry at 32 per-frame
positions, and with several movers that is 32 ghosts each.

So on those sequences **any** suppression mechanism earns an enormous static credit:
`gate` is +5.07 and +4.91 static on crowd2 and crowd3, against +1.53 on crowd. That
is where the overall sign flip comes from. Over the same two sequences `gate`'s
**dynamic is −1.43 and −1.43**, and its mean dynamic over all eight is still
**−1.01**. Flow gating did not get better at reconstructing movers; it was handed
more background smear to remove.

⛔ **So do not write "flow gating is a net positive".** Write: *gating suppresses
ghosting, and the busier the scene the more that is worth — but it still costs
dynamic quality, and only the full configuration recovers it.* `gate` and `pfd`
remain configurations that **no one should ship**; `trk` and `ours` are the only
standalone-positive arms, as they were at four sequences.

⭐⭐⭐ **The clearest demonstration in the project that PSNR rewards absence** is in
the same figure: on crowd3, `pfd` renders **no person at all** — a flawlessly clean,
empty room — and still scores **+0.21 overall and +5.77 static** against `van`. The
dynamic column is the only one that notices (−3.11). Any claim resting on overall
PSNR alone could be satisfied by deleting every mover in the scene.

## How the gain decomposes

* **Relocation is the part that works on its own.** `trk` is the only single
  mechanism positive on both overall (+0.74) and dynamic (+0.26), and the only one
  that never does real harm: its worst sequence is −0.02. It carries half of the
  full +1.49 and wins 78% of samples.
* **Deletion alone is actively harmful**: −1.55 overall and −4.69 dynamic. It is
  nonetheless **+2.13 static**, which is the cleanest available evidence for why our
  static bucket improves at all: removing a mover — by any means — cleans the
  background. The static gain is not an artefact of relocation being accurate.
* **Flow gating trades dynamic for static.** `gate` minus `trk` is −0.23 overall and
  −1.27 dynamic, with SSIM and LPIPS better. Adding `pfd` under a displacement clamp
  suppresses more than it relocates.
* **The refinement group is the largest single contribution**: `ours` minus `gate`
  is **+0.98 overall and +2.05 dynamic** — the only step that moves the dynamic
  column decisively positive. Split in three below.

## Splitting `gate` → `ours`: the `fix` and `samp` arms

Now at **eight sequences**, matching the rest of the table (jobs 6336–6347 added the
six that were missing). The three steps:

| step | flags changed | overall | dynamic | static | SSIM | LPIPS |
|---|---|---|---|---|---|---|
| `gate` → `samp` | `dyn_nearest_source 4`, `src_window_dyn 8` | **−0.70** | **−1.50** | +0.24 | +0.0056 | −0.0096 |
| `samp` → `fix` | `dyn_unsupported static`, `dyn_unsup_gain 0.25` | +0.34 | +0.60 | +0.04 | +0.0034 | −0.0033 |
| `fix` → `ours` | `dyn_opacity_gain 4`, `dyn_conf_opacity 4.0` | **+1.34** | **+2.95** | −0.36 | +0.0066 | −0.0026 |

The three steps sum to +0.98 overall and +2.05 dynamic, exactly the directly
measured `gate` → `ours`, so the chain is internally consistent.

⭐ **All three signs replicate the two-sequence reading** (−0.36 / +0.07 / +1.09) at
four times the data, with larger magnitudes. The one qualitative change is the
middle step: the unsupported policy was *inert* at n=2 (+0.07) and is **real but
small at n=8 (+0.34)**.

### What the three steps mean

**The sampling step costs dynamic quality on its own, and the renders say why.**
On crowd w225 — ground truth has two people — `gate` renders both as ghostly
washes over a hazy room; **`samp` loses the left person entirely** and leaves the
right one a translucent blue streak, on a visibly cleaner background. On tum_xyz
w35, `samp` has crisp static and **no visible person**.

**The opacity step puts the movers back.** `ours` renders both of crowd's people
recognisably — cream sweater and dark jeans on the left, dark blue top on the
right — and gives tum_xyz's man his head, beard, shirt and legs.

⭐⭐⭐ **The matched pair is copy reduction ↔ opacity restoration.**
`dyn_nearest_source 4` and `src_window_dyn 8` cut how many composited copies each
mover gets; with fewer copies the accumulated alpha collapses and the mover fades
out, which is the −1.50. `dyn_opacity_gain 4` and `dyn_conf_opacity 4.0` put that
alpha back, weighted by track support. Run together they buy what neither buys
alone: **few copies gives the clean background, boosted confidence-weighted alpha
gives the solid mover.** `gate` has the opposite trade — many copies at full
opacity, so both the room and the people are washed out.

⛔ **So the refinement group is not decomposable by single-flag subtraction.** Its
members interact, and their individual signs depend on what else is on: both
sampling flags were originally adopted as leave-one-out tests from the full
configuration, with renders agreeing, and both are negative here when added to
`gate` with the opacity gain absent. Both measurements are correct; they answer
different questions. **Report `gate` → `ours` as one refinement group**, and use
the three-step walk to explain the mechanism rather than to attribute credit.

⚠️ `src_window_dyn 8` contributes nothing on its own: it is subsumed by
`dyn_nearest_source 4` at nf32 — see `RESULTS_src_window_sweep.md`.

## Renders — they agree, and they explain the table

`tools/make_component_figure.py`, windows chosen by `ours` − `pfd` so the frame is
dominated by dynamic content rather than being an empty room.

**Bonn crowd3, window 155** (`figures/components_crowd3_w0155.png`) — the best
single decomposition figure in the project, and the one to print. Ground truth is a
man in a grey sweater holding a laptop with a second person entering at the left.
`van` is a wall of overlapping translucent ghosts. `pfd` is a **spotless empty
room** — every mover deleted. `trk` still has ghosts everywhere and a smeared
person. `gate` clears most of the room but the man is a faint wash. **`ours` is the
only arm that renders him solidly** — grey sweater, blue collar, beard, jeans, the
arm holding the laptop — on a clean background. Metric order and visual order agree.

**TUM walking xyz, windows 35 and 10.** `van`: no person anywhere, a grey smear
across the middle of the frame. `pfd`: person absent, background the cleanest of
all arms. `trk`: the person becomes a dark vertical streak in the wrong place.
`gate`: background clean, mover faint. **`ours`: the only arm that puts a
recognisable person — head, dark shirt, legs — at roughly the ground-truth
position.**

**Bonn crowd, windows 45 and 60** — the ground truth of both windows is an **empty
room**, and the arms still differ sharply. `pfd` punches a **white hole through a
static chair**: the mask has a false positive there, and a hard drop deletes real
furniture. `trk` smears relocated content across a static desk. `gate` and `ours`
are both close to the ground truth. So crowd's −6.49 dynamic for `pfd` is mostly
**mask false positives being deleted**, not movers being handled badly.

**TUM walking halfsphere, window 25** — a ghost-removal win rather than a
mover-reconstruction win, which is what its +1.32 static against +0.66 dynamic
predicts. The ground truth is a desk scene with the walker out of frame; `van`
renders a **brown person-shaped smear across the middle of the desk**. `pfd`
removes it but blows the ceiling out to white. `gate` and `ours` both clear the
smear and leave the monitors, keyboards, poster and bottle legible, `ours` the
cleanest.

**Bonn removing box, window 230** — the failure case, read in full above.

⚠️ The renders above were inspected for the original four sequences and for
crowd3. crowd2, moving_obs and removing_non have metrics only.

⭐ This is the honest argument for the adopted configuration over a hard drop: it is
not only better on average, it is **robust to an imperfect mask**. `pfd` is only as
good as mask precision; `ours` degrades gracefully where the mask is wrong — the
removing box puts a number on exactly that: −7.65 against −0.52.

## What this measurement is for

It changes one group of flags, holds everything else fixed, and needs no competitor,
so it is immune to the protocol objection that applies to the baseline tables. It
should lead the results chapter, with the crowd3 component figure beside it.
