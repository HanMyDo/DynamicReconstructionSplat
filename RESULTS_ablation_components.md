# Component ablation: what each part of the dynamics stage contributes

`COMPONENTS=1 TAGP=cmp ./chain_ablation.sh` — jobs 5893 / 5894 (crowd, TUM walking
xyz) 3 Dec 2026 and jobs 6045 / 6046 (Bonn removing box, TUM walking halfsphere)
4 Dec 2026. **Four sequences × five arms, 50 windows × 32 views = 1600 paired
samples per arm**, span 8.3 s (`frame_stride 8`, `num_frames 32`) — the rung the
baseline table is quoted at. Every arm ran in one allocation per sequence, so
sequence, windows, views, masks and weights are identical across arms and the join
is exact.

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
| `ours` | the adopted configuration `F` — `gate` plus the sampling and opacity group |

## Results — each arm minus `van`, mean over four sequences

| arm | overall | dynamic | static | SSIM | LPIPS | win rate |
|---|---|---|---|---|---|---|
| `pfd` | **−2.61** (1/4) | **−5.67** | +0.89 | +0.0035 | −0.0093 | 1831/6400 = 29% |
| `trk` | +0.35 (3/4) | +0.32 | +0.39 | +0.0064 | −0.0085 | 4576/6400 = 72% |
| `gate` | −0.10 (3/4) | −1.23 | +0.85 | +0.0116 | −0.0217 | 3246/6400 = 51% |
| `ours` | **+0.76** (3/4) | **+0.84** | +0.88 | +0.0237 | −0.0333 | 4694/6400 = 73% |

Per sequence, overall / dynamic:

| arm | crowd | removing box | halfsphere | xyz |
|---|---|---|---|---|
| `pfd` | −2.01 / −6.49 | **−7.65 / −10.75** | −0.90 / −4.33 | +0.13 / −1.10 |
| `trk` | +0.84 / +1.08 | −0.02 / −0.04 | +0.35 / +0.23 | +0.25 / +0.02 |
| `gate` | +0.56 / +0.08 | **−2.02 / −3.66** | +0.78 / −0.81 | +0.25 / −0.53 |
| `ours` | +1.84 / +3.27 | −0.52 / −1.32 | +1.17 / +0.66 | +0.56 / +0.74 |

The crowd and xyz columns are unchanged from the two-sequence run, so the second
submission reproduced the first exactly. The +0.76 also lands on the +0.77 recorded
for this rung before the component arms existed.

## `removing_obstructing_box` is a mask-precision failure, and it owns the mean

One sequence is negative for **every** arm and drags the four-sequence mean down by
roughly a dB. Excluding it, the means are `pfd` −0.93, `trk` +0.48, `gate` +0.53,
**`ours` +1.19 (3/3)**.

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

## How the gain decomposes

* **Relocation is the part that works on its own.** `trk` is the only single
  mechanism positive on the mean, and the only one that never does real harm: its
  worst sequence is −0.02. It carries +0.35 of the full +0.76 — about 46%, the same
  share the two-sequence run found.
* **Deletion alone is actively harmful**: −2.61 overall and −5.67 dynamic, winning
  29% of samples. It is nonetheless **+0.89 static** (+1.37 excluding the removing
  box), which is the cleanest available evidence for why our static bucket improves
  at all: an unhandled mover is reconstructed as static geometry at 32 per-frame
  positions and smears across the background, so removing it — by any means —
  cleans the static bucket. The static gain is not an artefact of relocation being
  accurate.
* **Flow gating trades dynamic for static, and at four sequences the trade is bad.**
  `gate` minus `trk` is −0.45 overall and −1.55 dynamic, with SSIM and LPIPS better.
  Adding `pfd` under a displacement clamp suppresses more than it relocates; with
  the removing box included, `gate` is **net negative** (−0.10) where the
  two-sequence run read +0.41. ⚠️ Neither `pfd` nor `gate` is a standalone-positive
  configuration — only `trk` and `ours` are.
* **The remaining group is the largest single contribution**: `ours` minus `gate` is
  +0.86 overall and **+2.07 dynamic**. That group is `dyn_nearest_source 4`,
  `src_window_dyn 8`, `dyn_unsupported static` with `dyn_unsup_gain 0.25`, and the
  three opacity knobs (`dyn_opacity_gain 4`, `dyn_conf_opacity 4.0`,
  `dyn_opacity_comp 1.0` — the last is inert in `F`).
  That step was split by the `fix` and `samp` arms — see the next section.
  ⚠️ `src_window_dyn 8` contributes nothing: it is subsumed by
  `dyn_nearest_source 4` at nf32 — see `RESULTS_src_window_sweep.md`.

## Splitting `gate` → `ours`: the `fix` and `samp` arms

`SPLIT=1` (jobs 5940/5941) and `SAMP=1` (jobs 6022/6023), same tag, same grid,
1600 samples per sequence. ⚠️ These two arms were run on **crowd and xyz only**, so
the step sizes below are the two-sequence ones (+0.79 for `gate` → `ours`, against
+0.86 over four). Two extra arms let that step be walked in three:

| step | flags changed | overall | dynamic | static | SSIM | LPIPS | win rate |
|---|---|---|---|---|---|---|---|
| `gate` → `samp` | `dyn_nearest_source 4`, `src_window_dyn 8` | **−0.36** (1/2) | **−1.61** | +0.22 | +0.0041 | −0.0062 | 27% |
| `samp` → `fix` | `dyn_unsupported static`, `dyn_unsup_gain 0.25` | +0.07 | +0.20 | +0.02 | +0.0004 | −0.0002 | — |
| `fix` → `ours` | `dyn_opacity_gain 4`, `dyn_conf_opacity 4.0` | **+1.09** (2/2) | **+3.63** | −0.23 | +0.0087 | −0.0079 | 83% |

The three steps sum to +0.80 against the +0.79 measured directly, so the chain is
internally consistent.

### What the three steps mean

**The unsupported-policy step is inert here** (+0.07 / +0.20, at or near the 0.006 dB
noise floor once spread over two sequences). `dyn_unsupported static` with
`dyn_unsup_gain 0.25` neither helps nor hurts at this rung.

**The sampling step costs dynamic quality on its own, and the renders say why.**
On crowd w225 — ground truth has two people — `gate` renders both as ghostly
washes over a hazy room; **`samp` loses the left person entirely** and leaves the
right one a translucent blue streak, on a visibly cleaner background. On tum_xyz
w35, `samp` has crisp static and **no visible person**. `fix` is indistinguishable
from `samp` in both, as its +0.07 predicts.

**The opacity step puts the movers back.** `ours` renders both of crowd's people
recognisably — cream sweater and dark jeans on the left, dark blue top on the
right — and gives tum_xyz's man his head, beard, shirt and legs.

⭐⭐⭐ **The matched pair is copy reduction ↔ opacity restoration.**
`dyn_nearest_source 4` and `src_window_dyn 8` cut how many composited copies each
mover gets; with fewer copies the accumulated alpha collapses and the mover fades
out, which is the −1.61. `dyn_opacity_gain 4` and `dyn_conf_opacity 4.0` put that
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

## Renders — they agree, and they explain the table

`tools/make_component_figure.py`, windows chosen by `ours` − `pfd` so the frame is
dominated by dynamic content rather than being an empty room.

**TUM walking xyz, windows 35 and 10** — the clearest decomposition figure in the
project. `van`: no person anywhere, a grey smear across the middle of the frame.
`pfd`: person absent, background the cleanest of all five arms. `trk`: the person
becomes a dark vertical streak in the wrong place. `gate`: background clean, mover
faint. **`ours`: the only arm that puts a recognisable person — head, dark shirt,
legs — at roughly the ground-truth position.** The metric ordering and the visual
ordering are the same.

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
cleanest of the five.

**Bonn removing box, window 230** — the failure case, read in full above: the
static box, `pfd`'s white holes through it, and `trk` as a no-op.

⭐ This is the honest argument for the adopted configuration over a hard drop: it is
not only better on average, it is **robust to an imperfect mask**. `pfd` is only as
good as mask precision; `ours` degrades gracefully where the mask is wrong — the
removing box puts a number on exactly that: −7.65 against −0.52.

## What this measurement is for

It changes one group of flags, holds everything else fixed, and needs no competitor,
so it is immune to the protocol objection that applies to the baseline tables. It
should lead the results chapter, with the five-arm figure beside it.
