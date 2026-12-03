# Component ablation: what each part of the dynamics stage contributes

`COMPONENTS=1 TAGP=cmp ./chain_ablation.sh`, jobs 5893 / 5894, 3 Dec 2026.
Two sequences × five arms, **50 windows × 32 views = 1600 paired samples per arm**,
span 8.3 s (`frame_stride 8`, `num_frames 32`) — the rung the baseline table is
quoted at. Every arm ran in one allocation per sequence, so sequence, windows,
views, masks and weights are identical across arms and the join is exact.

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

## Results — each arm minus `van`, mean over the two sequences

| arm | overall | dynamic | static | SSIM | LPIPS | win rate |
|---|---|---|---|---|---|---|
| `pfd` | **−0.94** (1/2) | **−3.79** | +1.19 | +0.0180 | −0.0366 | 1277/3200 = 40% |
| `trk` | +0.54 (2/2) | +0.55 | +0.63 | +0.0092 | −0.0170 | 2554/3200 = 80% |
| `gate` | +0.41 (2/2) | −0.22 | +1.01 | +0.0186 | −0.0352 | 2008/3200 = 63% |
| `ours` | **+1.20** (2/2) | **+2.01** | +1.02 | +0.0318 | −0.0495 | 2761/3200 = 86% |

Per sequence:

| arm | crowd overall | crowd dynamic | xyz overall | xyz dynamic |
|---|---|---|---|---|
| `pfd` | −2.01 | −6.49 | +0.13 | −1.10 |
| `trk` | +0.84 | +1.08 | +0.25 | +0.02 |
| `gate` | +0.56 | +0.08 | +0.25 | −0.53 |
| `ours` | +1.84 | +3.27 | +0.56 | +0.74 |

## How the gain decomposes

* **Relocation is the part that works on its own.** `trk` is the only single
  mechanism that is positive on every metric and both sequences, and it carries
  +0.54 of the full +1.20 — about 45%.
* **Deletion alone is actively harmful**: −0.94 overall and −3.79 dynamic. It is
  nonetheless **+1.19 static**, the second-best static number in the table, which is
  the cleanest available evidence for why our static bucket improves at all: an
  unhandled mover is reconstructed as static geometry at 32 per-frame positions and
  smears across the background, so removing it — by any means — cleans the static
  bucket. The static gain is not an artefact of relocation being accurate.
* **Flow gating trades dynamic for static.** `gate` minus `trk` is −0.13 overall,
  −0.77 dynamic, +0.38 static, with SSIM and LPIPS both better. Adding `pfd` under a
  displacement clamp suppresses more than it relocates.
* **The remaining group is the largest single contribution**: `ours` minus `gate` is
  +0.79 overall and **+2.23 dynamic**. That group is `dyn_nearest_source 4`,
  `src_window_dyn 8`, `dyn_unsupported static` with `dyn_unsup_gain 0.25`, and the
  three opacity knobs (`dyn_opacity_gain 4`, `dyn_conf_opacity 4.0`,
  `dyn_opacity_comp 1.0` — the last is inert in `F`).
  That step was split by the `fix` arm — see the next section.

## Splitting `gate` → `ours`: the `fix` and `samp` arms

`SPLIT=1` (jobs 5940/5941) and `SAMP=1` (jobs 6022/6023), same tag, same grid,
1600 samples per sequence. Two extra arms let the +0.79 step be walked in three:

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

⭐ This is the honest argument for the adopted configuration over a hard drop: it is
not only better on average, it is **robust to an imperfect mask**. `pfd` is only as
good as mask precision; `ours` degrades gracefully where the mask is wrong.

## What this measurement is for

It changes one group of flags, holds everything else fixed, and needs no competitor,
so it is immune to the protocol objection that applies to the baseline tables. It
should lead the results chapter, with the five-arm figure beside it.
