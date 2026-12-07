# The matched results table

`tools/matched_table.py`. **Eight sequences, 420 held-out frames, every method
scored on the same frames at the same size.** This is one five-method table, not
five pairwise runs glued together — possible only since 4DGT was re-run on the
ladder grid so that all five arms share a held-out set.

Conventions match `tools/compare_masked.py`: everything resized **down** to
448x336 (the smallest render in the set) with INTER_AREA, GT the raw frame
resized the same way, no render ever upsampled.

## What "the 8.3 s rung" means
The **span of the input window**: 32 input views at a stride of 8 source frames,
on 30 fps footage, so `(32-1) x 8 / 30 = 8.27 s` of wall-clock time from the
first input view to the last. The held-out view sits inside that window.

⚠️ **Do not confuse it with the distance to the nearest input view**, which is
8 frames = **0.27 s**. That second number is the one matched against
StreamSplat's `g16` rung. Span and nearest-source gap are different quantities
and the thesis must name which one it means every time.

## The table

| method | trained for this task | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| vanilla (no dynamics) | no | 16.27 | 0.6619 | 0.4183 |
| 4DGT | yes | 16.22 | 0.6317 | 0.4310 |
| NeoVerse | yes | 16.13 | 0.5069 | 0.4651 |
| MoVieS | yes | 17.22 | 0.6955 | **0.3507** |
| **ours** | **no** | **17.55** | **0.7085** | 0.3604 |

Ours leads PSNR and SSIM. **MoVieS leads LPIPS**, by 0.010.

⚠️ **That table pools all 420 frames, so it is FRAME-weighted** — a 59-frame
sequence counts more than a 41-frame one. Weighting every sequence equally
instead gives the same ordering on every metric:

| method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| vanilla | 16.01 | 0.6564 | 0.4274 |
| 4DGT | 16.10 | 0.6323 | 0.4339 |
| NeoVerse | 16.08 | 0.5109 | 0.4658 |
| MoVieS | 17.00 | 0.6931 | **0.3578** |
| **ours** | **17.38** | **0.7061** | 0.3657 |

The PSNR margin over MoVieS is **+0.33 frame-weighted and +0.38 macro**, so the
choice of averaging does not carry the result. Quote whichever, state which.

Per sequence, ours leads **SSIM 8/8 against every method**; on PSNR and LPIPS it
is 6–7/8 against 4DGT, NeoVerse and vanilla, and **4/8 against MoVieS** — so the
PSNR margin over MoVieS rests on a few sequences and should be quoted with its
win rate, not alone.

⚠️ **StreamSplat is not in this table and cannot be.** It holds out a disjoint
residue class and renders 16:9, so it shares no frame with these five and would
have to be stretched to be scored here. It is reported separately on its own
sheet, where at the matched sampling rung it leads and beyond roughly 1 s of
temporal baseline it does not (`RESULTS_streamsplat.md`, `SS_horizon_ladder.png`).

## Per sequence (PSNR)

| sequence | n | vanilla | 4DGT | NeoVerse | MoVieS | ours |
|---|---|---|---|---|---|---|
| crowd | 59 | 17.24 | 17.54 | 17.27 | 17.80 | **18.69** |
| crowd2 | 48 | 11.16 | **14.31** | 14.05 | 12.77 | 14.30 |
| crowd3 | 41 | 13.16 | 15.37 | 15.45 | 14.24 | **15.52** |
| moving_obs | 48 | 13.03 | 13.30 | **15.77** | 13.93 | 14.14 |
| removing_non | 47 | 18.42 | 17.44 | 17.66 | **19.97** | 19.94 |
| removing | 59 | **23.72** | 19.40 | 21.60 | 23.31 | 23.28 |
| tum_xyz | 59 | 16.53 | 15.45 | 13.32 | **17.37** | 17.15 |
| tum_halfsphere | 59 | 14.81 | 16.02 | 13.54 | **16.62** | 15.99 |

⚠️ `removing_obstructing_box` is the sequence where vanilla wins: 40% mask area
with almost no motion, so the dynamics stage has nothing to gain and some
relocation error to pay. It is the same sequence that goes negative in the
component ablation, and the mask-area screen predicted it.

## Notes for the writeup
- The full-frame SSIM/LPIPS above and the dynamic-crop variants used elsewhere
  in the project agree on every sign and on the 8/8 SSIM count, so either
  convention supports the same statements. Full-frame is reported here because
  a standalone table is read as full-frame.
- The `trained` column is the point of the table: ours is the only method that
  leads without task-specific training.
