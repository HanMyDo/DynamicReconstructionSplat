# StreamSplat: the crossing curve, re-measured under the real protocol

Bonn crowd, 4 Dec 2026. Replaces the September measurement, which was suspended
because our side was almost certainly self-reprojection rather than leave-one-out.

## What changed since September

| | September | now |
|---|---|---|
| our side | `--eval_loo` not recorded, ours 17.53 ≈ the self-recon 17.80 | genuine LOO (`F`, the adopted config) |
| pairing | `compare_methods.py`, by position in sorted order | **by stem**, `build_movies_comparison.py` |
| their anchors | scored — i.e. scored on their own input frames | **dropped** (`source_index % G == 0`) |
| masks | none | the same masks our `cmp8` arm used |
| metrics | PSNR only | PSNR overall/dynamic/static + SSIM + LPIPS, our code |
| grid | ours 448² (the squashed grid), theirs 512x288 | ours 392x518, both scored at 512x288 |

## The table — eight sequences x four temporal baselines

`--frame_gap G` puts a held-out frame **at most G/2** from an anchor, so that is the
temporal baseline, not G. Our arm is unchanged at every rung (`F`, `frame_stride 8`,
nearest source also 8 away) — so **G=16 is the matched rung**. Deltas are
ours − StreamSplat; negative LPIPS favours us.

| sequence | baseline | ours | SS | overall | dynamic | static | LPIPS | SSIM |
|---|---|---|---|---|---|---|---|---|
| crowd | 0.27 s | 18.80 | **20.31** | **−1.51** | −4.13 | +1.13 | −0.0590 | +0.0985 |
| | 0.53 s | 18.82 | 17.49 | +1.33 | −1.56 | +4.13 | −0.1648 | +0.1875 |
| | 1.07 s | 18.83 | 14.09 | +4.74 | +1.96 | +7.53 | −0.2673 | +0.2711 |
| | 2.13 s | 18.83 | 12.72 | **+6.11** | +4.81 | +8.37 | −0.2906 | +0.3227 |
| removing | 0.27 s | 23.10 | **23.64** | **−0.54** | −3.48 | +0.88 | +0.0001 | +0.0995 |
| | 0.53 s | 23.07 | 20.58 | +2.49 | −0.28 | +4.04 | −0.0760 | +0.1851 |
| | 1.07 s | 23.07 | 17.81 | +5.26 | +2.72 | +6.74 | −0.1774 | +0.2396 |
| | 2.13 s | 23.07 | 17.06 | **+6.01** | +3.54 | +7.57 | −0.2237 | +0.2535 |
| tum_xyz | 0.27 s | 17.46 | 15.43 | +2.03 | −3.31 | +2.51 | −0.0350 | +0.1280 |
| | 0.53 s | 17.46 | 13.85 | +3.62 | −1.31 | +4.04 | −0.1194 | +0.1843 |
| | 1.07 s | 17.44 | 12.94 | +4.50 | −0.82 | +4.97 | −0.1674 | +0.2127 |
| | 2.13 s | 17.46 | 10.88 | **+6.58** | +1.70 | +7.02 | −0.1750 | +0.2600 |
| tum_halfsphere | 0.27 s | 15.90 | 15.78 | +0.12 | −0.87 | +0.36 | +0.0068 | +0.1570 |
| | 0.53 s | 15.89 | 13.63 | +2.26 | +1.75 | +2.35 | −0.0895 | +0.2327 |
| | 1.07 s | 15.89 | 11.90 | +3.99 | +2.29 | +4.29 | −0.1610 | +0.2840 |
| | 2.13 s | 15.89 | 11.46 | **+4.43** | +3.20 | +4.73 | −0.2121 | +0.2878 |
| crowd2 | 0.27 s | 14.38 | **18.57** | **−4.19** | −6.03 | −2.11 | +0.0079 | +0.0039 |
| | 0.53 s | 14.37 | 14.65 | **−0.29** | −1.90 | +1.48 | −0.0900 | +0.1140 |
| | 1.07 s | 14.36 | 12.82 | +1.54 | +0.08 | +3.00 | −0.1268 | +0.1362 |
| | 2.13 s | 14.36 | 11.96 | **+2.40** | +1.43 | +3.61 | −0.1666 | +0.1561 |
| crowd3 | 0.27 s | 15.80 | **19.00** | **−3.20** | −5.64 | −0.73 | +0.0265 | −0.0008 |
| | 0.53 s | 15.77 | 16.40 | **−0.62** | −2.80 | +1.76 | −0.0610 | +0.0968 |
| | 1.07 s | 15.80 | 13.37 | +2.43 | −0.18 | +4.94 | −0.1249 | +0.1693 |
| | 2.13 s | 15.80 | 11.92 | **+3.88** | +0.77 | +6.58 | −0.1403 | +0.1824 |
| moving_obs | 0.27 s | 13.88 | **20.30** | **−6.42** | −8.19 | −5.61 | +0.1993 | −0.0779 |
| | 0.53 s | 13.86 | 16.57 | **−2.71** | −4.23 | −2.26 | +0.0833 | +0.0235 |
| | 1.07 s | 13.92 | 14.17 | **−0.25** | −2.64 | −0.02 | +0.0208 | +0.0599 |
| | 2.13 s | 13.92 | 11.83 | **+2.08** | +0.36 | +2.16 | −0.0418 | +0.1214 |
| removing_non | 0.27 s | 19.83 | **20.77** | **−0.94** | −7.20 | +3.53 | −0.0148 | +0.0254 |
| | 0.53 s | 20.06 | 17.22 | +2.84 | −3.01 | +6.96 | −0.0997 | +0.1104 |
| | 1.07 s | 19.97 | 15.57 | +4.40 | −1.44 | +8.08 | −0.1401 | +0.1443 |
| | 2.13 s | 19.97 | 13.01 | **+6.95** | +0.54 | **+10.78** | −0.1850 | +0.1918 |

Win counts, split by when the sequence was added:

| rows | overall | dynamic | static | SSIM | LPIPS |
|---|---|---|---|---|---|
| first four seqs (16) | 14/16 | 8/16 | 16/16 | 16/16 | 14/16 |
| **four added Dec 5 (16)** | **8/16** | **5/16** | **11/16** | 14/16 | 11/16 |
| **all eight (32)** | **22/32** | **13/32** | **27/32** | **30/32** | **25/32** |

⛔ **Quote the 32-row counts, not 16/16.** The first four sequences were the easy
half; static drops from 16/16 to 27/32 and SSIM from 16/16 to 30/32 once the
sample doubles. Almost every loss is still at the 0.27 s rung, but `moving_obs`
loses at three of its four rungs.

## ⭐⭐⭐ What it says

1. ⭐⭐⭐ **They fall 4.3–8.5 dB across the range. We move at most 0.14 dB.**
   Ours per sequence: crowd 18.80–18.83, removing 23.07–23.10, xyz 17.44–17.46,
   halfsphere 15.89–15.90, crowd2 14.36–14.38, crowd3 15.77–15.80, moving_obs
   13.86–13.92, removing_non 19.83–20.06. Theirs, 0.27 s → 2.13 s: crowd
   20.31→12.72, removing 23.64→17.06, xyz 15.43→10.88, halfsphere 15.78→11.46,
   crowd2 18.57→11.96, crowd3 19.00→11.92, moving_obs 20.30→11.83, removing_non
   20.77→13.01. The September framing was "they degrade 4.6× faster"; measured
   properly, **we do not degrade at all**. One number is a slope, the other a flat
   line — and the flat line replicates **8/8**. ⭐ This is the claim to lead with:
   it is the only one that survives both the larger sample and the renders.
2. ⚠️ **The crossing point moves per sequence, so do not quote a single
   baseline for it.** Overall crossings: below 0.27 s on tum_xyz and
   tum_halfsphere (we are already ahead at the shortest rung), 0.27–0.53 s on
   crowd, removing and removing_non, 0.53–1.07 s on crowd2 and crowd3, and
   1.07–2.13 s on moving_obs. That is a four-fold spread in where the curves meet.
   `moving_obs` is the worst case throughout — it is also the sequence whose
   windows include dynfrac-1.00 close-ups of the box against the lens.
3. ⛔⛔ **The SSIM/LPIPS edge at G=16 does NOT survive the renders — do not claim
   it.** See the render section: at 0.27 s StreamSplat's people are *dramatically*
   better than ours, not marginally worse. The table says −1.51 overall; the renders
   say the gap at that rung is much larger than any number here. Our perceptual edge
   at G=16 is an artefact of their stippling texture and blown background, not of
   better movers. From G=32 on, SSIM/LPIPS and the renders agree.
4. ⚠️ **State the matched rung honestly.** At G=16 both methods' nearest input is 8
   frames away and StreamSplat wins PSNR. The claim is not "we beat StreamSplat"; it
   is *"a trained deformation field is excellent inside its training regime and
   collapses outside it, while explicit correspondence is flat."*
5. ⚠️ Input counts are unmatched, as with every peer: they get 2 anchor frames, we
   get 31. The other runners are unmatched too (MoVieS 12, NeoVerse 15, 4DGT 32).

## ⭐⭐⭐ The renders — they decide, and they split the curve in two

`GT | ours | StreamSplat G=16 | StreamSplat G=128`, crowd frames `000314` and
`000319` (mask area 0.61), the same frames used for the 4DGT figure.

**At G=16 (0.27 s) StreamSplat is close to perfect.** On `000319` it renders all
three men crisply — the dark-haired man's face and beard, the knit texture of the
cream sweater, the blue jacket, the wall socket, the box on the desk. Ours at the
same frame has the left man as a ghost and the sweater washed out. ⛔ **This is a
clear, unambiguous loss, larger than the −1.51 overall suggests**, and it is why the
SSIM/LPIPS column must not be quoted as a win at this rung.

**At G=128 (2.1 s) it collapses completely** — a blue and brown smear with no
coherent person, while ours is unchanged. Here the renders and the +6.11 agree.

⭐ **The honest caption:** *StreamSplat reconstructs the short-baseline case almost
perfectly and falls apart as the baseline grows; ours is stable across the whole
range but never sharp.* That is the real shape of the result, and it is visible in
one four-panel figure.

⭐ Worth pairing with the 4DGT figure, which uses the **same two frames**: there,
4DGT renders no people at all. Three methods, one frame set — ours soft, 4DGT
absent, StreamSplat near-perfect at 0.27 s and a smear at 2.1 s.

## Traps, both of which cost a round here

⛔⛔ **`--resume checkpoints/streamsplat.safetensors` is mandatory and fails
silently.** `resume` defaults to `None`, extra args go to `tyro.cli`, and
`load_model_weights` ends in `load_state_dict(..., strict=False)` — so without it the
model runs **randomly initialised** and emits smooth pastel noise with no error. The
tell is the printed `Loading all weights from ...` versus `Decoder checkpoint path
not found or not provided`. This looked exactly like a broken environment; the
environment was untouched since September.

⛔ **`splat_inference.py` does not overwrite.** A second run into the same
`--output_dir` writes `render_video_1.mp4` and leaves `_0` in place.
`tools/streamsplat_bonn_loo.py` now refuses to extract anything but the newest.

✅ **Aspect resolved.** StreamSplat renders 512x288 from 4:3 source by **squashing,
not cropping** — checked against balloon frame 0, identical field of view. Resizing
GT to the render size therefore compares like with like, closing the September
caveat about field of view.

## Reproduce

```
# depths, once per sequence
cd ~/StreamSplat && conda activate StreamSplat
python streamsplat_depth_flat.py --input_dir <seq>/rgb --output_dir ~/data/streamsplat/<key>_depth
# one run per rung
python splat_inference.py --input_frames_path <seq>/rgb \
  --input_depths_path ~/data/streamsplat/<key>_depth \
  --output_dir ~/data/streamsplat/<key>_out_gap$G --frame_gap $G --batch_size 1 \
  --resume checkpoints/streamsplat.safetensors
# extract held-out frames, pair by stem, score
python tools/streamsplat_bonn_loo.py --video .../render_video_0.mp4 --seq_dir <seq> \
  --frame_gap $G --out ~/data/streamsplat/loo_<key>_g$G --match_images <ours>/images
python tools/build_movies_comparison.py --movies_dir ... --ours_images ... --mask_dir ... --out ...
python tools/compare_masked.py --gt_dir .../gt --a .../ours --a_panels 2 --b .../movies --mask_dir .../mask --lpips
```

## ⚠️⚠️ The renders, the first four sequences — and what they cost us

*(The four sequences added Dec 5 have metrics only; their renders have not been
read, so nothing below is claimed for them.)*

`tools/make_peer_figure.py --key <seq>` writes `GT | ours | 4DGT | SS 0.27 s |
SS 2.13 s`, frames chosen by mask area. In `figs_peers/`.

**The long-baseline win is real and visible**: at 2.13 s StreamSplat is a ghosted
smear on crowd and removing, and clearly degraded everywhere. The +4.4 to +6.6 at
that rung is not a metric artefact.

⛔⛔ **But the short-baseline picture is worse for us than the table says, and it is
the same failure on every sequence: we DELETE the mover and win on the background.**
- `tum_xyz 000175` — GT has a man in a black t-shirt walking. **Ours renders the
  room crisply and the man is simply ABSENT.** StreamSplat at 0.27 s renders him
  sharply, beard and glasses visible. Our +2.03 overall at that rung is entirely
  static sharpness; the −3.31 dynamic is the man we removed.
- `tum_halfsphere 000231` — GT has a man in a green checked shirt. **No method
  renders him**: ours smears, 4DGT ghosts, StreamSplat at 0.27 s washes him out.
- `crowd 000319` — StreamSplat at 0.27 s is near-photographic (face, beard, knit
  texture); ours has the left man as a ghost.

⇒ **the honest sentence is about STABILITY, not quality**: *a trained deformation
field is excellent inside its training regime and collapses outside it; ours is flat
across an 8× change in temporal baseline but never sharp, and it removes movers it
cannot relocate.* ⛔ Do not write "we beat StreamSplat" unqualified, and do not lead
with the dynamic column — the renders will not back it.

## What is left

The same ladder against the other two peers would need MoVieS and NeoVerse re-run at
matched baselines; they are currently only at the 8.3 s rung.
