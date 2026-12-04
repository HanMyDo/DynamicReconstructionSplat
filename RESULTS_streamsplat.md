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

## The table — ours (fixed) vs StreamSplat as its temporal baseline grows

`--frame_gap G` puts a held-out frame **at most G/2** from an anchor, so that is the
temporal baseline, not G. Our arm is unchanged at every rung: `F`, `frame_stride 8`,
whose nearest source frame is also 8 away — so **G=16 is the matched rung**.

| G | baseline | ours | StreamSplat | overall | dynamic | static | LPIPS | SSIM | n |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 0.27 s | 18.80 | **20.31** | **−1.51** | **−4.14** | +1.13 | −0.0594 | +0.0985 | 46 |
| 32 | 0.53 s | 18.82 | 17.49 | **+1.33** | −1.56 | +4.13 | −0.1648 | +0.1875 | 48 |
| 64 | 1.07 s | 18.83 | 14.09 | **+4.74** | +1.96 | +7.53 | −0.2673 | +0.2710 | 49 |
| 128 | 2.13 s | 18.83 | 12.72 | **+6.11** | +4.81 | +8.37 | −0.2909 | +0.3228 | 49 |

Deltas are ours − StreamSplat; negative LPIPS favours us.

## ⭐⭐⭐ What it says

1. **They fall 7.59 dB across the range. We move 0.03 dB.** The September framing was
   "they degrade 4.6× faster"; measured properly, **we do not degrade at all** —
   18.80, 18.82, 18.83, 18.83. One number is a slope, the other is a flat line.
2. **The overall crossing is bracketed between 0.27 s and 0.53 s**, and the dynamic
   crossing between 0.53 s and 1.07 s. Both are *inside* the measured range rather
   than extrapolated.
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

## What is left

The same ladder on a second sequence, and renders at G=16 and G=128 to check the
curve against the standing rule that renders decide, not metrics.
