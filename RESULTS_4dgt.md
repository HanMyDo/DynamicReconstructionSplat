# 4DGT: a third feed-forward peer, and the clearest metric/render split yet

4DGT (NeurIPS 2025 spotlight, Meta / Project Aria, arXiv 2506.08015) is a
feed-forward monocular dynamic reconstructor with no per-scene optimization — the
same category as us, NeoVerse and MoVieS, and the closest of the three in training
data (real monocular video). Runner: `tools/fourdgt_bonn_loo.py`, 4 Dec 2026.

## Protocol

Bonn crowd, **50 held-out frames**, window 33 frames at `frame_stride 8` (8.5 s), so
the model is given **32 input images** — the same count our nf32 arm gets. Scored
with `tools/compare_masked.py` against the **same masks** our `cmp8` run used
(`...cs256...samvid_gvid_an16`), both sides resized to the smaller grid, 448x336.

Held-out frames were taken **from our run's filenames** (`--match_images`), not from
a grid. ⚠️ The natural grid shares **ZERO** stems with our `cmp8` crowd run: our eval
indexes a pose-filtered frame list, so the two land in different residue classes
mod 5. This is the same off-by-phase that once paired 0 frames against MoVieS.

Cameras are VGGT's, as MoVieS gets — 4DGT requires poses. ⚠️ Asymmetry to state:
4DGT and MoVieS are handed cameras, we predict our own.

## The table — all four sequences

50 held-out frames per sequence (tum_xyz scores 33 in the dynamic crop, its masks
being small), identical masks both sides, both methods given 32 input images.

| sequence | dyn frac | overall | dynamic | static | LPIPS | SSIM |
|---|---|---|---|---|---|---|
| Bonn crowd | 0.226 | +1.12 | **−0.52** | +2.61 | −0.0799 | +0.0607 |
| Bonn removing box | 0.412 | +3.96 | +2.80 | +4.96 | −0.1225 | +0.1263 |
| TUM walking xyz | 0.052 | +1.56 | **−0.97** | +1.86 | −0.0711 | +0.0948 |
| TUM walking halfsphere | 0.176 | +0.28 | +0.03 | +0.29 | −0.0353 | +0.0617 |
| **mean** | | **+1.73 (4/4)** | **+0.34** | **+2.43 (4/4)** | **−0.0772 (4/4)** | **+0.0859 (4/4)** |

Absolutes — crowd 18.89/17.13/21.66 vs 17.77/17.65/19.05; removing
23.11/21.38/24.50 vs 19.16/18.58/19.54; xyz 17.46/13.20/17.88 vs
15.90/14.18/16.02; halfsphere 15.89/14.06/16.33 vs 15.61/14.03/16.04.

⭐⭐⭐ **We beat 4DGT on overall PSNR, SSIM and LPIPS on 4 of 4 sequences.** The only
soft spot is dynamic PSNR, negative on crowd and tum_xyz.

⭐ **And the dynamic sign tracks what is inside the mask, not method quality.** On
`removing_obstructing_box` the mask is a ~40% false positive on a *static*
cardboard box (`RESULTS_ablation_components.md`), so "dynamic" there means static
content — and we win it by +2.80. The two sequences we lose, crowd and tum_xyz, are
the ones whose masks contain fast-walking people: 4DGT renders nothing where they
are, and PSNR pays it for the absence. See the renders below.

## ⭐⭐⭐ The renders invert the dynamic number (crowd)

Three frames ranked by dynamic area (`000304`, `000314`, `000319`, mask fraction
0.43–0.61), GT | ours | 4DGT. **All three say the same thing, and it is the
opposite of the −0.52.**

* `000314` — GT has three men: dark-haired in grey, one in a cream cable-knit
  sweater with his back to the camera, one in a blue jacket. **Ours renders all
  three recognisably**, down to the knit texture on the sweater. **4DGT renders
  none of them**: the desk, chair and bench equipment are visible *through* where
  the people should be.
* `000304` — ours gives the walking man his hair, beard, face, sweater and legs.
  4DGT leaves a translucent smear with the radiator showing through his torso.
* `000319` — the cream sweater is the largest object in the frame. In 4DGT it is
  **entirely absent**; you see straight through to the desk behind.

4DGT does reconstruct the static background competently, and it does render the
one near-stationary figure (the man leaning over a desk on the right of `000319`).
It fails specifically on the movers.

⭐⭐⭐ **So the dynamic bucket rewards 4DGT for rendering nothing.** PSNR over masked
pixels prefers a smooth grey wash close in L2 to a motion-blurred ground-truth
person over a higher-contrast person that is slightly mis-placed. This is the same
mechanism that forced the nf32 ladder render retraction, running in the opposite
direction: there it flattered us, here it flatters them.

⛔ **Do not report "4DGT beats us on dynamic" without the figure.** The honest claim
is: *we win overall, static, LPIPS and SSIM, and we are the only one of the two that
reconstructs a moving person at all; 4DGT's dynamic PSNR advantage is an artefact of
PSNR preferring absence to misplacement.* The three-panel figure carries this, not
the table.

## Cost: they are much faster, and this measurement handicaps them

1.17 s to encode a window, 0.017 s per rendered view, so ≈ **1.2 s per window**
against our 30.3 s (`RESULTS_cost.md`) — roughly **25x**, and faster than both
NeoVerse (2.66 s) and MoVieS (4.66 s). It ran **without flash attention** (see
below), so its real figure is better still.

⛔ This reinforces the standing rule: make **no speed claim against feed-forward
peers**. The cost argument is categorical — zero per-scene optimization — and is
aimed at the optimized family and Ground4D.

## Integration notes (things that are silently wrong if missed)

Verified against `tlod/data_loader/mvaria_dataset.py`, `.../utils.py` and
`tlod/demo.py`; the runner calls their own `FourDGTDemo.encode` / `render_image`
and their own `pack_c2ws_to_cameras` / `align_c2ws` rather than reimplementing.

1. **Images and renders are in [-1, 1]**, not [0, 1] (`imgs = imgs * 2 - 1`;
   `img = (img * 2 - 1).clamp(-1, 1)`).
2. **Cameras are a 20-float vector**: flattened OpenGL c2w, fov_x, fov_y,
   principal_x/W, principal_y/H. `prepare_cameras` inverts exactly that packing.
3. **Poses are rigidly re-centred** by `align_c2ws(c2ws, average_c2ws(...))`, no
   scale change. Their config has `align_cameras=true`.
4. **The camera tensor must stay on CPU**: `prepare_cameras` allocates `ixts` with
   a bare `torch.zeros` and assigns into it from `cameras`.
5. **Timestamps are seconds relative to the window** (`ts -= ts.min()`), not
   normalised to [0, 1] as MoVieS wants. Bonn/TUM filenames are unix seconds.
6. **Side lengths must divide 56, not 14**: the ViT patch is 14 but the encoder
   also has `global_downsample=(4, 4, 1)` over `n_levels=3`. 518 is 14x37 and fails,
   which is why this runs at **336x448** — exactly 4:3 and the grid NeoVerse uses.
7. **The input frame count must divide `local_split = 4`.** A 32-frame window
   leaves 31 inputs after the hold-out and dies inside einops. Hence window 33.
   ⛔ Do not "fix" this with `local_split=1`: it is how the model was trained.

**Install.** Their doc wants a source build of flash-attn and NVIDIA apex against a
cu124 torch; this cluster is cu128 (Blackwell). Both are guarded in
`tlod/models/blocks.py` behind `enable_flash_attn` / `enable_layernorm_kernel`, and
the fallbacks are plain attention and `nn.LayerNorm` — same maths, slower. Copying
`configs/models/tlod-l3.py` with both False avoids hours of compilation. The env is
a clone of `dynrec` (torch 2.11.0+cu128, gsplat 1.5.3 already built) plus
transformers, mmengine, timm, ujson, pdbr, plyfile, trimesh, h5py, hydra-core.
`pytorch3d`, `open3d`, `xformers` and `projectaria-tools` are in requirements.txt but
every use is a function-local import, so none is needed.

## Running it

`./chain_4dgt.sh` submits one batch job per sequence on the shared `lad` name with
`--dependency=singleton`, each doing all four steps (poses, 4DGT, pair, score) in
one allocation — the pose cache is written and read inside it, so splitting would
mean handing a file between queue slots. `ONLY=tum_xyz ./chain_4dgt.sh` for one,
`DRY=1` to see the plan. One sequence is ~10 min end to end, most of it the VGGT
pose pass.

## What is left

A 4DGT column in the baseline table, and the same four sequences at other rungs.
