#!/usr/bin/env python3
"""Precompute VGGT4D dynamic masks over LONG temporal windows, once per sequence.

WHY (see memory: next-dynamic-mask-precompute-plan):
    In-pipeline detection ran on 12-frame windows (~0.4s at 30fps) — far too little
    motion for the attention-based detector, so the mask found ~5% of pixels and
    missed the moving objects. The ORIGINAL VGGT4D runs detection over the whole
    clip. This script decouples DETECTION (large temporal window, cheap: backbone
    attention only, NO Gaussians / NO rendering) from RECONSTRUCTION (12-frame
    windows, memory-bound). It processes a sequence in CHUNKS of `--chunk_size`
    frames (bounded memory on the 24g GPU), computes a per-frame mask for each,
    and caches them to disk. Train/eval then LOAD these instead of recomputing.
    This does NOT break "feed-forward" (mask = a forward pass, not optimization;
    the cache is only a training-time speedup).

STAGES (`--stages`, default 3 = full original VGGT4D pipeline):
    Stage 1 = attention -> coarse mask. Stage 2 = re-run the backbone WITH the mask
    (token suppression) -> refined poses + depth. Stage 3 = geometric refinement of
    the coarse mask using those refined poses+depth (open3d), and this is the mask
    the original SAVES. `--stages 1` stops at the coarse mask (debug/ablation).
    NOTE: Stage 2 needs a second aggregator pass + the depth head, so `--stages 3`
    uses more memory than Stage-1-only -> the fittable chunk_size is smaller.
    This mirrors EncoderAnySplat.forward's detection path minus the Gaussian head.

MATCHES the original here: preprocessing = 518 long-edge ASPECT-PRESERVED crop
    (load_and_preprocess_images mode="crop"), and the Stage-1 detection functions
    are VGGT4D's own (extract_dyn_map / cluster / adaptive_multiotsu on the
    UPSAMPLED map — the Otsu-order fix already landed in anysplat.py).

Output: <output_dir>/<dataset_name>/masks/<frame_stem>.png     (binary, 0/255)
        <output_dir>/<dataset_name>/overlays/<frame_stem>.png   (red overlay, to eyeball)
        <output_dir>/<dataset_name>/meta.json                   (settings + dyn fraction)
Masks are at the DETECTION resolution (518 x aspect-preserved height); integration
into train/eval must resample them to the 448x448 reconstruction grid on load.

Example:
  python precompute_dyn_masks.py \
    --data_dir /tmp/bonn_data/rgbd_bonn_dataset \
    --dataset_name rgbd_bonn_moving_nonobstructing_box \
    --output_dir dyn_masks_precomputed \
    --vggt4d_weights_path ckpts/vggt4d_model_tracker_fixed_e20.pt \
    --chunk_size 32 --save_overlays
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from train_temporal_gaussian_head import create_model, TrainingConfig
from src.model.encoder.anysplat import _AMP_DTYPE
from src.model.encoder.vggt4d.masks.dynamic_mask import adaptive_multiotsu_variance
from src.model.encoder.vggt.utils.load_fn import load_and_preprocess_images
from src.model.encoder.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from src.model.encoder.dyn_flow_mask import flow_residual_map, propagate_masks
from src.model.encoder.dyn_mask_post import complete_masks, motion_gate_masks
from src.model.encoder.sam_complete import sam_complete_masks
from src.model.encoder.vggt4d.masks import cluster_attention_maps


def gather_frame_paths(seq_dir: Path):
    """All RGB frames of a sequence, in temporal (filename) order.

    Keyed later by filename stem, so this must match how train/eval reference frames.
    """
    rgb_dir = seq_dir / "rgb"
    if not rgb_dir.is_dir():
        raise FileNotFoundError(f"No rgb/ dir under {seq_dir}")
    paths = sorted(
        p for p in rgb_dir.iterdir()
        if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if not paths:
        raise FileNotFoundError(f"No frames in {rgb_dir}")
    return paths


def chunk_ranges(n_frames: int, chunk_size: int, min_frames: int = 6):
    """Contiguous, non-overlapping [start, end) ranges covering all frames.

    Every frame is detected inside a window of ~chunk_size frames (cross-frame
    attention spans the whole chunk), so it gets the temporal context the 12-frame
    path lacked. A tiny final chunk is absorbed into the previous one.
    """
    ranges = []
    start = 0
    while start < n_frames:
        end = min(start + chunk_size, n_frames)
        ranges.append([start, end])
        start = end
    if len(ranges) >= 2 and (ranges[-1][1] - ranges[-1][0]) < min_frames:
        ranges[-2][1] = ranges[-1][1]
        ranges.pop()
    return ranges


def build_passes(n_frames: int, chunk_size: int, stride: int = 1, min_frames: int = 6,
                 margin: int = 0):
    """Group frame INDICES into detection passes (each pass = one backbone forward).

    Returns a list of (process_indices, emit_indices). A pass runs the backbone on
    `process_indices` but only WRITES masks for `emit_indices`.

    WHY `margin`. Every extractor in the original detector compares a reference frame
    against IN-PASS offsets [-6,-4,-2,2,4,6]. With contiguous, non-overlapping passes
    the frames near a pass boundary lose half of that window -- at chunk_size 16 only
    positions 6..9 keep all six neighbours, so 12 of 16 masks are computed from a
    partial window. `margin` M makes passes OVERLAP by M on each side and emits only
    the interior, so every emitted frame has its full window. Costs compute, not
    memory: the pass is still <= chunk_size frames, there are just more of them
    (emit block = chunk_size - 2M, so runtime scales by chunk_size/(chunk_size-2M)).

    stride == 1: contiguous windows via chunk_ranges (original behavior). Each pass is
      chunk_size CONSECUTIVE frames -> spans only ~chunk_size frames of time, so in a
      slow sequence the moving object barely displaces (weak dynamic signal).

    stride  > 1: for each offset k in [0, stride), take frames k, k+stride, k+2*stride, ...
      and split that strided list into blocks of <= chunk_size. Each pass then holds
      <= chunk_size frames spaced `stride` apart, spanning up to chunk_size*stride frames
      of the sequence -> the object travels FAR across a pass while GPU memory stays at
      chunk_size frames. Every frame lands in exactly one pass (frame j -> offset j%stride),
      so the saved masks still tile the whole sequence with no gaps or overlaps.
    """
    if stride <= 1:
        if margin <= 0:
            return [(list(range(s, e)), list(range(s, e)))
                    for s, e in chunk_ranges(n_frames, chunk_size, min_frames)]
        emit_size = max(1, chunk_size - 2 * margin)
        out = []
        for s, e in chunk_ranges(n_frames, emit_size, min_frames=1):
            ps, pe = max(0, s - margin), min(n_frames, e + margin)
            out.append((list(range(ps, pe)), list(range(s, e))))
        return out
    passes = []
    for k in range(stride):
        idxs = list(range(k, n_frames, stride))
        blocks = [idxs[s:s + chunk_size] for s in range(0, len(idxs), chunk_size)]
        # Absorb a tiny tail block into the previous one (per offset) — mirrors
        # chunk_ranges. A 1-frame pass makes cross-frame dynamic detection degenerate
        # (all-NaN score -> Otsu crashes on [nan, nan]), so never emit one.
        if len(blocks) >= 2 and len(blocks[-1]) < min_frames:
            blocks[-2] = blocks[-2] + blocks[-1]
            blocks.pop()
        passes.extend(blocks)
    # Safety net (stride close to n_frames can leave a lone undersized pass): merge any
    # remaining sub-min pass into the previous, so no pass has < min_frames.
    if len(passes) >= 2:
        merged = [passes[0]]
        for p in passes[1:]:
            if len(p) < min_frames:
                merged[-1] = merged[-1] + p
            else:
                merged.append(p)
        passes = merged
    return [(p, p) for p in passes]


def save_mask_png(mask_hw: np.ndarray, path: Path):
    """mask_hw: float/bool [H, W] in {0,1} -> binary PNG (0/255)."""
    arr = (np.asarray(mask_hw) > 0.5).astype(np.uint8) * 255
    Image.fromarray(arr, mode="L").save(path)


def save_residual_panel(img_chw, res_hw, depth_hw, thr, path: Path, vmax: float = 10.0):
    """RGB | flow residual | depth edges | seeds, side by side.

    WHY THIS EXISTS. The flow detector seeds on BACKGROUND on some sequences, and
    three explanations have been proposed with two already dead: depth CONFIDENCE
    was disconfirmed (the excluded pixels carry the same residual as the kept
    ones) and "textureless surfaces" was wrong on its premise (the ceiling that
    gets falsely marked has cables hanging from it). The residual map is computed
    per pixel and thrown away after thresholding, so nobody has ever looked at
    WHERE the spurious residual actually sits. This stops the guessing.

    The depth-edge panel tests the remaining concrete hypothesis directly: VGGT's
    depth is accurate but its EDGES bleed, so a thin structure or an object
    boundary makes the induced flow wrong there. If the false-positive residual
    lines up with depth discontinuities, that is the answer and the fix is a
    depth-GRADIENT gate; if it does not, the suspect is pose error, whose
    signature is residual growing with distance from the principal point.

    vmax is an ABSOLUTE scale in pixels so frames and sequences are comparable --
    a per-frame normalisation would hide exactly the variation we are looking for.
    """
    import cv2
    rgb = (img_chw.detach().float().clamp(0, 1).cpu().numpy().transpose(1, 2, 0) * 255)
    rgb = rgb.astype(np.uint8)[:, :, ::-1]                      # -> BGR for cv2
    r = np.asarray(res_hw, dtype=np.float32)
    heat = cv2.applyColorMap(
        (np.clip(r / max(vmax, 1e-6), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    d = np.asarray(depth_hw, dtype=np.float32)
    gy, gx = np.gradient(d)
    ge = np.sqrt(gx ** 2 + gy ** 2)
    # Relative to the local depth: a 5 cm step at 1 m matters, at 8 m it does not.
    ge = ge / np.clip(np.abs(d), 1e-3, None)
    edge = cv2.applyColorMap(
        (np.clip(ge / 0.05, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    seed = np.repeat(((r > thr).astype(np.uint8) * 255)[:, :, None], 3, axis=2)
    lab = [("rgb", rgb), (f"residual 0-{vmax:g}px", heat),
           ("depth edges", edge), (f"seeds thr={thr:.2f}", seed)]
    out = []
    for name, im in lab:
        im = im.copy()
        cv2.putText(im, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im, name, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        out.append(im)
    cv2.imwrite(str(path), np.concatenate(out, axis=1))


def save_overlay_png(img_chw: torch.Tensor, mask_hw: np.ndarray, path: Path):
    """Red overlay of the mask on the RGB frame, for quick visual inspection."""
    img = (img_chw.detach().float().cpu().clamp(0, 1).numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    m = (np.asarray(mask_hw) > 0.5)
    over = img.copy()
    over[m] = (0.5 * over[m] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
    Image.fromarray(over, mode="RGB").save(path)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description="Precompute VGGT4D Stage-1 dynamic masks over long temporal windows.")
    ap.add_argument("--data_dir", required=True, help="Root containing <dataset_name>/rgb/")
    ap.add_argument("--dataset_name", required=True, help="Sequence dir, e.g. rgbd_bonn_moving_nonobstructing_box")
    ap.add_argument("--output_dir", required=True, help="Where cached masks are written")
    ap.add_argument("--vggt4d_weights_path", default=None, help="VGGT4D weights (.pt); omit to init from VGGT-1B")
    ap.add_argument("--chunk_size", type=int, default=32,
                    help="Frames per detection window (bigger = more motion, more memory; attention ~O(N^2)).")
    ap.add_argument("--frame_stride", type=int, default=1,
                    help="0 = AUTO full-sequence span (VALIDATED RECIPE): stride=ceil(n_frames/chunk_size) "
                         "so every pass spans the WHOLE sequence (matches the original VGGT4D's whole-clip "
                         "context) while every frame still gets a mask. 1 = consecutive windows. >1 = each "
                         "pass takes every STRIDE-th frame, spanning up to chunk_size*STRIDE frames. Use 0 "
                         "with --det_resolution 518; that combo reproduced the original's mask quality.")
    ap.add_argument("--mask_otsu_level", type=int, default=1,
                    help="Which multi-Otsu split separates dynamic from static, counting down "
                         "from the highest. 1 (original) keeps ONLY the topmost class, which on a "
                         "partially-moving object is just its fastest part -- the arm, with the "
                         "torso in the class immediately below being discarded. 2 keeps the top "
                         "two classes so the whole object survives. This, not the score "
                         "aggregation, is what controls coverage: the threshold is adaptive, so "
                         "rescaling cluster scores merely moves the split with them.")
    ap.add_argument("--no_stream_qk", action="store_true",
                    help="Keep the whole Q/K capture resident on the GPU during extraction, "
                         "as the original literally writes it. That is the single largest "
                         "allocation in the precompute (17.6 GiB for global_tok_k alone at "
                         "192 frames) and it caps chunk size at ~128 on a 47 GB card, even "
                         "though the loop only ever touches 7 frames at a time. Streaming "
                         "is on by default and computes identical values.")
    ap.add_argument("--global_post", action="store_true",
                    help="FAITHFUL TO THE ORIGINAL: cluster and threshold over the WHOLE "
                         "sequence instead of per chunk. demo_vggt4d.process_scene loads "
                         "every frame at once, so it runs ONE KMeans and ONE multi-Otsu "
                         "over all frames; chunking gives each chunk its own, so a quiet "
                         "stretch gets a lower bar than a busy one (background blobs there, "
                         "a missed person here). This keeps the expensive attention pass "
                         "chunked -- only the post-processing goes global -- at the cost of "
                         "running stage 1 twice. Needs host RAM for the encoder features of "
                         "the whole sequence (~1 GB per 500 frames at 518).")
    ap.add_argument("--mask_motion_gate", type=float, default=0.0,
                    help="Drop mask COMPONENTS whose flow residual does not exceed this "
                         "multiple of the frame's own static-region residual. Attention "
                         "over-fires on static structure BESIDE a moving object (the desk, "
                         "the chair) because it responds to attention dissimilarity there, "
                         "not motion; geometry is ~0 on anything static however close it "
                         "sits. Gating per component, not per pixel, keeps the person whole "
                         "where the residual is weak instead of re-eroding what the shape "
                         "completion joined. 3.0 is a reasonable start; 0 = off. Needs "
                         "--stages 3 (uses Stage-1 depth and Stage-2 poses) and costs a "
                         "RAFT pass over the chunk.")
    ap.add_argument("--mask_close", type=int, default=0,
                    help="Morphological closing radius (px) to BRIDGE the gaps between parts "
                         "of one object -- the detector fires on limbs and outlines and misses "
                         "the torso, so the mask arrives as disconnected pieces of one person.")
    ap.add_argument("--mask_fill", action="store_true",
                    help="Fill interior holes, turning a ring of moving edges into a solid body. "
                         "Runs AFTER closing, which has to connect the outline first.")
    ap.add_argument("--mask_min_area", type=int, default=0,
                    help="Delete connected components smaller than this many pixels. These specks "
                         "are the false positives that make per-frame compositing tear real "
                         "background out of the scene (measured -2.96 dB on one placing cluster).")
    ap.add_argument("--mask_dilate", type=int, default=0,
                    help="Final dilation radius (px). A mask edge slightly inside the object "
                         "leaves a rim of it behind, which then ghosts.")
    ap.add_argument("--mask_method", default="attention", choices=["attention", "flow", "union"],
                    help="Which signal defines the dynamic mask. 'attention' is VGGT4D's own: "
                         "attention dissimilarity between a frame and its neighbours, which "
                         "responds to how FAST a pixel moves and so finds a swinging arm but "
                         "misses the torso. 'flow' is geometric: predict each pixel's motion from "
                         "depth and pose, subtract it from measured RAFT flow, and flag the "
                         "residual -- a slow torso still moves differently from the wall behind "
                         "it, so whole objects are covered. 'union' takes both.")
    ap.add_argument("--mask_aggregate", default="mean", choices=["mean", "max", "p90"],
                    help="How a feature cluster inherits its dynamic score. 'mean' (original) "
                         "dilutes a partially-moving object: on a walking person only the fast "
                         "parts score, so averaging drops the cluster below threshold and the mask "
                         "covers an arm rather than a person -- which per-frame compositing then "
                         "cannot protect, so the rest of them ghosts. 'p90'/'max' propagate the "
                         "moving part's score across its cluster, masking the OBJECT.")
    ap.add_argument("--mask_n_clusters", type=int, default=64,
                    help="KMeans clusters for the refinement. Fewer clusters group a person into "
                         "one region (so p90/max can recruit all of them); more keeps boundaries "
                         "tight. 64 is the original.")
    ap.add_argument("--mask_normalize", default="per_frame", choices=["per_frame", "global"],
                    help="How cluster scores are rescaled before thresholding. 'per_frame' is the "
                         "original: every frame is stretched to [0,1], so a frame with nothing "
                         "moving still contributes its brightest patches to a globally-thresholded "
                         "mask -- a steady false-positive source on sequences that are mostly "
                         "quiet. 'global' normalises once across the pass, so a quiet frame's "
                         "scores stay low and can be rejected entirely.")
    ap.add_argument("--pass_margin", type=int, default=0,
                    help="Overlap passes by this many frames on each side and write masks only "
                         "for the interior. The detector compares each frame against in-pass "
                         "offsets +-2/4/6, so without a margin the frames at a pass boundary are "
                         "computed from a truncated window (at chunk_size 16, 12 of 16 frames). "
                         "6 gives every emitted frame its full window. Costs runtime, not memory: "
                         "emit block = chunk_size - 2*margin, so runtime scales by "
                         "chunk_size/(chunk_size-2*margin) -- 4x at chunk 16 margin 6, 2x at "
                         "margin 4. Only applies to --frame_stride 1.")
    ap.add_argument("--det_resolution", type=int, default=518,
                    help="NATIVE detection long-edge (target_size passed to load_and_preprocess_images). "
                         "518 = original VGGT4D (faithful). Lower (e.g. 448/378) -> fewer tokens -> less "
                         "host+GPU memory -> fits more frames per chunk. Masks come out at this resolution "
                         "and are upsampled to the reconstruction grid on load.")
    ap.add_argument("--stages", type=int, default=3, choices=[1, 3],
                    help="1 = Stage-1 coarse attention mask only. 3 = full original VGGT4D pipeline: Stage 1 "
                         "(coarse) -> Stage 2 (re-run backbone with mask -> refined poses/depth) -> Stage 3 "
                         "(geometric refinement). 3 uses more memory (extra aggregator pass + depth head) so "
                         "the fittable chunk_size is smaller. Needs open3d for Stage 3.")
    ap.add_argument("--preprocess_mode", default="crop", choices=["crop", "pad"],
                    help="Original VGGT4D preprocessing. 'crop' = 518 wide, aspect-preserved (matches demo).")
    ap.add_argument("--sam_complete", action="store_true",
                    help="Complete the motion SEED into whole objects with SAM 2. THE fix for "
                         "the recall/precision trade no threshold can resolve: measured on "
                         "balloon, otsu1+cs512+glob gives arms only with NO furniture (dyn 0.039) "
                         "while otsu2 gives the whole person AND the chairs (0.264), because a "
                         "chair's attention score sits BETWEEN the arm and the torso. Morphology "
                         "cannot bridge it (0.039 -> 0.044). PROMPT WITH OTSU 1: those seeds are "
                         "precise and carry the motion evidence, so SAM grows arm -> person and is "
                         "never prompted on a chair. Prompting otsu2 instead re-imports the "
                         "furniture and completes THAT -- measured.")
    ap.add_argument("--sam_model", default="facebook/sam2-hiera-base-plus",
                    help="SAM 2 model id (hub) or config name when --sam_ckpt is given. SAM 2 and "
                         "not SAM 3: 162 MB vs 3.45 GB and ~3.4x faster, and SAM 3's only extra is "
                         "open-vocabulary TEXT prompting, which would segment a stationary person "
                         "too and throw away the motion criterion this whole pipeline rests on.")
    ap.add_argument("--sam_video", action="store_true",
                    help="Complete seeds with SAM 2's VIDEO predictor instead of per-frame. "
                         "For a precise but SPARSE detector: anchors on the frames that do "
                         "carry a seed and propagates both directions through the gaps. Use "
                         "with --mask_method flow, whose seeds are furniture-free but absent "
                         "on 42%% of frames in runs of up to 73.")
    ap.add_argument("--sam_anchors", type=int, default=8,
                    help="How many frames to prompt SAM 2's video predictor with, spread "
                         "over the sequence (best seed per bucket, not the N largest, which "
                         "would all land on the same moment).")
    ap.add_argument("--mask_thresh_min", type=float, default=0.0,
                    help="absolute floor, in px, under --mask_thresh_mad: the threshold "
                         "is max(median + K*MAD, this). WHY: a fast object CLOSE to the "
                         "camera carries a halo of intermediate residual around it "
                         "(motion blur plus bad depth at the occlusion boundary). That "
                         "halo has an absolute magnitude, so where a chunk's background "
                         "is unusually quiet the adaptive threshold drops under it and "
                         "the seed spills onto the wall -- seen on crowd's quiet chunks "
                         "at 1.12 and 1.22, while the same K is correct at 2.30 on a "
                         "close walker and leaves an empty room near-black at 1.12. The "
                         "bound is RAFT's own accuracy, about 1-2 px: below it a "
                         "residual cannot be told from flow-estimator noise. One "
                         "constant for every sequence, tied to resolution, not tuned "
                         "per scene.")
    ap.add_argument("--sam_support_window", type=int, default=0,
                    help="half-width, in frames, of the window a propagated object may "
                         "draw seed support from. Used with --sam_support_frac.")
    ap.add_argument("--seed_cache", type=str, default="",
                    help="Path to an .npz holding this sequence's detection seeds "
                         "(and Stage-1 depth). Written if absent, LOADED if present -- "
                         "and when loaded the whole detection pass is skipped. Use it "
                         "for every arm of a mask A/B: detection is not reproducible "
                         "(the flow residual drifts in its 3rd decimal, which can swap "
                         "a SAM anchor and rewrite the mask over the entire sequence), "
                         "and on halfsphere that confound measured 3-5x the effect "
                         "under test. A cache is per sequence AND per --det_resolution.")
    ap.add_argument("--sam_depth_veto", type=float, default=0.0,
                    help="RELATIVE depth jump (|dz| > v*z) at which a propagated SAM "
                         "object is CUT, keeping only the parts the detector fired "
                         "near in time. Fixes the one failure no 2D rail can: SAM "
                         "fuses the ceiling behind a person into the person's object, "
                         "the per-object support gate then passes the whole thing on "
                         "the person's seeds, and a ceiling strip is not 'too big'. "
                         "Measured case: TUM halfsphere frame 457, seed area 0.0062 "
                         "-> mask over ~15%% of the frame. SAM never sees depth, so "
                         "this is information it cannot have. Try 0.08. Needs "
                         "--sam_video_global and --stages 3; pair with "
                         "--sam_support_window (the time window support is drawn "
                         "from), which works even with --sam_support_frac 0.")
    ap.add_argument("--sam_support_frac", type=float, default=0.0,
                    help="0 = off. >0 drops a propagated object-frame unless this "
                         "fraction of its area was actually SEEDED within "
                         "+-sam_support_window frames. WHY: with the robust threshold "
                         "the seeds on TUM halfsphere are a clean person on black, but "
                         "the overlays still covered a ceiling, a wall, a monitor and a "
                         "desk that were seeded in NO frame nearby -- objects seeded "
                         "badly elsewhere and carried across the sequence. The growth "
                         "rails ask whether an object is too big; this asks whether it "
                         "is MOVING. Keep it small (0.02-0.05): a seated person is "
                         "seeded by their arm alone, so this must test 'contains a "
                         "detection', not 'is mostly one'. Seeds themselves are always "
                         "re-ORed in afterwards, so the gate can never drop a real "
                         "detection, only propagation around it.")
    ap.add_argument("--mask_thresh_mad", type=float, default=0.0,
                    help="0 = multi-Otsu (previous behaviour). >0 thresholds the flow "
                         "residual at median + K*1.4826*MAD instead. WHY: the residual is "
                         "heavy-tailed and UNIMODAL -- mostly near-zero background with a "
                         "thin tail of real motion -- which is not what Otsu assumes, so "
                         "its split lands wherever that tail happens to fall. Measured on "
                         "TUM halfsphere, one sequence, ten chunks: level 2 gave 7.47 and "
                         "6.99 px while the PEOPLE sit at 3-7 (the residual panels show "
                         "them bright and the background dark), and level 3 gave 0.413 to "
                         "14.344 -- a 35x spread, with dynamic pixels from 3.0%% to 56.5%%. "
                         "The background IS the bulk, so a robust centre and spread adapt "
                         "per scene without being hostage to the tail. Try K=3-6.")
    ap.add_argument("--save_residual", action="store_true",
                    help="Write residual/<frame>.png: RGB | flow residual | depth edges | "
                         "seeds. The residual is computed per pixel and discarded after "
                         "thresholding, so WHERE the false-positive seeds come from has "
                         "never been looked at -- two of the three hypotheses are already "
                         "dead and both died on a number rather than a picture.")
    ap.add_argument("--residual_vis_max", type=float, default=10.0,
                    help="Absolute pixel scale for the residual colourmap. Absolute, not "
                         "per-frame, so frames and sequences stay comparable.")
    ap.add_argument("--flow_conf_quantile", type=float, default=0.0,
                    help="0 = off (previous behaviour). >0 EXCLUDES pixels whose VGGT DEPTH "
                         "CONFIDENCE falls in this lowest quantile -- from the multi-Otsu "
                         "threshold estimate AND from the mask. (It used to ZERO them, which put "
                         "the zeros into the distribution being thresholded, lowered the threshold "
                         "and made masks BIGGER: 0.466 -> 0.605 on removing_obstructing_box.) "
                         "⛔ MEASURED NEUTRAL Oct 16 2026 and the hypothesis is DISCONFIRMED: the "
                         "excluded pixels carry the same residual as the kept ones (0.351 vs 0.352 "
                         "px on removing), and VGGT's confidence is badly scaled across chunks "
                         "(thresholds 13.12 / 3.43 / 1.00 / 1.00, two at a floor). Kept for the "
                         "record; do not expect it to help. The residual is "
                         "measured flow minus the flow the CAMERA ALONE would induce THROUGH "
                         "PREDICTED DEPTH, so where depth is wrong the prediction is wrong and a "
                         "large residual says nothing about motion -- it says the depth was bad. "
                         "That error scales with camera translation, which is why the two "
                         "sequences with the largest camera motion produced unusable masks "
                         "(mean dynamic fraction 0.836 and 0.436 against crowd's 0.183) while the "
                         "near-static ones were fine. flow_residual_map has always accepted "
                         "depth_conf and implemented this; it was called with None.")
    ap.add_argument("--global_flow_thresh", action="store_true",
                    help="Compute the flow-residual multi-Otsu threshold over the WHOLE "
                         "sequence instead of per chunk. --global_post does this for the "
                         "ATTENTION path only; the flow detector came later and kept a "
                         "per-chunk threshold, so on crowd at chunk 256 the four chunks "
                         "used 3.303 / 6.999 / 40.034 / 6.295 -- a 12x spread that left "
                         "chunk 3 detecting 1.7%% of pixels against chunk 2's 11.1%%, set "
                         "by where the boundary fell rather than by the content. The "
                         "threshold is taken from a strided subsample because "
                         "adaptive_multiotsu_variance np.digitize()s its whole input, "
                         "which is several GB of int64 at full sequence length.")
    ap.add_argument("--sam_max_frame_frac", type=float, default=0.5,
                    help="Reject a propagated object whose mask covers more than this "
                         "fraction of the frame. An object covering half the image is not "
                         "an object any more, whatever its seed was. The relative cap "
                         "(--sam_max_growth) cannot catch this alone, because an object "
                         "seeded on an already-large false positive grows within its "
                         "budget: removing_obstructing_box reached 0.836 mean area with an "
                         "object count almost identical to crowd's at 0.183.")
    ap.add_argument("--sam_video_global", action="store_true",
                    help="Propagate ONCE over the whole sequence instead of once per chunk. "
                         "Per-chunk propagation reintroduces exactly the deviation "
                         "--global_post removes: on crowd at chunk 256, four chunks of one "
                         "continuous scene came out with mean masked areas 0.060 / 0.319 / "
                         "0.179 / 0.116 -- a 5x spread set by where the boundaries fell, "
                         "because each chunk gets its own --sam_anchors prompts and its own "
                         "memory bank. Detection stays chunked; only propagation goes global. "
                         "Raise --sam_anchors with sequence length: 8 over 439 frames is not "
                         "8 over 928.")
    ap.add_argument("--sam_ckpt", default=None, help="Local SAM 2 checkpoint; omit to use the hub.")
    ap.add_argument("--sam_points", type=int, default=3,
                    help="Prompt points per seed component, spread along its principal axis so an "
                         "elongated limb is prompted along its length, not 3x in one spot.")
    ap.add_argument("--sam_min_seed_area", type=int, default=40,
                    help="Ignore seed components smaller than this; too little evidence to grow from.")
    ap.add_argument("--sam_max_growth", type=float, default=20.0,
                    help="REJECT a completed mask more than this many times its seed's area, "
                         "keeping the seed. The safety rail: completion is exactly the operation "
                         "that turned a chair patch into a whole chair, so a runaway is caught by "
                         "size before it reaches the mask.")
    ap.add_argument("--mask_propagate", type=int, default=0,
                    help="Carry a confident detection through frames where the detector loses "
                         "it, warping the previous mask with RAFT. 0 = off; the value is the "
                         "MAX number of consecutive frames a region may be carried without "
                         "being re-detected. Measured motivation (Dynamic Replica 0cde48, 300 "
                         "frames, vs ground truth): recall holds at 0.98 for 120 frames then "
                         "collapses to 0.08 WHILE THE OBJECT KEEPS MOVING -- GT travel is 2.51 "
                         "px/frame in frames 0-29 against 2.73 in 180-209, yet recall is 0.978 "
                         "vs 0.119. One global threshold cannot adapt to a drifting score and "
                         "per-chunk thresholds adapt to an arbitrary boundary (0.119 -> 0.014 "
                         "across it), so neither thresholding scheme is the fix. Try 5; raise it "
                         "if recall still fades, lower it if precision drops, and score against "
                         "GT with tools/score_masks_vs_gt.py rather than guessing.")
    ap.add_argument("--save_overlays", action="store_true", help="Also write red mask-on-RGB overlays.")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    # FAIL FAST. sam2 is imported lazily inside sam_complete_masks, which runs at
    # the very END of the pipeline -- so a missing dependency cost a full 52-minute
    # detection pass before raising. Check it now, while the job is 2 seconds old.
    if args.sam_complete or args.sam_video:
        try:
            import sam2  # noqa: F401
        except ImportError:
            raise SystemExit(
                "ERROR: --sam_complete needs the sam2 package, which is not importable "
                "in this environment.\n"
                "  conda activate dynrec && pip install 'git+https://github.com/"
                "facebookresearch/sam2.git'\n"
                "Install it into the env the JOB activates, not the login shell -- "
                "detection runs for ~50 min before SAM is reached, so this would "
                "otherwise fail at the end.")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    seq_dir = Path(args.data_dir) / args.dataset_name
    out_dir = Path(args.output_dir) / args.dataset_name
    masks_dir = out_dir / "masks"
    overlays_dir = out_dir / "overlays"
    masks_dir.mkdir(parents=True, exist_ok=True)
    if args.save_overlays:
        overlays_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = gather_frame_paths(seq_dir)
    # stride 0 = AUTO full-sequence span: ceil(n_frames / chunk_size) so each pass
    # covers the whole sequence (the validated 518+full-span recipe).
    stride = args.frame_stride
    if stride == 0:
        stride = max(1, (len(frame_paths) + args.chunk_size - 1) // args.chunk_size)
    passes = build_passes(len(frame_paths), args.chunk_size, stride,
                          margin=(args.pass_margin if stride <= 1 else 0))
    # ---------------------------------------------------------------- SEED CACHE
    # WHY THIS EXISTS. Detection is not reproducible: the flow residual drifts in its
    # third decimal between runs of identical arguments, that moves the seed
    # components, and that can swap one of the SAM anchors. Under whole-sequence
    # propagation one different anchor rewrites the mask over the entire sequence.
    # Measured on TUM halfsphere, two runs differing only in the depth veto: 16.2% of
    # the veto arm's mask was pixels the control did NOT have -- impossible for a veto,
    # which only removes -- against the veto's own logged effect of 4.9% of pixel
    # volume. IoU between the arms was 0.646. The confound was 3-5x the signal, so no
    # single-variable mask A/B was possible at all.
    #
    # With a cache, every arm propagates from ONE stored seed array: the comparison is
    # single-variable by construction rather than by hope. The cache also carries the
    # Stage-1 depth the veto needs, which is what lets the detection pass be SKIPPED
    # rather than recomputed and thrown away -- leaving it in would keep burning ~30
    # min a run AND keep the drift it exists to remove.
    # np.savez APPENDS .npz when the name lacks it, so normalise once here or the
    # load site and the save site disagree about the filename.
    if args.seed_cache and not args.seed_cache.endswith(".npz"):
        args.seed_cache += ".npz"
    _cache_seeds = _cache_depth = None
    if args.seed_cache and Path(args.seed_cache).exists():
        _z = np.load(args.seed_cache)
        _cache_seeds = np.unpackbits(_z["seeds"], axis=-1,
                                     count=int(_z["w"])).astype(bool)
        _cache_depth = _z["depth"].astype(np.float32) if "depth" in _z.files else None
        if len(_cache_seeds) != len(frame_paths):
            raise RuntimeError(
                f"seed cache {args.seed_cache} holds {len(_cache_seeds)} frames but "
                f"this sequence has {len(frame_paths)}; caches are per sequence AND "
                f"per --det_resolution, so do not share one across either")
        passes = []                      # both detection loops now iterate zero times
        print(f"[seed-cache] LOADED {args.seed_cache}: {_cache_seeds.shape} seeds, "
              f"depth={'yes' if _cache_depth is not None else 'no'} -- skipping "
              f"detection entirely; every arm sharing this file sees identical seeds",
              flush=True)
        # FAIL LOUDLY RATHER THAN SILENTLY DROP THE VETO. Measured Nov 29: a cache
        # written by a CONTROL arm carries no depth (it had no reason to collect it),
        # so the veto arm reading it abstained on every object and produced masks
        # BYTE-IDENTICAL to the control -- a full run that looks like a measurement and
        # is not. Depth comes from the detection pass this load is skipping, so there
        # is nothing to recompute cheaply; the cache has to be rebuilt.
        if args.sam_depth_veto > 0 and _cache_depth is None:
            raise RuntimeError(
                f"--sam_depth_veto {args.sam_depth_veto} needs Stage-1 depth, but the "
                f"seed cache {args.seed_cache} holds seeds only. Loading it skips the "
                f"pass that produces depth, so the veto would silently do NOTHING and "
                f"return the control's masks. Delete that file and let the FIRST arm "
                f"of the A/B rebuild it -- caches now always store depth -- then point "
                f"every arm at it.")

    # True exactly when THIS run will write the cache, i.e. a path was given and
    # nothing was loaded from it. Used to decide whether depth must be collected.
    _write_cache = bool(args.seed_cache) and _cache_seeds is None

    span_hint = f", span up to ~{args.chunk_size * stride} frames/pass" if stride > 1 else ""
    auto_hint = " (auto full-span)" if args.frame_stride == 0 else ""
    print(f"Sequence: {args.dataset_name}  |  {len(frame_paths)} frames  |  "
          f"{len(passes)} pass(es) of <= {args.chunk_size}  |  stride {stride}{auto_hint}{span_hint}")

    print("Creating model (VGGT4D backbone + dynamic detection)...")
    config = TrainingConfig(
        use_vggt4d=True,
        enable_dynamic_detection=True,
        vggt4d_weights_path=args.vggt4d_weights_path,
        dyn_mask_normalize=args.mask_normalize,
        dyn_mask_aggregate=args.mask_aggregate,
        dyn_mask_otsu_level=args.mask_otsu_level,
        dynamic_n_clusters=args.mask_n_clusters,
    )
    model = create_model(config).to(device).eval()
    encoder = model.encoder

    # ---------------------------------------------------------------- PASS A
    # Collect the raw attention maps and encoder features for EVERY frame, then
    # cluster and threshold once over all of them -- the order and the operations
    # of demo_vggt4d.process_scene, which never chunks. Only the attention pass
    # stays chunked, because that is the part that does not fit; nothing about
    # KMeans or Otsu needs the frames to be resident on the GPU together.
    coarse_by_pass = None
    if args.global_post and _cache_seeds is None:
        print(f"[GlobalPost] pass A: collecting attention maps over {len(passes)} chunk(s)")
        _feats, _dyns, _rows = [], [], []      # _rows: (pass_index, n_frames, emitted mask)
        for ci, (idxs, emit_idxs) in enumerate(passes):
            chunk_paths = [frame_paths[i] for i in idxs]
            images = load_and_preprocess_images(
                [str(p) for p in chunk_paths], mode=args.preprocess_mode,
                target_size=args.det_resolution).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=_AMP_DTYPE):
                _t, _ps, qk_dict, enc_feat = encoder.aggregator(
                    images.to(_AMP_DTYPE), dyn_masks=None)
            # Pass A only needs Q/K and the encoder features. The aggregated token
            # list is several GB (one tensor per layer) and is used by stages 2-3,
            # which run in the MAIN loop, not here -- holding it across the
            # extraction is what pushed chunk 2 into OOM while chunk 1 fitted.
            # extract_dyn_map then moves query, key and camera-query to the GPU
            # together (~9 GB at chunk 96), so this headroom is exactly what it needs.
            del _t, _ps
            if device.type == "cuda":
                torch.cuda.empty_cache()
            dyn_maps, feat_map = encoder.attention_dyn_score_parts(
                images, qk_dict, enc_feat, stream_qk=not args.no_stream_qk)
            _feats.append(feat_map.float().cpu())
            _dyns.append(dyn_maps.float().cpu())
            H_full, W_full = images.shape[-2], images.shape[-1]
            _emit = torch.tensor([i in set(emit_idxs) for i in idxs], dtype=torch.bool)
            _rows.append((ci, len(idxs), _emit))
            del qk_dict, enc_feat, dyn_maps, feat_map, images
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  [pass A {ci+1}/{len(passes)}] {len(idxs)} frames collected", flush=True)

        # ONE KMeans over every frame's patches (the original clusters the whole scene).
        all_feat = torch.cat(_feats, dim=0)
        all_dyn = torch.cat(_dyns, dim=0)
        del _feats, _dyns
        print(f"[GlobalPost] clustering {all_feat.shape[0]} frames "
              f"({all_feat.shape[0] * all_feat.shape[1] * all_feat.shape[2]} patches, "
              f"C={all_feat.shape[-1]}) with k={args.mask_n_clusters} -- this is the slow step")
        norm_map, _ = cluster_attention_maps(
            all_feat, all_dyn, n_clusters=args.mask_n_clusters,
            normalize=args.mask_normalize, aggregate=args.mask_aggregate)
        del all_feat, all_dyn

        # Upsample FIRST, then threshold -- same order as the original, and the same
        # reason: bilinear smoothing lowers peaks, so a threshold taken on the patch
        # map is systematically too high for the full-resolution one.
        _up = []
        for a in range(0, norm_map.shape[0], 32):        # chunked only to bound peak RAM
            u = F.interpolate(norm_map[a:a + 32].unsqueeze(1).float(),
                              size=(H_full, W_full),
                              mode="bilinear", align_corners=False).squeeze(1)
            _up.append(u)
        upsampled = torch.cat(_up, dim=0)
        del _up, norm_map

        # ONE threshold, from the EMITTED frames only: margin frames appear in two
        # passes, and letting them vote twice would tilt the split toward whatever
        # happens to sit at a chunk boundary.
        emit_flags = torch.cat([e for (_, _, e) in _rows], dim=0)
        thr = adaptive_multiotsu_variance(
            upsampled[emit_flags].numpy(), level=args.mask_otsu_level)
        frac = float((upsampled[emit_flags] > thr).float().mean())
        print(f"[GlobalPost] ONE threshold for the whole sequence: {thr:.4f} "
              f"-> dynamic pixels {100 * frac:.1f}%", flush=True)

        coarse_by_pass, _o = [], 0
        for (_ci, _n, _e) in _rows:
            coarse_by_pass.append((upsampled[_o:_o + _n] > thr).float().unsqueeze(0))
            _o += _n
        del upsampled
        if device.type == "cuda":
            torch.cuda.empty_cache()

    per_frame_fraction = {}
    deferred_seeds = {}          # frame idx -> seed mask, for --sam_video_global
    deferred_depth = {}          # frame idx -> Stage-1 depth, for --sam_depth_veto
    deferred_res = {}            # frame idx -> flow residual, for --global_flow_thresh
    if _cache_seeds is not None:
        for _i in range(len(_cache_seeds)):
            deferred_seeds[_i] = _cache_seeds[_i]
            if _cache_depth is not None:
                deferred_depth[_i] = _cache_depth[_i]
        del _cache_seeds, _cache_depth
    for ci, (idxs, emit_idxs) in enumerate(passes):
        chunk_paths = [frame_paths[i] for i in idxs]
        # Load NATIVELY at the detection long-edge (aspect-preserved crop, /14). Default
        # 518 == the ORIGINAL VGGT4D (our fork's shared default is 448 for reconstruction;
        # we pass target_size here so the precompute matches the original, no post-hoc
        # interpolation). Lower --det_resolution to fit more frames within fixed RAM.
        images = load_and_preprocess_images(
            [str(p) for p in chunk_paths], mode=args.preprocess_mode,
            target_size=args.det_resolution)
        images = images.unsqueeze(0).to(device)  # [1, N, 3, H, W]
        n = images.shape[1]
        span = (idxs[-1] - idxs[0]) if len(idxs) > 1 else 0
        print(f"[pass {ci+1}/{len(passes)}] {n} frames  idx {idxs[0]}..{idxs[-1]}  "
              f"span {span} (stride {stride})  res={tuple(images.shape[-2:])}")

        # STAGE 1: backbone (NO mask) -> Q/K + tokens. Coarse mask from attention; and
        # Stage-1 depth+intrinsic from the tokens (the original feeds THESE to Stage 3).
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=_AMP_DTYPE):
            tokens1, patch_start1, qk_dict, enc_feat = encoder.aggregator(
                images.to(_AMP_DTYPE), dyn_masks=None)
        if coarse_by_pass is not None:
            dyn_mask = coarse_by_pass[ci].to(images.device)   # global threshold, pass A
        else:
            dyn_mask, _ = encoder.compute_attention_dynamic_mask(images, qk_dict, enc_feat)  # [1, N, H, W]
        del qk_dict, enc_feat
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if args.stages >= 3:
            # FAITHFUL to the ORIGINAL VGGT4D (demo_vggt4d.py): Stage 3 uses
            #   depth + intrinsic from STAGE 1 (predictions1), poses from STAGE 2 (predictions2).
            # Stage 2 suppresses dynamic tokens, so its depth on the MOVING object is degraded
            # — exactly the region Stage 3 must reason about — hence Stage-1 depth is used.
            with torch.amp.autocast("cuda", enabled=False):
                pose1 = encoder.camera_head(tokens1)
                _, intrinsic_s1 = pose_encoding_to_extri_intri(pose1[-1], images.shape[-2:])
                depth_s1, depth_conf_s1 = encoder.depth_head(
                    tokens1, images=images, patch_start_idx=patch_start1)
            del tokens1
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # STAGE 2: re-run WITH the coarse mask (token suppression) -> refined poses.
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=_AMP_DTYPE):
                tokens2, _, _, _ = encoder.aggregator(
                    images.to(_AMP_DTYPE), dyn_masks=dyn_mask.to(images.device),
                    capture_qk=False)  # Stage 2 only needs poses; its Q/K is discarded
            with torch.amp.autocast("cuda", enabled=False):
                pose2 = encoder.camera_head(tokens2)
                extrinsic_s2, _ = pose_encoding_to_extri_intri(pose2[-1], images.shape[-2:])
            del tokens2
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # OPTIONAL: replace/augment the attention mask with a GEOMETRIC one.
            # The attention detector responds to how FAST a pixel moves, so it finds a
            # swinging arm and misses the torso. Flow residual instead asks whether a
            # pixel moves DIFFERENTLY from what the camera alone would produce, which a
            # slow torso does just as much as a fast arm -- so it covers whole objects.
            if args.mask_method in ("flow", "union"):
                res = flow_residual_map(
                    images[0], depth_s1[0].squeeze(-1), extrinsic_s2[0],
                    intrinsic_s1[0], depth_conf=None)
                # DEPTH-CONFIDENCE GATE, applied as an EXCLUSION rather than a zeroing.
                # Zeroing the residual at low-confidence pixels (the first attempt) put
                # 20% zeros INTO the distribution multi-Otsu then thresholds, which drags
                # the low class down, lowers the threshold and admits MORE pixels: measured
                # on removing_obstructing_box, mean mask area went 0.466 -> 0.605, i.e. the
                # gate made the mask bigger. So the suppressed pixels must be excluded from
                # the threshold estimate and then forced non-dynamic.
                _ck = None
                if args.flow_conf_quantile > 0:
                    _dc = depth_conf_s1[0]
                    while _dc.dim() > 3:
                        _dc = _dc.squeeze(-1)
                    _fq = _dc.flatten().float()
                    if _fq.numel() > 8_000_000:         # torch.quantile has an element cap
                        _fq = _fq[:: _fq.numel() // 4_000_000]
                    _cthr = torch.quantile(_fq, args.flow_conf_quantile)
                    _ck = (_dc > _cthr)
                    print(f"[FlowMask/conf] excluding {100.0 * (1.0 - _ck.float().mean().item()):.1f}% "
                          f"of pixels from the threshold estimate and from the mask "
                          f"(quantile={args.flow_conf_quantile:g}, conf>{_cthr.item():.4f}); "
                          f"residual mean {res.mean().item():.3f} px overall vs "
                          f"{res[_ck].mean().item():.3f} px on kept pixels", flush=True)
                # Threshold the same way the attention path does, so the two masks are
                # directly comparable and the multi-Otsu machinery is shared.
                if args.global_flow_thresh:
                    if args.flow_conf_quantile > 0:
                        raise SystemExit(
                            "--global_flow_thresh and --flow_conf_quantile cannot be "
                            "combined: the deferred path stores only the residual, so the "
                            "per-chunk exclusion mask would be lost and the global "
                            "threshold would be estimated over suppressed pixels -- the "
                            "exact bug this gate was rewritten to avoid. "
                            "--global_flow_thresh was measured and rejected anyway.")
                    if args.mask_method == "union":
                        raise SystemExit(
                            "--global_flow_thresh supports --mask_method flow only: union "
                            "needs the attention mask from this same pass, which the "
                            "deferred path does not keep.")
                    _r = res.detach().float().cpu().numpy()
                    # Per-chunk threshold on a small subsample, for the record ONLY --
                    # this is the number the old per-chunk path would have used, so the
                    # log shows the spread the global threshold replaces.
                    _sub = _r.reshape(-1)[::max(1, _r.size // 2_000_000)]
                    print(f"[FlowMask/deferred] chunk would have used "
                          f"{adaptive_multiotsu_variance(_sub, level=args.mask_otsu_level):.3f} "
                          f"(residual median={float(np.median(_sub)):.2f}px)", flush=True)
                    _emit_r = set(emit_idxs)
                    for _i in range(n):
                        if idxs[_i] in _emit_r:
                            deferred_res[idxs[_i]] = _r[_i].astype(np.float16)
                    del _r
                    continue      # thresholded, completed and saved after the loop
                _rv = (res[_ck] if _ck is not None else res)
                if args.mask_thresh_mad > 0:
                    # Robust: the background is the bulk, so the median sits in it and the
                    # MAD measures its spread; anything K sigma above that is motion.
                    _f = _rv.reshape(-1).float()
                    if _f.numel() > 4_000_000:
                        _f = _f[:: _f.numel() // 2_000_000]
                    _med = _f.median()
                    _mad = (_f - _med).abs().median() * 1.4826
                    thr = float(_med + args.mask_thresh_mad * _mad)
                    if thr < args.mask_thresh_min:
                        print(f"[FlowMask] floor: {thr:.3f} -> "
                              f"{args.mask_thresh_min:.3f} px (quiet background; below "
                              f"the flow estimator's own error the residual is noise)",
                              flush=True)
                        thr = float(args.mask_thresh_min)
                    print(f"[FlowMask] robust threshold={thr:.3f} "
                          f"(median {float(_med):.3f} + {args.mask_thresh_mad:g} x "
                          f"{float(_mad):.3f}); multi-Otsu would have said "
                          f"{adaptive_multiotsu_variance(_f.cpu().numpy(), level=args.mask_otsu_level):.3f}",
                          flush=True)
                else:
                    thr = adaptive_multiotsu_variance(
                        _rv.cpu().numpy(), level=args.mask_otsu_level)
                if args.save_residual:
                    # Drawn with the threshold this chunk ACTUALLY used. It used to
                    # recompute its own Otsu estimate here, so under --mask_thresh_mad
                    # the seed column showed a threshold no mask was ever built from --
                    # a diagnostic that cannot disagree with the run is the whole point.
                    _rd = out_dir / "residual"
                    _rd.mkdir(parents=True, exist_ok=True)
                    _emit_v = set(emit_idxs)
                    _dep = depth_s1[0].squeeze(-1).detach().float().cpu().numpy()
                    _res_np = res.detach().float().cpu().numpy()
                    for _i in range(n):
                        if idxs[_i] not in _emit_v:
                            continue
                        save_residual_panel(images[0, _i], _res_np[_i], _dep[_i],
                                            thr, _rd / f"{chunk_paths[_i].stem}.png",
                                            vmax=args.residual_vis_max)
                    print(f"[Residual] wrote {len(_emit_v)} panels to {_rd} "
                          f"(seeds at the threshold used: {thr:.3f})", flush=True)
                _fm = (res > thr)
                if _ck is not None:
                    _fm = _fm & _ck      # a low-confidence pixel is never evidence of motion
                flow_mask = _fm.float().unsqueeze(0)
                print(f"[FlowMask] residual threshold={thr:.3f}, "
                      f"dynamic pixels={flow_mask.mean()*100:.1f}% "
                      f"(attention gave {dyn_mask.mean()*100:.1f}%)", flush=True)
                dyn_mask = (torch.maximum(dyn_mask, flow_mask) if args.mask_method == "union"
                            else flow_mask)

            # STAGE 3: geometric refinement using Stage-1 depth + Stage-1 intrinsic + Stage-2 poses.
            # refine_dynamic_mask takes EXTRINSIC (world2cam) and inverts it to cam2world
            # internally, matching the original's predictions2["cam2world"].
            with torch.amp.autocast("cuda", enabled=False):
                dyn_mask = encoder.refine_dynamic_mask(
                    images, depth_s1, extrinsic_s2, intrinsic_s1, dyn_mask)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            del tokens1

        dyn_mask = dyn_mask.float().cpu()

        # Gate BEFORE completion. Completion does not only join an object to itself
        # -- close=4 + dilate=2 also bridges a person to the desk they stand beside,
        # and the gate then judges ONE component containing both. Measured: it either
        # passed (person AND desk marked) or failed (person gone entirely), which is
        # the same bug showing up two ways. On the raw detection those are separate
        # components, so the static ones can be removed and completion afterwards
        # grows only what survived.
        # PROPAGATION runs FIRST, because it repairs the DETECTION: everything
        # after it (gate, SAM, morphology) operates on what the detector found, so
        # a frame where the detector lost the object is a frame they all inherit.
        if args.mask_propagate > 0:
            _m = propagate_masks(dyn_mask[0].to(device), images[0],
                                 max_carry=args.mask_propagate)
            dyn_mask = _m.detach().cpu().unsqueeze(0)

        if args.mask_motion_gate > 0:
            if args.stages < 3:
                print("[MotionGate] needs --stages 3 (Stage-1 depth + Stage-2 poses); skipping")
            else:
                _gdc = None
                if args.flow_conf_quantile > 0:
                    _gdc = depth_conf_s1[0]
                    while _gdc.dim() > 3:
                        _gdc = _gdc.squeeze(-1)
                _res = flow_residual_map(images[0], depth_s1[0].squeeze(-1),
                                         extrinsic_s2[0], intrinsic_s1[0],
                                         depth_conf=_gdc,
                                         conf_quantile=args.flow_conf_quantile).cpu().numpy()
                _before = float(dyn_mask.mean())
                _g = motion_gate_masks(dyn_mask[0].numpy(), _res,
                                       mult=args.mask_motion_gate)
                print(f"[MotionGate] dynamic pixels {100*_before:.1f}% -> "
                      f"{100*_g.mean():.1f}% (mult={args.mask_motion_gate}, "
                      f"residual median={float(np.median(_res)):.2f}px)", flush=True)
                dyn_mask = torch.from_numpy(_g).unsqueeze(0)

        # The detector returns PARTS of an object (limbs and outlines, not the
        # torso interior), and every downstream mechanism then splits the person:
        # masked parts get handled, unmasked parts stay and render from every
        # frame at once. Completing the shape first is what makes the mask
        # describe an OBJECT rather than the places motion was easiest to see.
        # SAM completion runs BEFORE morphology and AFTER any motion gate, the same
        # ordering commit 3ff0d87 established: gate first so nothing static is grown,
        # then complete, then let morphology tidy what is left. It replaces what
        # close/fill were reaching for -- an object prior instead of a disk.
        # WHOLE-SEQUENCE propagation: the chunk loop only COLLECTS seeds here, and a
        # single pass after the loop grows them. SAM 2's video predictor must see the
        # whole sequence for its anchors to be spread over it, and its memory bank to
        # carry an object across a gap the detector lost -- a gap that may be longer
        # than one chunk. See --sam_video_global for the measurement.
        if args.sam_video and args.sam_video_global:
            _emit = set(emit_idxs)
            # float16: 900 frames of 392x518 depth is 0.37 GB here against 0.73 GB
            # as float32, and the veto thresholds a RELATIVE gradient, which does not
            # need more precision than that.
            # COLLECT DEPTH WHENEVER A CACHE IS BEING WRITTEN, even with the veto off.
            # A cache exists to serve arms with DIFFERENT flags, so what it stores
            # cannot depend on the flags of whichever arm happened to write it. The
            # control wrote first here, the veto arm inherited a depth-less cache, and
            # the A/B silently became control-vs-control.
            _dv = None
            if args.sam_depth_veto > 0 or _write_cache:
                try:
                    _dv = depth_s1[0].squeeze(-1).detach().float().cpu().numpy()
                except NameError:
                    print("[sam-video] no Stage-1 depth (needs --stages 3); the depth "
                          "veto is unavailable and the seed cache will not carry depth",
                          flush=True)
            for i in range(n):
                if idxs[i] in _emit:
                    deferred_seeds[idxs[i]] = (dyn_mask[0, i].numpy() > 0.5)
                    if _dv is not None:
                        deferred_depth[idxs[i]] = _dv[i].astype(np.float16)
            continue

        if args.sam_complete or args.sam_video:
            _img = (images[0].detach().float().clamp(0, 1).cpu().numpy()
                    .transpose(0, 2, 3, 1) * 255).astype(np.uint8)   # [V,H,W,3]
        if args.sam_video:
            # VIDEO propagation, for a detector whose seeds are precise but sparse.
            # The per-frame path assumes a seed on every frame; measured on balloon the
            # flow detector leaves 42.1% of frames empty in runs of up to 73, which no
            # per-frame completion and no RAFT mask-warp can bridge.
            from src.model.encoder.sam_video_complete import sam_video_complete
            _m = sam_video_complete(
                _img, dyn_mask[0].numpy().astype(bool), model_id=args.sam_model,
                ckpt=args.sam_ckpt, device=str(device),
                max_anchors=args.sam_anchors,
                min_seed_area=args.sam_min_seed_area,
                max_growth=args.sam_max_growth,
                max_frame_frac=args.sam_max_frame_frac,
                support_window=args.sam_support_window,
                support_frac=args.sam_support_frac)
            dyn_mask = torch.from_numpy(_m).unsqueeze(0)
        elif args.sam_complete:
            _m = sam_complete_masks(
                _img, dyn_mask[0].numpy(), model_id=args.sam_model,
                ckpt=args.sam_ckpt, device=str(device), n_points=args.sam_points,
                min_seed_area=args.sam_min_seed_area,
                max_growth=args.sam_max_growth)
            dyn_mask = torch.from_numpy(_m).unsqueeze(0)

        if (args.mask_close or args.mask_fill or args.mask_min_area or args.mask_dilate):
            _m = complete_masks(dyn_mask[0].numpy(), close=args.mask_close,
                                fill=args.mask_fill, min_area=args.mask_min_area,
                                dilate=args.mask_dilate)
            print(f"[MaskPost] dynamic pixels {dyn_mask.mean()*100:.1f}% -> "
                  f"{_m.mean()*100:.1f}% (close={args.mask_close} fill={args.mask_fill} "
                  f"min_area={args.mask_min_area} dilate={args.mask_dilate})", flush=True)
            dyn_mask = torch.from_numpy(_m).unsqueeze(0)

        emit_set = set(emit_idxs)
        for i, p in enumerate(chunk_paths):
            if idxs[i] not in emit_set:
                continue          # margin frame: context only, its own window is truncated
            m = dyn_mask[0, i].numpy()  # [H, W] in {0,1}
            save_mask_png(m, masks_dir / f"{p.stem}.png")
            if args.save_overlays:
                save_overlay_png(images[0, i], m, overlays_dir / f"{p.stem}.png")
            per_frame_fraction[p.name] = float((m > 0.5).mean())

    # ---- one global threshold over every chunk's residuals (--global_flow_thresh) --
    if deferred_res:
        order_r = sorted(deferred_res)
        # Subsample for the threshold: adaptive_multiotsu_variance np.digitize()s its
        # whole input three times, which at ~190M values is several GB of int64 -- the
        # same host OOM that killed chunk 512 this morning. A threshold is a statistic
        # of the VALUE distribution, so a strided sample gives the same answer. The
        # stride does not align with the row length, so pixels are drawn evenly.
        _target = 20_000_000
        _per = max(1, _target // max(len(order_r), 1))
        _parts = []
        for _i in order_r:
            _f = deferred_res[_i].reshape(-1)
            _parts.append(_f[::max(1, _f.size // max(_per, 1))])
        _sample = np.concatenate(_parts).astype(np.float32)
        del _parts
        thr_g = adaptive_multiotsu_variance(_sample, level=args.mask_otsu_level)
        print(f"[FlowMask/global] threshold={thr_g:.3f} from {_sample.size} sampled "
              f"residuals over {len(order_r)} frames (compare the per-chunk values above)",
              flush=True)
        del _sample
        for _i in order_r:
            deferred_seeds[_i] = (deferred_res[_i].astype(np.float32) > thr_g)
            deferred_res[_i] = None
        deferred_res.clear()
        _sf = np.array([m.mean() for m in deferred_seeds.values()])
        print(f"[FlowMask/global] seeds cover {100 * _sf.mean():.2f}% of pixels, "
              f"{100 * float((_sf == 0).mean()):.1f}% of frames empty", flush=True)

    # ---- whole-sequence completion and save for any deferred path ---------------
    if deferred_seeds:
        order = sorted(deferred_seeds)
        seeds = np.stack([deferred_seeds[i] for i in order])          # [N, H, W] bool
        _prop = bool(args.sam_video and args.sam_video_global)
        print(f"[deferred] {len(order)} frames collected over the whole sequence; "
              f"propagation={'on' if _prop else 'off'}", flush=True)
        # Write the cache the moment the seeds exist, BEFORE propagation, so an arm
        # that dies in SAM still leaves a reusable detection behind. Seeds are
        # bit-packed (27 MB for 1067 frames at 392x518, vs 217 MB as bool) and depth
        # is float16, which is ample for a RELATIVE depth-jump test.
        if args.seed_cache and not Path(args.seed_cache).exists():
            _dsave = None
            if len(deferred_depth) == len(order):
                _dsave = np.stack([deferred_depth[i] for i in order]).astype(np.float16)
            Path(args.seed_cache).resolve().parent.mkdir(parents=True, exist_ok=True)
            _kw = {"seeds": np.packbits(seeds, axis=-1),
                   "w": np.int64(seeds.shape[-1])}
            if _dsave is not None:
                _kw["depth"] = _dsave
            np.savez(args.seed_cache, **_kw)
            print(f"[seed-cache] WROTE {args.seed_cache} "
                  f"({Path(args.seed_cache).stat().st_size / 1e6:.0f} MB, "
                  f"depth={'yes' if _dsave is not None else 'no'}). Point every arm of "
                  f"a mask A/B at this file so they share one detection.", flush=True)
            if _dsave is None:
                print("[seed-cache] ⚠️ NO DEPTH IN THIS CACHE -- any arm using "
                      "--sam_depth_veto off it will now ABORT rather than quietly skip "
                      "the veto. Needs --stages 3 and the whole-sequence SAM path.",
                      flush=True)
            del _dsave
        # Reload the frames as uint8 -- needed to PROMPT propagation and to draw
        # overlays, and for nothing else. The whole-sequence uint8 array is ~0.75 GB at
        # 518 px for 900 frames; a float copy of all of them on the GPU is not, which
        # is why this batches the decode and keeps only uint8.
        imgs = None
        if _prop or args.save_overlays:
            imgs = np.empty((len(order),) + seeds.shape[1:] + (3,), dtype=np.uint8)
        for st in range(0, len(order) if imgs is not None else 0, 128):
            blk = [str(frame_paths[i]) for i in order[st:st + 128]]
            t = load_and_preprocess_images(blk, mode=args.preprocess_mode,
                                           target_size=args.det_resolution)
            if tuple(t.shape[-2:]) != seeds.shape[1:]:
                raise RuntimeError(
                    f"reloaded frames are {tuple(t.shape[-2:])} but seeds are "
                    f"{seeds.shape[1:]}; propagation needs them aligned")
            imgs[st:st + len(blk)] = (t.float().clamp(0, 1).numpy()
                                      .transpose(0, 2, 3, 1) * 255).astype(np.uint8)
        if _prop:
            from src.model.encoder.sam_video_complete import sam_video_complete
            _depth_stack = None
            if args.sam_depth_veto > 0:
                if len(deferred_depth) == len(order):
                    _depth_stack = np.stack([deferred_depth[i] for i in order]
                                            ).astype(np.float32)
                else:
                    print(f"[sam-video] depth collected for {len(deferred_depth)} of "
                          f"{len(order)} frames; veto needs all of them, skipping",
                          flush=True)
            grown = sam_video_complete(
                imgs, seeds, model_id=args.sam_model, ckpt=args.sam_ckpt,
                device=str(device), max_anchors=args.sam_anchors,
                min_seed_area=args.sam_min_seed_area,
                max_growth=args.sam_max_growth,
                max_frame_frac=args.sam_max_frame_frac,
                support_window=args.sam_support_window,
                support_frac=args.sam_support_frac,
                depth=_depth_stack, depth_jump=args.sam_depth_veto)
            del _depth_stack
            deferred_depth.clear()
        else:
            grown = seeds          # --global_flow_thresh alone: seeds ARE the mask
        if (args.mask_close or args.mask_fill or args.mask_min_area or args.mask_dilate):
            grown = complete_masks(grown.astype(np.float32), close=args.mask_close,
                                   fill=args.mask_fill, min_area=args.mask_min_area,
                                   dilate=args.mask_dilate)
        for k, fi in enumerate(order):
            fp = frame_paths[fi]
            m = np.asarray(grown[k], dtype=np.float32)
            save_mask_png(m, masks_dir / f"{fp.stem}.png")
            if args.save_overlays:
                save_overlay_png(torch.from_numpy(imgs[k]).permute(2, 0, 1).float() / 255.0,
                                 m, overlays_dir / f"{fp.stem}.png")
            per_frame_fraction[fp.name] = float((m > 0.5).mean())

    fracs = np.array(list(per_frame_fraction.values()))
    meta = {
        "dataset_name": args.dataset_name,
        "n_frames": len(frame_paths),
        "chunk_size": args.chunk_size,
        "frame_stride": stride,
        "frame_stride_arg": args.frame_stride,
        "n_passes": len(passes),
        "pass_margin": args.pass_margin,
        "mask_normalize": args.mask_normalize,
        "mask_aggregate": args.mask_aggregate,
        "mask_method": args.mask_method,
        "mask_otsu_level": args.mask_otsu_level,
        "global_post": args.global_post,
        "sam_video_global": args.sam_video_global,
        "global_flow_thresh": args.global_flow_thresh,
        "sam_max_frame_frac": args.sam_max_frame_frac,
        "flow_conf_quantile": args.flow_conf_quantile,
        "mask_thresh_mad": args.mask_thresh_mad,
        "mask_thresh_min": args.mask_thresh_min,
        "sam_support_window": args.sam_support_window,
        "sam_support_frac": args.sam_support_frac,
        "sam_depth_veto": args.sam_depth_veto,
        "mask_motion_gate": args.mask_motion_gate,
        "mask_close": args.mask_close,
        "mask_fill": args.mask_fill,
        "mask_min_area": args.mask_min_area,
        "mask_dilate": args.mask_dilate,
        "mask_propagate": args.mask_propagate,
        "sam_complete": args.sam_complete,
        "sam_model": args.sam_model if args.sam_complete else None,
        "sam_max_growth": args.sam_max_growth if args.sam_complete else None,
        "mask_n_clusters": args.mask_n_clusters,
        "preprocess_mode": args.preprocess_mode,
        "det_resolution": args.det_resolution,
        "stages": args.stages,
        "dyn_fraction_mean": float(fracs.mean()) if len(fracs) else 0.0,
        "dyn_fraction_min": float(fracs.min()) if len(fracs) else 0.0,
        "dyn_fraction_max": float(fracs.max()) if len(fracs) else 0.0,
    }
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Done. Masks -> {masks_dir}")
    print(f"Dynamic fraction: mean {meta['dyn_fraction_mean']*100:.1f}%  "
          f"(min {meta['dyn_fraction_min']*100:.1f}%, max {meta['dyn_fraction_max']*100:.1f}%)")
    print("Now LOOK at the overlays: does the moving object light up?")
    print("=" * 60)


if __name__ == "__main__":
    main()
