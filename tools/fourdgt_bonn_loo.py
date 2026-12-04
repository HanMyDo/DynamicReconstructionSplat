"""Run 4DGT across a Bonn/TUM sequence under OUR leave-one-out protocol.

Mirrors tools/movies_bonn_loo.py and tools/neoverse_bonn_loo.py so the same pairing
and scoring tools work on the output: a sliding window, the MIDDLE frame held out,
rendered at that frame's camera and timestep, written as pred/gt pairs named by
SOURCE frame index.

WHY 4DGT. A third feed-forward peer, and the one closest to us in training data:
"4DGT: Learning a 4D Gaussian Transformer Using Real-World Monocular Videos"
(NeurIPS 2025 spotlight, Meta / Project Aria, arXiv 2506.08015). Feed-forward,
monocular, dynamic, no per-scene optimization. Like MoVieS and unlike NeoVerse it
REQUIRES camera poses as input.

WHAT IS LOADED. `FourDGTDemo` from tlod/demo.py, which is standalone -- it builds the
model from a config file and a checkpoint and never touches their dataset class. We
call `encode()` once per window and `render_image()` once at the held-out camera and
timestamp. That is their own public inference path, not a re-implementation.

SIX THINGS THAT MUST MATCH THEIR DATASET, each silently wrong if skipped
(all verified against tlod/data_loader/mvaria_dataset.py and .../utils.py):

1. IMAGES ARE IN [-1, 1], not [0, 1]. Their loader ends with `imgs = imgs * 2 - 1`
   and the renderer ends with `img = (img * 2 - 1).clamp(-1, 1)`, so the OUTPUT is
   in [-1, 1] too and has to be mapped back before scoring.

2. THE 20-FLOAT CAMERA VECTOR is [flattened 4x4 OpenGL c2w, fov_x, fov_y,
   principal_x/W, principal_y/H]. We call their own `pack_c2ws_to_cameras` rather
   than rebuilding it, because `prepare_cameras` in demo.py inverts exactly that
   packing (it flips Y and Z back to OpenCV and recovers fx from fov_x).

3. CAMERAS ARE RE-CENTRED by `align_c2ws(c2ws, average_c2ws(...))`, which is a rigid
   inv(c2w_avg) @ c2w with NO scale change. Their config has align_cameras=true, so
   skipping it would hand the model poses in a frame it never saw in training. Again
   we call their functions.

4. CAMERAS MUST STAY ON CPU. `prepare_cameras` allocates `ixts` with a bare
   `torch.zeros(...)` and then assigns from `cameras[..., 16]`; a CUDA `cameras`
   makes that a cross-device assignment and raises.

5. TIMESTAMPS ARE SECONDS RELATIVE TO THE WINDOW, their `ts -= ts.min()`. Bonn and
   TUM filenames are unix seconds, so this is exact -- no normalisation to [0, 1]
   like MoVieS wants.

6. RESOLUTION MUST DIVIDE 56, not just 14. The ViT patch is 14 but the encoder also
   has `global_downsample=(4, 4, 1)` over `n_levels=3`, so a side that is 14k but
   not 56k breaks the level-of-detail pyramid. 518 (= 14 x 37) does NOT divide 56,
   which is why this runner cannot use our own 392x518 grid. 336x448 is EXACTLY 4:3
   like Bonn and TUM (640x480), divides 56 both ways, and is the same grid the
   NeoVerse runner uses -- so the two external baselines see identical pixels.

POSES: VGGT, matching the MoVieS runner. Three reasons, and the third is the one
that makes the comparison fair rather than merely convenient:
  - Bonn's groundtruth.txt tracks a MOCAP MARKER frame, not the camera optical
    frame, and that fixed offset does not cancel under canonicalisation; it cost
    MoVieS ~10 dB under leave-one-out.
  - It is the same pose source our own method uses, so neither side gets a better
    camera than the other.
  - VGGT sees the whole window INCLUDING the held-out frame when predicting poses.
    That is not a leak we are granting the baseline: our own pipeline does exactly
    the same thing (VGGT runs over all frames, then `--eval_loo` drops the held-out
    view's Gaussians), so the pose condition is matched. Only the IMAGE is withheld.
  ⚠️ State the remaining asymmetry in the writeup: 4DGT and MoVieS are HANDED
  cameras, ours predicts its own and is scored under the harder input condition.

PAIRING: TAKE THE HELD-OUT FRAMES FROM OUR RUN, DO NOT RE-DERIVE THEM.
`--match_images <our eval's images/>` reads the stems out of `b{batch}_v{view}_{stem}.png`
and centres one window on each, so both sides hold out the SAME frames by
construction. Measured on crowd: the natural grid (`window_step 5`, holding out
every 5th frame from 128) and our cmp8 run share **ZERO** stems, because our eval
indexes a POSE-FILTERED frame list and the two land in different residue classes
mod 5. That is the same off-by-phase that once paired 0 frames between our renders
and MoVieS's. Offset arithmetic can fix it; reading the stems cannot get it wrong.

POSES ARE COMPUTED IN A SEPARATE PASS by default. 4DGT's full checkpoint is 14.5 GB
and the no-flash-attention fallback (below) is memory-hungry, so co-residing VGGT
with it is asking for an OOM that looks like a 4DGT failure. `--poses_only` writes
every window's cameras to an .npz from an env that has VGGT (`movies`), and the
4DGT pass reads them back. Same numbers, two cards' worth of headroom.

NO FLASH-ATTENTION OR APEX NEEDED. `tlod/models/blocks.py` guards both behind
`enable_flash_attn` / `enable_layernorm_kernel` in the model config, and the
fallbacks are plain attention and `nn.LayerNorm` -- mathematically the same, just
slower and heavier. Their install doc wants a source build of flash-attn and NVIDIA
apex against a cu124 torch; this cluster is on torch 2.11.0+cu128 (Blackwell), where
that build is both long and likely to fail. Copy the model config, set both flags
False, and point `--config` at the copy.

WINDOW SIZE: 33, SO THE MODEL IS GIVEN 32. The encoder splits the time axis into
`local_split = 4` groups for frame-wise attention
(`image_encoder_TLoD.forward_global_local_detail`), so THE INPUT FRAME COUNT MUST
DIVIDE 4 -- a window of 32 leaves 31 inputs after the hold-out and dies inside
einops. 33 leaves exactly 32, which is also the count our nf32 arm is given, so the
matching is on the number that matters rather than on the window label. The cost is
a span of 32*stride instead of 31*stride source frames: 8.5 s against 8.3 s at
stride 8. Their native rolling window is 64 inputs, also divisible by 4.
⚠️ Input frame count moves our own numbers a lot (matching density erased the nf32
gain once), so whatever is used here must be the count our arm is run at.
⛔ Do NOT "fix" this by setting local_split=1 in the config: it is how the model was
trained, not a tunable.

RUN, two passes (cluster, GPU for both):

  # 1. cameras, in an env that has VGGT -- 4DGT is never loaded
  conda activate movies
  python ~/DynamicReconstructionSplat/tools/fourdgt_bonn_loo.py \
      --seq_dir ~/data/bonn/rgbd_bonn_dataset/rgbd_bonn_crowd \
      --out ~/4DGT/out/loo_crowd_s8 --poses_npz ~/4DGT/poses_crowd_s8.npz \
      --poses_only --stride 8 --window_step 5

  # 2. 4DGT itself, reading those cameras back
  conda activate 4dgt
  python ~/DynamicReconstructionSplat/tools/fourdgt_bonn_loo.py \
      --seq_dir ~/data/bonn/rgbd_bonn_dataset/rgbd_bonn_crowd \
      --out ~/4DGT/out/loo_crowd_s8 --poses_npz ~/4DGT/poses_crowd_s8.npz \
      --config configs/models/tlod-l3-noflash.py \
      --stride 8 --window_step 5 --max_windows 2      # drop --max_windows for the real run

where tlod-l3-noflash.py is tlod-l3.py with enable_flash_attn and
enable_layernorm_kernel set False.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Same presets as tools/movies_bonn_loo.py -- duplicated rather than imported
# because that module runs a MoVieS-specific sys.path hack at import time. Keep the
# two copies in step: handing a baseline the wrong camera silently handicaps it.
BONN_K = dict(fx=542.822841, fy=542.576870, cx=315.593520, cy=237.756098, SRC_W=640, SRC_H=480)
TUM_FR3_K = dict(fx=535.4, fy=539.2, cx=320.1, cy=247.6, SRC_W=640, SRC_H=480)
INTRINSIC_PRESETS = {"bonn": BONN_K, "tum_fr3": TUM_FR3_K}

_VGGT = {}


def vggt_poses(imgs_np):
    """Predict camera-to-world for a window with VGGT, canonicalised to frame 0.

    imgs_np: (F, 3, H, W) in [0, 1]  ->  (F, 4, 4) c2w.
    Byte-for-byte the same procedure as tools/movies_bonn_loo.py.
    """
    from vggt.models.vggt import VGGT  # noqa: PLC0415
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    if "m" not in _VGGT:
        _VGGT["m"] = VGGT.from_pretrained("facebook/VGGT-1B").to("cuda").eval()
    m = _VGGT["m"]
    im = torch.from_numpy(imgs_np).float().unsqueeze(0).to("cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = m(im)
    extr, _ = pose_encoding_to_extri_intri(pred["pose_enc"], im.shape[-2:])
    extr = extr[0].float().cpu().numpy()                 # (F, 3, 4) world-to-camera
    W2C = np.tile(np.eye(4), (extr.shape[0], 1, 1))
    W2C[:, :3, :4] = extr
    C2W = np.linalg.inv(W2C)
    return np.linalg.inv(C2W[0])[None] @ C2W             # canonical


def quat_to_R(qx, qy, qz, qw):
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def load_tum_poses(path):
    ts, T = [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        v = [float(x) for x in line.split()]
        M = np.eye(4)
        M[:3, :3] = quat_to_R(*v[4:8])
        M[:3, 3] = v[1:4]
        ts.append(v[0])
        T.append(M)
    return np.array(ts), np.stack(T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_dir", required=True, help="sequence dir containing rgb/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fourdgt_dir", default=str(Path.home() / "4DGT"),
                    help="checkout root, so `tlod` is importable")
    ap.add_argument("--config", default="configs/models/tlod-l3.py",
                    help="tlod-l3.py goes with 4dgt_full.pth; tlod.py with 4dgt_1st_stage.pth")
    ap.add_argument("--checkpoint", default="checkpoints/4dgt_full.pth")
    ap.add_argument("--frames", type=int, default=33,
                    help="window size INCLUDING the held-out frame, so the model sees "
                         "frames-1. 33 -> 32 inputs, matching our nf32 arm.")
    ap.add_argument("--local_split", type=int, default=4,
                    help="`local_split` from the model config; the input frame count must "
                         "divide it. Only used for the up-front check.")
    ap.add_argument("--stride", type=int, default=8, help="frame spacing inside a window")
    ap.add_argument("--window_step", type=int, default=5, help="how far the window slides")
    ap.add_argument("--match_images", default="",
                    help="Our eval's images/ dir. Centres one window on each held-out stem "
                         "found there instead of using a regular grid, so both sides score "
                         "the SAME frames. Overrides --window_step.")
    ap.add_argument("--max_windows", type=int, default=0, help="0 = whole sequence")
    # See point 6 in the module docstring: both sides must divide 56.
    ap.add_argument("--height", type=int, default=336)
    ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--intrinsics", choices=sorted(INTRINSIC_PRESETS), default="bonn",
                    help="MUST match the sequence -- the wrong preset silently handicaps 4DGT")
    ap.add_argument("--poses", choices=["vggt", "gt"], default="vggt",
                    help="vggt is the settled protocol (see the module docstring); gt is "
                         "offered only to reproduce the mocap-frame failure on purpose")
    ap.add_argument("--poses_npz", default="",
                    help="Cache of per-window cameras. Written by --poses_only, read back "
                         "here so VGGT and 4DGT never occupy the same card.")
    ap.add_argument("--poses_only", action="store_true",
                    help="Compute every window's poses, write --poses_npz and exit. Run this "
                         "in an env that has VGGT (e.g. `movies`); 4DGT is never loaded.")
    ap.add_argument("--vggt_path", default=str(Path.home() / "MoVieS" / "extensions" / "vggt"),
                    help="dir to put on sys.path so `import vggt` works")
    ap.add_argument("--self_recon", action="store_true",
                    help="Feed the held-out frame as an INPUT too. The symmetric counterpart "
                         "to running our eval WITHOUT --eval_loo. Weaker than LOO because it "
                         "hides pose error -- report it alongside LOO, never instead of it.")
    ap.add_argument("--fp32", action="store_true", help="default is bfloat16")
    args = ap.parse_args()

    n_in = args.frames if args.self_recon else args.frames - 1
    if n_in % args.local_split:
        raise SystemExit(
            f"the model is given {n_in} frames, which does not divide local_split="
            f"{args.local_split}; the encoder's time-axis split would fail inside einops. "
            f"Use --frames {n_in + args.local_split - n_in % args.local_split + (0 if args.self_recon else 1)}"
            f" or --self_recon with a multiple of {args.local_split}.")

    if args.height % 56 or args.width % 56:
        raise SystemExit(
            f"--height/--width must divide 56 (ViT patch 14 x global_downsample 4); "
            f"got {args.height}x{args.width}. 336x448 is exactly 4:3 and valid.")

    if args.poses_only and not args.poses_npz:
        raise SystemExit("--poses_only needs --poses_npz to write to")

    if not args.poses_only:
        sys.path.insert(0, args.fourdgt_dir)
        from tlod.demo import FourDGTDemo
        from tlod.data_loader.utils import pack_c2ws_to_cameras
        from tlod.easyvolcap.utils.cam_utils import align_c2ws, average_c2ws
    if os.path.isdir(args.vggt_path):
        sys.path.append(args.vggt_path)

    os.makedirs(args.out, exist_ok=True)

    rgb = sorted((Path(args.seq_dir) / "rgb").glob("*.png"))
    if not rgb:
        raise SystemExit(f"no PNGs under {args.seq_dir}/rgb")

    gt_ts = gt_T = None
    if args.poses == "gt":
        gt_path = Path(args.seq_dir) / "groundtruth.txt"
        if not gt_path.exists():
            raise SystemExit(f"--poses gt needs {gt_path}; use --poses vggt")
        gt_ts, gt_T = load_tum_poses(str(gt_path))

    span = (args.frames - 1) * args.stride
    hold = args.frames // 2                     # middle frame is held out
    if args.match_images:
        where = {p.stem: i for i, p in enumerate(rgb)}
        stems = sorted({f.stem.split("_")[-1] for f in Path(args.match_images).glob("*.png")})
        missing = [t for t in stems if t not in where]
        starts, dropped = [], []
        for t in stems:
            if t in where:
                st = where[t] - hold * args.stride
                (starts if 0 <= st <= len(rgb) - 1 - span else dropped).append(st)
        starts = sorted(starts)
        print(f"--match_images: {len(stems)} stems -> {len(starts)} windows "
              f"({len(dropped)} too close to an end, {len(missing)} not in rgb/)")
        if not starts:
            raise SystemExit("no stem gave a usable window; check --seq_dir matches "
                             "the run that produced --match_images")
    else:
        starts = list(range(0, len(rgb) - span, args.window_step))
    if args.max_windows:
        starts = starts[: args.max_windows]
    print(f"{len(rgb)} frames -> {len(starts)} windows ({args.frames} frames, "
          f"stride {args.stride}, step {args.window_step}, hold={hold}, "
          f"{args.height}x{args.width}, poses={args.poses}, self_recon={args.self_recon})",
          flush=True)

    # Poses cached by a previous --poses_only pass, keyed by window start.
    grid = np.array([args.frames, args.stride], np.int64)
    starts_arr = np.array(starts, np.int64)
    cache = dict(np.load(args.poses_npz)) if (
        args.poses_npz and os.path.exists(args.poses_npz) and not args.poses_only) else None
    if cache is not None:
        got = cache.pop("_grid", None)
        got_s = cache.pop("_starts", None)
        if got is None or not np.array_equal(got, grid):
            raise SystemExit(
                f"{args.poses_npz} was written for frames/stride "
                f"{list(got) if got is not None else 'unknown'}, this run wants "
                f"{list(grid)}. Each window's cameras are per-FRAME, so a stale cache "
                f"would hand the model the wrong number of poses. Rebuild with "
                f"--poses_only.")
        if got_s is None or not np.array_equal(got_s, starts_arr):
            raise SystemExit(
                f"{args.poses_npz} covers {0 if got_s is None else len(got_s)} windows "
                f"and this run wants {len(starts_arr)} at different starts. Rebuild "
                f"with --poses_only and the SAME --match_images/--window_step.")
        print(f"loaded {len(cache)} cached windows from {args.poses_npz}")

    demo = None
    if not args.poses_only:
        demo = FourDGTDemo(
            config_path=os.path.join(args.fourdgt_dir, args.config),
            checkpoint_path=os.path.join(args.fourdgt_dir, args.checkpoint),
            device="cuda", output_dir=args.out, fp32=args.fp32,
        )

    # Intrinsics scaled from the 640x480 source to the render grid.
    P = INTRINSIC_PRESETS[args.intrinsics]
    sx, sy = args.width / P["SRC_W"], args.height / P["SRC_H"]
    K1 = np.array([[P["fx"] * sx, 0, P["cx"] * sx],
                   [0, P["fy"] * sy, P["cy"] * sy],
                   [0, 0, 1]], np.float32)

    n, saved = 0, {}
    for w, s in enumerate(starts):
        idx = [s + i * args.stride for i in range(args.frames)]
        paths = [rgb[i] for i in idx]
        imgs = np.stack([
            np.asarray(Image.open(str(p)).convert("RGB")
                       .resize((args.width, args.height), Image.BILINEAR),
                       np.float32).transpose(2, 0, 1) / 255.0
            for p in paths])                                  # (F, 3, H, W) in [0, 1]

        # Unix seconds from the filename; their loader does exactly `ts -= ts.min()`.
        tss = np.array([float(p.stem) for p in paths], np.float64)
        t_rel = (tss - tss.min()).astype(np.float32)

        key = f"w{s:06d}"
        if cache is not None:
            if key not in cache:
                raise SystemExit(
                    f"{args.poses_npz} has no {key}: it was written for a different "
                    f"--stride/--frames/--window_step grid. Rebuild it with --poses_only.")
            C2W = cache[key]
        elif args.poses == "vggt":
            C2W = vggt_poses(imgs)
        else:
            C2W = np.stack([gt_T[np.argmin(np.abs(gt_ts - t))] for t in tss])
            C2W = np.linalg.inv(C2W[0])[None] @ C2W

        if args.poses_only:
            saved[key] = C2W.astype(np.float32)
            if w % 10 == 0:
                print(f"  poses {w:4d}/{len(starts)}  window start {s}", flush=True)
            continue

        # Their canonicalisation, computed over the WHOLE window so the held-out
        # camera lands in the same frame as the inputs.
        c2w_avg = average_c2ws(C2W, align_cameras=False, look_at_center=True)
        C2W_al = align_c2ws(C2W, c2w_avg)                      # (F, 3, 4), rigid
        Ks = np.tile(K1, (args.frames, 1, 1))
        Hs = np.full(args.frames, args.height, np.float32)
        Ws = np.full(args.frames, args.width, np.float32)
        cams = pack_c2ws_to_cameras(C2W_al, Ks, Hs, Ws).astype(np.float32)   # (F, 20)

        keep = (list(range(args.frames)) if args.self_recon
                else [i for i in range(args.frames) if i != hold])

        # [-1, 1], their loader's final step. CAMERAS STAY ON CPU (point 4).
        in_img = torch.from_numpy(imgs[keep] * 2 - 1).unsqueeze(0)
        in_cam = torch.from_numpy(cams[keep]).unsqueeze(0)
        in_t = torch.from_numpy(t_rel[keep]).unsqueeze(0)

        gaussians = demo.encode(in_img, in_cam, in_t,
                                height=args.height, width=args.width)
        out = demo.render_image(
            gaussians,
            torch.from_numpy(cams[[hold]]).unsqueeze(0),       # [1, 1, 20]
            torch.from_numpy(t_rel[[hold]]).unsqueeze(0),      # [1, 1]
            render_mode="RGB",
        )

        # Renderer emits [-1, 1] (`img = (img * 2 - 1).clamp(-1, 1)`); map back.
        pred = out["rgb"].reshape(-1, 3, args.height, args.width)[0]
        pred = ((pred.float() + 1) / 2).clamp(0, 1).cpu().permute(1, 2, 0).numpy()
        gt = imgs[hold].transpose(1, 2, 0)

        # Name by the SOURCE frame, not the window counter: compare_methods.py pairs
        # files by sorted order, and different strides hold out different frames, so
        # positional matching would silently compare mismatched frames.
        stem = paths[hold].stem
        Image.fromarray((pred * 255).astype(np.uint8)).save(
            os.path.join(args.out, f"pred_{idx[hold]:06d}_{stem}.png"))
        Image.fromarray((gt * 255).astype(np.uint8)).save(
            os.path.join(args.out, f"gt_{idx[hold]:06d}_{stem}.png"))
        n += 1
        if w % 10 == 0:
            p = float(-10 * np.log10(((pred - gt) ** 2).mean() + 1e-12))
            print(f"  window {w:4d}/{len(starts)}  held-out frame {idx[hold]:5d}  "
                  f"psnr {p:.2f}", flush=True)

    if args.poses_only:
        np.savez_compressed(args.poses_npz, _grid=grid, _starts=starts_arr, **saved)
        print(f"wrote {len(saved)} windows of cameras to {args.poses_npz}")
        print("⚠️ this cache is tied to --frames/--stride/--window_step; "
              "rebuild it if any of those change")
        return

    print(f"wrote {n} pred/gt pairs to {args.out}")
    print("held-out source frame indices:",
          [s + hold * args.stride for s in starts][:20],
          "..." if len(starts) > 20 else "")


if __name__ == "__main__":
    main()
