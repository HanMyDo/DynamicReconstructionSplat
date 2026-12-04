"""Turn a StreamSplat render video into stem-named pred/gt pairs, anchors EXCLUDED.

Puts StreamSplat on the same footing as the MoVieS, NeoVerse and 4DGT runners:
`pred_<idx>_<stem>.png` + `gt_<idx>_<stem>.png`, so `build_movies_comparison.py`
pairs it with our renders BY STEM and `compare_masked.py` scores both sides with
our metric code under our masks.

WHY THIS REPLACES eval_streamsplat.py. That script scored every rendered frame,
including the ANCHORS -- the two frames StreamSplat was given as input. Scoring a
method on its own inputs is self-reprojection and flatters it. It also paired by
position, which is the bug that silently compared mismatched frames against MoVieS.

THEIR PROTOCOL. With `--frame_gap G`, StreamSplat takes every Gth frame as an
anchor, reconstructs from each consecutive PAIR, and renders the G+1 frames
spanning it; the shared endpoint of consecutive pairs is skipped. So **rendered
frame k is source frame k**, and the frames strictly between anchors were never
seen. Verified on balloon (439 source frames): G=60 gives 61 + 6*60 = 421 rendered,
G=12 gives 13 + 31*12 = 385, G=3 gives 4 + 143*3 = 433 -- all exact.

⇒ **source index % G == 0 is an anchor and is dropped here.** Everything kept is
genuinely held out for StreamSplat.

⚠️ THE TEMPORAL BASELINE IS G/2, NOT G. A held-out frame sits at most G/2 from an
anchor, so G=16 puts its nearest input 8 frames away -- the same distance as ours
at `--frame_stride 8`, whose nearest source frame is also 8 away. That is the
matched quantity to hold fixed, not the window span: we are given 31 further
frames as well, they are given exactly 2. State the input counts; the other
runners are unmatched on count too (MoVieS 12, NeoVerse 15, 4DGT 32).

⚠️ ASPECT. StreamSplat renders 512x288 from 4:3 source. Checked against balloon
frame 0: it SQUASHES, it does not crop -- same field of view, vertically
compressed. So resizing GT to the render size (what this does, never the reverse)
compares like with like. Our own renders take one extra resample on the way in,
which is a small handicap to us, not to them.

⛔ `--resume checkpoints/streamsplat.safetensors` IS MANDATORY when producing the
video. `resume` defaults to None and `load_model_weights` ends in
`load_state_dict(..., strict=False)`, so without it the model runs RANDOMLY
INITIALISED and emits smooth pastel noise with no error at all.

Usage:
    python tools/streamsplat_bonn_loo.py \
        --video ~/data/streamsplat/crowd_out_gap16/render_video_0.mp4 \
        --seq_dir ~/data/bonn/rgbd_bonn_dataset/rgbd_bonn_crowd \
        --frame_gap 16 --out ~/data/streamsplat/loo_crowd_g16 \
        --match_images output_probe_frozen_ours_crowd_cmp8/images
"""
import argparse
import os
from glob import glob
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="StreamSplat render_video_N.mp4")
    ap.add_argument("--seq_dir", required=True, help="sequence dir containing rgb/")
    ap.add_argument("--frame_gap", type=int, required=True,
                    help="the G the video was rendered with; anchors are k %% G == 0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--offset", type=int, default=0,
                    help="source index of rendered frame 0 (0 for frame_gap runs)")
    ap.add_argument("--match_images", default="",
                    help="our eval's images/ dir; keep only the stems it holds out, so "
                         "both sides score exactly the same frames")
    args = ap.parse_args()

    rgb = sorted(Path(args.seq_dir).glob("rgb/*.png"))
    if not rgb:
        raise SystemExit(f"no PNGs under {args.seq_dir}/rgb")

    want = None
    if args.match_images:
        want = {f.stem.split("_")[-1] for f in Path(args.match_images).glob("*.png")}
        print(f"--match_images: {len(want)} stems to keep")

    # ⚠️ splat_inference.py does NOT overwrite: a second run into the same
    # --output_dir writes render_video_1.mp4 and leaves _0 in place. Extracting the
    # stale one silently scores the previous run; that cost a round here on Dec 4,
    # when _0 was a no-weights noise render and _1 was the real one.
    sibs = sorted(glob(os.path.join(os.path.dirname(args.video), "render_video_*.mp4")))
    if len(sibs) > 1:
        newest = max(sibs, key=os.path.getmtime)
        print(f"⚠️ {len(sibs)} render videos in this dir; newest is "
              f"{os.path.basename(newest)}, you passed {os.path.basename(args.video)}")
        if os.path.abspath(newest) != os.path.abspath(args.video):
            raise SystemExit("pass the newest explicitly, or delete the stale ones")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    os.makedirs(args.out, exist_ok=True)

    k = n = n_anchor = n_unwanted = 0
    scores = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gi = args.offset + k
        k += 1
        if gi >= len(rgb):
            print(f"  ran out of source frames at rendered frame {k - 1}")
            break
        if gi % args.frame_gap == 0:          # an anchor: it was an INPUT
            n_anchor += 1
            continue
        stem = rgb[gi].stem
        if want is not None and stem not in want:
            n_unwanted += 1
            continue

        gt = cv2.imread(str(rgb[gi]))
        # GT down to the render, never the reverse: upsampling the render would
        # invent detail it never produced and inflate its score.
        if gt.shape[:2] != frame.shape[:2]:
            gt = cv2.resize(gt, (frame.shape[1], frame.shape[0]),
                            interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(args.out, f"pred_{gi:06d}_{stem}.png"), frame)
        cv2.imwrite(os.path.join(args.out, f"gt_{gi:06d}_{stem}.png"), gt)
        mse = float(np.mean((frame.astype(np.float64) / 255
                             - gt.astype(np.float64) / 255) ** 2))
        scores.append(99.0 if mse <= 1e-12 else float(10 * np.log10(1.0 / mse)))
        n += 1
    cap.release()

    print(f"{k} rendered frames -> {n} written "
          f"({n_anchor} anchors dropped, {n_unwanted} outside --match_images)")
    if not n:
        raise SystemExit("nothing written: check --frame_gap, --offset and --match_images")
    s = np.array(scores)
    print(f"  held-out psnr  mean {s.mean():.2f}  median {np.median(s):.2f}  "
          f"min {s.min():.2f}  max {s.max():.2f}   (at the render's own resolution)")
    print(f"wrote to {args.out}")


if __name__ == "__main__":
    main()
