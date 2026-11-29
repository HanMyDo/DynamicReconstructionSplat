#!/usr/bin/env python3
"""Which `--batch_phase` puts our held-out views on a baseline's frame grid?

THE PROBLEM. `VideoFrameDataset` drops every frame whose timestamp has no GT pose
within max_dt, so our window index counts SURVIVING frames while MoVieS/NeoVerse
count raw ones. Our held-out view of window b is raw frame

    assoc2raw[b + (num_frames // 2) * frame_stride]

and a baseline's is `w + (num_frames // 2) * frame_stride` for w = 0, window_step,
2*window_step, ... Both sides then subsample windows by 5, so the two grids are
offset by the number of dropped frames and can intersect in NOTHING -- measured:
`paired 0 frames` after the off-by-N was corrected, because every one of our frames
sat 2-3 away from every one of theirs. `--batch_phase` shifts which residue class
our run processes and costs nothing.

⚠️ This does NOT change which frames are held out for US: every view is held out by
`--eval_loo` regardless. It only chooses which windows get rendered to disk, i.e.
which held-out frames we can compare against a baseline at all.

USAGE
  python tools/assoc_phase.py --root ~/data/tum/rgbd_dataset_freiburg3_walking_xyz \
      --num_frames 32 --frame_stride 16
  # ...or score against the baseline's ACTUAL rendered frames:
  python tools/assoc_phase.py --root ... --num_frames 32 --frame_stride 16 \
      --movies_dir ~/NeoVerse/out/nf32_tum_xyz_s16
"""
import argparse
import glob
import os
import re
import sys


def assoc_to_raw(root, max_dt=0.02):
    """Position in the pose-filtered frame list -> position in the raw rgb/ listing."""
    rgb_txt = os.path.join(root, "rgb.txt")
    gt_txt = os.path.join(root, "groundtruth.txt")
    rgb_dir = os.path.join(root, "rgb")
    raw = sorted(n for n in os.listdir(rgb_dir)
                 if os.path.splitext(n)[1].lower() in (".png", ".jpg", ".jpeg"))
    if not (os.path.exists(rgb_txt) and os.path.exists(gt_txt)):
        return list(range(len(raw))), len(raw)
    # FROM THE LEAF MIRROR, never from train_temporal_gaussian_head: that module pulls
    # AnySplat -> Encoder -> jaxtyping -> torch, and this code has to run in whatever
    # shell is at hand (assoc_phase.py runs at SUBMIT time -- on Nov 29 a base-env
    # shell turned that ImportError into twelve rows of "NO pairable phase" and
    # submitted nothing). tests/test_tum_assoc_no_drift.py keeps the mirror identical
    # to the training module's copy, so this is the same definition, not a re-derivation.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tum_assoc import (parse_tum_rgb_index, parse_tum_groundtruth,
                           associate_poses_to_frames)
    pos = {n: i for i, n in enumerate(raw)}
    assoc = associate_poses_to_frames(parse_tum_rgb_index(rgb_txt),
                                      parse_tum_groundtruth(gt_txt), max_dt=max_dt)
    out = [pos[os.path.basename(str(fn))] for fn, pose in assoc if pose is not None]
    return out, len(raw)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="sequence dir holding rgb/, rgb.txt, groundtruth.txt")
    ap.add_argument("--num_frames", type=int, default=32)
    ap.add_argument("--frame_stride", type=int, required=True)
    ap.add_argument("--batch_stride", type=int, default=5, help="ours; must divide/equal window_step")
    ap.add_argument("--window_step", type=int, default=5, help="the baseline's --window_step")
    ap.add_argument("--max_dt", type=float, default=0.02)
    ap.add_argument("--movies_dir", default="",
                    help="optional baseline output dir; its real pred_<idx>_ frames are "
                         "used instead of the assumed grid")
    args = ap.parse_args()

    a2r, n_raw = assoc_to_raw(args.root, args.max_dt)
    n_assoc = len(a2r)
    half = (args.num_frames // 2) * args.frame_stride
    span = (args.num_frames - 1) * args.frame_stride
    n_windows = max(n_assoc - span, 0)          # valid_starts = range(0, n - span)
    print(f"{os.path.basename(args.root.rstrip('/'))}: {n_raw} raw frames, "
          f"{n_assoc} pose-associated ({n_raw - n_assoc} dropped), {n_windows} windows")

    # Where does the drift change? A phase only works over a stretch of CONSTANT drift.
    drift = [r - i for i, r in enumerate(a2r)]
    jumps = [i for i in range(1, n_assoc) if drift[i] != drift[i - 1]]
    print(f"  drift raw-minus-associated: {drift[0]} at the start, {drift[-1]} at the end; "
          f"{len(jumps)} change(s)" + (f" at associated index {jumps[:8]}" if jumps else ""))

    if args.movies_dir:
        base = sorted({int(m.group(1)) for f in glob.glob(os.path.join(args.movies_dir, "pred_*.png"))
                       for m in [re.search(r"pred_(\d{6})_", os.path.basename(f))] if m})
        src = f"{len(base)} frames actually rendered in {args.movies_dir}"
    else:
        base = list(range(half, n_raw, args.window_step))
        src = f"the assumed grid {half} + {args.window_step}k"
    base_set = set(base)
    print(f"  baseline holds out: {src}")

    rows = []
    for phase in range(args.batch_stride):
        ours = [a2r[b + half] for b in range(phase, n_windows, args.batch_stride)
                if b + half < n_assoc]
        hit = sum(1 for r in ours if r in base_set)
        rows.append((hit, phase, len(ours)))
    rows.sort(reverse=True)
    print(f"  phase | our rendered windows | of those, ON the baseline grid")
    for hit, phase, tot in sorted(rows, key=lambda r: r[1]):
        star = "  <== USE THIS" if (hit, phase, tot) == rows[0] and hit else ""
        print(f"  {phase:5d} | {tot:20d} | {hit:5d}{star}")
    best_hit, best_phase, _ = rows[0]
    if best_hit == 0:
        print("  ⛔ NO phase lands on the grid. The baseline's window_step and our "
              "batch_stride are incompatible -- rerun the baseline at window_step 1, "
              "or set --batch_stride 1 (5x our cost).")
        raise SystemExit(2)
    print(f"\n  --batch_phase {best_phase}   # {best_hit} pairable frames")


if __name__ == "__main__":
    main()
