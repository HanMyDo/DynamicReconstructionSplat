"""Line up our renders with MoVieS's on the SAME held-out frames.

compare_methods.py pairs files by position in sorted order. MoVieS renders a sparse
subset (one held-out frame per window, e.g. 32, 45, 58, ...) while our eval renders
every frame, so feeding both directories straight in would compare our frame 0
against their frame 32 and average the result into something meaningless.

This reads the frame indices out of MoVieS's filenames (which is why they are named
by source frame) and copies the matching ground-truth frame and our render into
parallel directories, so sorted order IS frame order on both sides.

PAIRING IS BY SOURCE STEM. Our eval names each panel b{batch}_v{view}_{stem}.png and
the baselines name theirs pred_{idx}_{stem}.png, so the two meet on the stem and no
index arithmetic is involved. Renders made before that change carry no stem and fall
back to --ours_offset / --assoc_root, which is where the off-by-N below came from.
"""
import argparse, glob, os, re, shutil


def _assoc_to_raw(root):
    """Position in the pose-filtered frame list -> position in the raw rgb/ listing.

    Rebuilt with the SAME helpers VideoFrameDataset uses, so the two lists cannot
    drift apart silently. Returns None if the sequence has no rgb.txt/groundtruth.txt,
    in which case the dataset also falls back to the plain sorted listing and the
    identity mapping is already correct.
    """
    rgb_txt = os.path.join(root, "rgb.txt")
    gt_txt = os.path.join(root, "groundtruth.txt")
    if not (os.path.exists(rgb_txt) and os.path.exists(gt_txt)):
        print(f"[assoc] {root} has no rgb.txt/groundtruth.txt -- identity mapping")
        return None
    import sys
    # FROM THE LEAF MIRROR, never from train_temporal_gaussian_head: that module pulls
    # AnySplat -> Encoder -> jaxtyping -> torch, and this code has to run in whatever
    # shell is at hand (assoc_phase.py runs at SUBMIT time -- on Nov 29 a base-env
    # shell turned that ImportError into twelve rows of "NO pairable phase" and
    # submitted nothing). tests/test_tum_assoc_no_drift.py keeps the mirror identical
    # to the training module's copy, so this is the same definition, not a re-derivation.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tum_assoc import (parse_tum_rgb_index, parse_tum_groundtruth,
                           associate_poses_to_frames)
    raw = sorted(n for n in os.listdir(os.path.join(root, "rgb"))
                 if os.path.splitext(n)[1].lower() in (".png", ".jpg", ".jpeg"))
    pos = {n: i for i, n in enumerate(raw)}
    assoc = associate_poses_to_frames(parse_tum_rgb_index(rgb_txt),
                                      parse_tum_groundtruth(gt_txt))
    out = []
    for filename, pose in assoc:
        if pose is None:
            continue
        name = os.path.basename(str(filename))
        if name not in pos:
            raise SystemExit(f"[assoc] {name} is in rgb.txt but not in {root}/rgb")
        out.append(pos[name])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--movies_dir", required=True, help="dir of MoVieS pred_<idx>_<stem>.png")
    ap.add_argument("--ours_images", required=True, help="our eval's images/ (GT|pred panels)")
    ap.add_argument("--bonn_rgb", required=True, help="the sequence's rgb/ directory")
    ap.add_argument("--assoc_root", default="",
                    help="<data_dir>/<dataset_name>, the sequence folder holding rgb/, "
                         "rgb.txt and groundtruth.txt. Maps our batch index through the "
                         "SAME pose-association VideoFrameDataset applies, which drops "
                         "frames with no GT pose within max_dt. Without it our renders "
                         "are paired 1-3 frames early and score 0.6-2.3 dB low.")
    ap.add_argument("--ours_offset", type=int, default=0,
                    help="source frame rendered by our k-th image = k + this. 0 for "
                         "--image_views 0 (view 0 of batch k IS frame k). For a MATCHED "
                         "leave-one-out comparison our eval must hold out the MIDDLE view, "
                         "--image_views 8 with --num_frames 16, because MoVieS holds out "
                         "frames//2 and interpolates from BOTH sides while view 0 would make "
                         "us extrapolate from one side. Then view 8 of batch k is frame "
                         "k + 8*stride, so pass --ours_offset $((8 * stride)).")
    ap.add_argument("--mask_dir", default=None,
                    help="optional <maskdir>/<seq>/masks, copied alongside so the "
                         "dynamic/static split can be scored. Using OUR masks for BOTH "
                         "methods is fair: the mask picks the evaluation region, it is "
                         "not an input, and MoVieS never sees it.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    preds = sorted(glob.glob(os.path.join(args.movies_dir, "pred_*.png")))
    if args.assoc_root and not os.path.isdir(args.assoc_root):
        raise SystemExit(f"--assoc_root {args.assoc_root} is not a directory")
    idxs = []
    for p in preds:
        m = re.search(r"pred_(\d{6})_(.+)\.png$", os.path.basename(p))
        if m:
            idxs.append((int(m.group(1)), p, m.group(2)))
    if not idxs:
        raise SystemExit("no pred_<6 digits>_<stem>.png found -- is this an older run?")
    idxs.sort()

    ours_paths = sorted(glob.glob(os.path.join(args.ours_images, "*.png")))
    # Map SOURCE FRAME -> our render by parsing the batch index out of the filename
    # (b{batch:04d}_v{view:02d}.png) rather than indexing positionally. Positional
    # indexing assumes our k-th image is window k, which is false whenever
    # --batch_stride > 1 (saved windows are 0, N, 2N, ...) or --image_batch_start > 0,
    # and it fails SILENTLY by comparing mismatched frames. With the index parsed,
    # --ours_offset is purely the view offset (8 * stride for --image_views 8).
    # ⚠️ THE POSE-ASSOCIATION OFF-BY-N. `b{batch}` counts windows over
    # VideoFrameDataset.window_frames, which DROPS every frame whose timestamp has
    # no GT pose within max_dt ("Associated 926/928 frames with GT poses"). The raw
    # rgb/ listing keeps them, so a batch index is NOT a raw frame index: it runs
    # behind by the number of frames dropped at or before it.
    #
    # Measured at nf32 over the paired range: crowd +1, removing +1, tum_xyz +2,
    # tum_halfsphere +3. We were scoring our render of frame N against the GT of
    # frame N-d, worth 0.6-2.3 dB AGAINST us. The baselines are immune: they are
    # named pred_<idx>_<stem> and pair by stem.
    # ⚠️ The drop count is NOT the offset -- crowd drops 2 frames but the second is
    # at associated index 609, beyond every paired frame, so its drift is 1. Only a
    # position-wise mapping is right; tools/assoc_phase.py prints where it changes.
    #
    # --assoc_root rebuilds that filtered list and maps through it, so the fix needs
    # no re-rendering. Without it the old positional behaviour stands, and says so.
    # ---- PREFERRED PATH: pair by SOURCE STEM, no arithmetic at all -----------
    # eval_gaussian_head.py writes b{batch}_v{view}_{stem}.png, the stem being the rgb
    # filename our render actually reconstructs. The baselines are pred_{idx}_{stem}.png.
    # Matching stem to stem needs neither --ours_offset nor the association, and it
    # CANNOT be silently wrong: a disagreement shows up as a low pair count, not as a
    # shifted GT. Renders made before that change carry no stem and take the old path.
    ours_by_stem = {}
    for q in ours_paths:
        m = re.search(r"b\d+_v\d+_(.+)\.png$", os.path.basename(q))
        if m:
            ours_by_stem[m.group(1)] = q
    assoc2raw = _assoc_to_raw(args.assoc_root) if (args.assoc_root and not ours_by_stem) else None
    if assoc2raw is not None:
        print(f"[assoc] {len(assoc2raw)} pose-associated frames; "
              f"first-frame drift {assoc2raw[0]}, last {assoc2raw[-1] - (len(assoc2raw) - 1)}")
    ours_by_frame, ours = {}, ours_paths
    if ours_by_stem:
        print(f"[stem] {len(ours_by_stem)} of our renders carry source stems -- pairing "
              f"by stem; --ours_offset {args.ours_offset} and --assoc_root are IGNORED")
    else:
        for q in ours_paths:
            m = re.search(r"b(\d+)_v", os.path.basename(q))
            if not m:
                continue
            a = int(m.group(1)) + args.ours_offset      # index into the ASSOCIATED list
            if assoc2raw is None:
                ours_by_frame[a] = q
            elif a < len(assoc2raw):
                ours_by_frame[assoc2raw[a]] = q         # -> index into raw rgb/
        if ours_by_frame:
            print(f"indexed {len(ours_by_frame)} of our renders by frame "
                  f"({min(ours_by_frame)}..{max(ours_by_frame)})")
        else:
            print("WARNING: no b####_v## filenames -- falling back to positional indexing")
    rgb = sorted(glob.glob(os.path.join(args.bonn_rgb, "*.png")))
    masks = sorted(glob.glob(os.path.join(args.mask_dir, "*.png"))) if args.mask_dir else []
    # On the stem path the GT and the mask are looked up by stem too, so a baseline
    # whose index numbering ever disagreed with the sorted listing cannot drag the GT
    # out of step with it.
    rgb_by_stem = {os.path.splitext(os.path.basename(f))[0]: f for f in rgb}
    mask_by_stem = {os.path.splitext(os.path.basename(f))[0]: f for f in masks}
    for d in ("gt", "ours", "movies") + (("mask",) if masks else ()):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)

    n, skipped = 0, []
    for i, p, stem in idxs:
        if ours_by_stem:
            src = ours_by_stem.get(stem)
            gt_src = rgb_by_stem.get(stem)
            if src is None or gt_src is None:
                skipped.append(i); continue
            mask_src = mask_by_stem.get(stem)
        elif ours_by_frame:
            src = ours_by_frame.get(i)
            if src is None or i >= len(rgb):
                skipped.append(i); continue
            gt_src = rgb[i]
            mask_src = masks[i] if masks and i < len(masks) else None
        else:
            j = i - args.ours_offset      # index INTO ours/ of the render of frame i
            if j < 0 or j >= len(ours) or i >= len(rgb):
                skipped.append(i); continue
            src = ours[j]
            gt_src = rgb[i]
            mask_src = masks[i] if masks and i < len(masks) else None
        shutil.copyfile(gt_src, os.path.join(args.out, "gt",   f"{i:06d}.png"))
        shutil.copyfile(src,    os.path.join(args.out, "ours", f"{i:06d}.png"))
        shutil.copyfile(p,      os.path.join(args.out, "movies", f"{i:06d}.png"))
        if masks and mask_src is not None:
            shutil.copyfile(mask_src, os.path.join(args.out, "mask", f"{i:06d}.png"))
        n += 1
    print(f"paired {n} frames{' BY STEM' if ours_by_stem else ''}: "
          f"{[i for i, _, _ in idxs[:8]]}{' ...' if len(idxs) > 8 else ''}")
    if ours_by_stem and n == 0:
        print("⛔ 0 frames paired BY STEM. Our renders and the baseline cover disjoint "
              "frames -- most likely a --batch_phase that puts our held-out views off "
              "the baseline's grid. Run tools/assoc_phase.py for the right phase.")
    if skipped:
        print(f"SKIPPED {len(skipped)} frames past the end of ours/rgb: {skipped[:8]}")
    print(f"\nnow:\n  python compare_methods.py --gt_dir {args.out}/gt \\\n"
          f"    --a {args.out}/ours --a_panels 2 --a_label ours \\\n"
          f"    --b {args.out}/movies --b_label MoVieS \\\n"
          f"    --out cmp_movies")


if __name__ == "__main__":
    main()
