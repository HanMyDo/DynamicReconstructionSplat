#!/usr/bin/env python3
"""The five-arm component figure: GT, then each arm's prediction, at native size.

WHY THIS EXISTS. The component ablation (`chain_ablation.sh COMPONENTS=1`) scores
five arms -- van / pfd / trk / gate / ours -- on an identical window grid, and the
metric table alone cannot say WHY an arm wins. Each arm fails in a visually distinct
way, and the failure modes are the actual finding:

  van   the mover is reconstructed as static geometry at 32 per-frame positions,
        so it SMEARS across the background and no person is present anywhere;
  pfd   the mover is deleted, which leaves a WHITE HOLE -- and on crowd the hole
        lands on a static chair, i.e. it is deleting a mask false positive;
  trk   the mover is relocated but to the wrong place: a dark vertical STREAK;
  gate  the background is clean but the mover is faint or missing;
  ours  the only arm that renders a recognisable person.

⚠️ FRAME CHOICE IS NOT NEUTRAL. Ranking crowd windows by margin gives EMPTY ROOMS
(see the memory note on this trap). This script ranks instead by `ours` minus `pfd`:
pfd is the arm that deletes dynamic content, so a large gap is direct evidence that
the window's score is dominated by a mover -- or, on crowd, by a false positive that
pfd deletes. Either way the frame shows the mechanism rather than an empty room.

⚠️ EACH SAVED PNG IS TWO PANELS. eval_gaussian_head.py writes `[gt_frame, pred_frame]`
concatenated on the width axis, so the left half is GROUND TRUTH and the right half
is the prediction. Rendering the file as-is puts five copies of the GT in the sheet
and halves the usable resolution; this script splits it and keeps one GT.

USAGE
  python tools/make_component_figure.py --seq crowd --tag cmp8 --out-dir /tmp
  python tools/make_component_figure.py --seq rgbd_dataset_freiburg3_walking_xyz \
      --windows 35 10 --out-dir /tmp
"""
import argparse
import glob
import json
import os

from PIL import Image, ImageDraw

ARMS = ["van", "pfd", "trk", "gate", "ours"]


def armdir(root, arm, seq, tag):
    return os.path.join(root, f"output_probe_frozen_{arm}_{seq}_{tag}")


def half(root, arm, seq, tag, window, which):
    """One half of the saved comparison panel: 'gt' (left) or 'pred' (right)."""
    hits = glob.glob(os.path.join(armdir(root, arm, seq, tag), "images", f"b{window:04d}_*.png"))
    if not hits:
        raise SystemExit(f"no render for arm={arm} window={window} in {seq}/{tag}")
    im = Image.open(sorted(hits)[0]).convert("RGB")
    w = im.size[0] // 2
    return im.crop((0, 0, w, im.size[1])) if which == "gt" else im.crop((w, 0, 2 * w, im.size[1]))


def mover_windows(root, seq, tag, n):
    """Windows whose score is dominated by dynamic content -- see the header."""
    def views(arm):
        p = os.path.join(armdir(root, arm, seq, tag), "per_window.json")
        return {r["window"]: r for r in json.load(open(p)) if r["view"] == 16}
    a, b = views("ours"), views("pfd")
    shared = [k for k in a if k in b]
    return sorted(shared, key=lambda k: b[k]["psnr"] - a[k]["psnr"])[:n]


def sheet(root, seq, tag, window, out_dir, cols=3):
    cells = [("GT", half(root, "van", seq, tag, window, "gt"))]
    cells += [(a.upper(), half(root, a, seq, tag, window, "pred")) for a in ARMS]
    w, h = cells[0][1].size
    pad, hdr = 4, 20
    rows = (len(cells) + cols - 1) // cols
    out = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + hdr + pad) + pad), (255, 255, 255))
    draw = ImageDraw.Draw(out)
    for i, (label, im) in enumerate(cells):
        r, c = divmod(i, cols)
        x, y = pad + c * (w + pad), pad + r * (h + hdr + pad)
        draw.text((x + 2, y + 4), label, fill=(200, 0, 0))
        out.paste(im, (x, y + hdr))
    path = os.path.join(out_dir, f"components_{seq}_{tag}_w{window:04d}.png")
    out.save(path)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--tag", default="cmp8")
    ap.add_argument("--windows", type=int, nargs="*",
                    help="explicit windows; default picks the top mover-dominated ones")
    ap.add_argument("--n", type=int, default=2, help="how many to pick automatically")
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    wins = args.windows or mover_windows(args.root, args.seq, args.tag, args.n)
    for w in wins:
        print("wrote", sheet(args.root, args.seq, args.tag, w, args.out_dir))


if __name__ == "__main__":
    main()
