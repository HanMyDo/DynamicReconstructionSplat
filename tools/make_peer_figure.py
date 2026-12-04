"""One figure per sequence: ground truth, ours, and every peer, on the same frames.

WHY ONE TOOL. The peers are scored in separate comparison trees (`cmp_4dgt/<key>`,
`cmp_ss/<key>_g<G>`), each built against the same held-out stems but written at
different times. Assembling the figure from those trees means the panels are the
EXACT images that produced the numbers, rather than re-renders that might not match.

FRAME CHOICE: ranked by dynamic mask area, descending, over frames present in every
tree. ⚠️ NOT by margin -- margin-ranked crowd frames are empty rooms, which is how a
"best dynamic frame" figure once ended up showing furniture.

⚠️ Panels are resized to the ground truth's size for display only. The methods render
at different resolutions (ours 392x518, 4DGT 336x448, StreamSplat 512x288, the last
SQUASHED from 4:3 rather than cropped) and the scoring already handled that by
resizing DOWN to the smaller of each pair. Do not read sharpness differences between
columns as resolution differences without checking the native sizes.

USAGE
  python tools/make_peer_figure.py --key crowd --out-dir figs_peers
  python tools/make_peer_figure.py --key crowd --frames 000314 000319 --out-dir figs_peers
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image, ImageDraw


def half(path):
    """Right half of a GT|pred panel, which is how our eval writes renders."""
    im = Image.open(path).convert("RGB")
    w = im.size[0] // 2
    return im.crop((w, 0, 2 * w, im.size[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--key", required=True, help="crowd | removing | tum_xyz | tum_halfsphere")
    ap.add_argument("--gaps", type=int, nargs="*", default=[16, 128],
                    help="which StreamSplat rungs to show")
    ap.add_argument("--frames", nargs="*", default=None,
                    help="explicit frame names like 000314; default picks by mask area")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    base = os.path.join(args.root, "cmp_4dgt", args.key)
    if not os.path.isdir(base):
        raise SystemExit(f"no {base}: run chain_4dgt.sh for {args.key} first")

    cols = [("GT", os.path.join(base, "gt")), ("OURS", os.path.join(base, "ours")),
            ("4DGT", os.path.join(base, "movies"))]
    for g in args.gaps:
        d = os.path.join(args.root, "cmp_ss", f"{args.key}_g{g}", "movies")
        if os.path.isdir(d):
            cols.append((f"StreamSplat G={g} ({g/60:.2f}s)", d))
        else:
            print(f"  (skipping StreamSplat G={g}: no {d})")

    names = set(os.path.basename(p) for p in glob.glob(cols[0][1] + "/*.png"))
    for _lab, d in cols[1:]:
        names &= set(os.path.basename(p) for p in glob.glob(d + "/*.png"))
    if not names:
        raise SystemExit("no frame is present in every tree")

    if args.frames:
        picks = [f if f.endswith(".png") else f + ".png" for f in args.frames]
        missing = [p for p in picks if p not in names]
        if missing:
            raise SystemExit(f"not present in every tree: {missing}")
    else:
        mdir = os.path.join(base, "mask")
        area = []
        for n in sorted(names):
            m = np.asarray(Image.open(os.path.join(mdir, n)).convert("L"))
            area.append((float((m > 127).mean()), n))
        area.sort(reverse=True)
        picks = [n for _a, n in area[: args.n]]
        print("by mask area: " + ", ".join(f"{n} {a:.3f}" for a, n in area[: args.n]))

    os.makedirs(args.out_dir, exist_ok=True)
    for n in picks:
        gt = Image.open(os.path.join(cols[0][1], n)).convert("RGB")
        W, H = gt.size
        sheet = Image.new("RGB", (W * len(cols), H + 18), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (lab, d) in enumerate(cols):
            p = os.path.join(d, n)
            im = half(p) if lab == "OURS" else Image.open(p).convert("RGB")
            sheet.paste(im.resize((W, H)), (i * W, 18))
            draw.text((i * W + 4, 4), lab, fill="red")
        out = os.path.join(args.out_dir, f"peers_{args.key}_{n}")
        sheet.save(out)
        print("wrote", out)


if __name__ == "__main__":
    main()
