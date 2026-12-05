#!/usr/bin/env python3
"""GT | arm A | arm B contact sheets for a two-arm probe.

make_component_figure.py needs all five component arms. Most sequences only
ever get `van` and `ours`, so this builds the same kind of sheet from two.

Windows are ranked by `dyn_frac` (the share of the frame the mask calls
dynamic), highest first, because the cheapest way to be fooled here is to
read an empty room: a window with no mover in it scores well for both arms
and shows nothing. Pass --windows to override the pick.
"""
import argparse
import glob
import json
import os

from PIL import Image, ImageDraw


def armdir(root, arm, seq, tag):
    return os.path.join(root, f"output_probe_frozen_{arm}_{seq}_{tag}")


def half(root, arm, seq, tag, window, which):
    """One half of the saved comparison panel: 'gt' (left) or 'pred' (right)."""
    hits = glob.glob(os.path.join(armdir(root, arm, seq, tag), "images",
                                  f"b{window:04d}_*.png"))
    if not hits:
        raise SystemExit(f"no render for arm={arm} window={window} in {seq}/{tag}")
    im = Image.open(sorted(hits)[0]).convert("RGB")
    w = im.size[0] // 2
    box = (0, 0, w, im.size[1]) if which == "gt" else (w, 0, 2 * w, im.size[1])
    return im.crop(box)


def dynfrac(row):
    """Masked-dynamic share of the frame.

    The key is absent, not zero, on any view whose mask came out empty -- a
    quarter of removing_nonobstructing_box is like this, and both arms miss
    exactly the same rows, so it is the mask talking, not the run. Absent
    means nothing was called dynamic, so it sorts to the bottom.
    """
    return row.get("dyn_frac") or 0.0


def busiest_windows(root, seq, tag, arms, n, view):
    """Windows with the most masked-dynamic area, and renders in both arms."""
    rows = {}
    for arm in arms:
        p = os.path.join(armdir(root, arm, seq, tag), "per_window.json")
        rows[arm] = {r["window"]: r for r in json.load(open(p)) if r["view"] == view}
    shared = set.intersection(*(set(v) for v in rows.values()))
    have = {int(os.path.basename(f)[1:5])
            for a in arms
            for f in glob.glob(os.path.join(armdir(root, a, seq, tag),
                                            "images", "b*_*.png"))}
    cand = [k for k in shared if k in have]
    if not cand:
        raise SystemExit(f"{seq}/{tag}: no window has a saved render in every arm")
    first = arms[0]
    return sorted(cand, key=lambda k: -dynfrac(rows[first][k]))[:n], rows


def sheet(root, seq, tag, arms, window, out_dir, rows):
    cells = [("GT", half(root, arms[0], seq, tag, window, "gt"))]
    for a in arms:
        r = rows[a][window]
        cells.append((f"{a.upper()}  {r['psnr']:.1f} dB", half(root, a, seq, tag, window, "pred")))
    w, h = cells[0][1].size
    pad, hdr = 4, 20
    cols = len(cells)
    out = Image.new("RGB", (cols * (w + pad) + pad, h + hdr + 2 * pad), (255, 255, 255))
    draw = ImageDraw.Draw(out)
    for i, (label, im) in enumerate(cells):
        x = pad + i * (w + pad)
        draw.text((x + 2, pad + 4), label, fill=(200, 0, 0))
        out.paste(im, (x, pad + hdr))
    frac = dynfrac(rows[arms[0]][window])
    path = os.path.join(out_dir, f"ab_{seq}_{tag}_w{window:04d}_dyn{int(frac * 100):02d}.png")
    out.save(path)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--tag", default="cmp8")
    ap.add_argument("--arms", nargs="+", default=["van", "ours"])
    ap.add_argument("--windows", type=int, nargs="*",
                    help="explicit windows; default is the busiest by dyn_frac")
    ap.add_argument("--n", type=int, default=3, help="how many to pick automatically")
    ap.add_argument("--view", type=int, default=16,
                    help="which held-out view's per-window row to rank on")
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    picked, rows = busiest_windows(args.root, args.seq, args.tag, args.arms,
                                   args.n, args.view)
    windows = args.windows if args.windows else picked
    for wnd in windows:
        print(sheet(args.root, args.seq, args.tag, args.arms, wnd, args.out_dir, rows))


if __name__ == "__main__":
    main()
