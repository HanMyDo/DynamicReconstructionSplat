#!/usr/bin/env python3
"""Rank held-out frames by how far ours beats a peer, for figure selection.

Reads the gt/ours/movies/mask directories build_movies_comparison writes and
scores every shared frame itself, so it needs no per-frame log.

⚠️ This selects BEST CASES. A frame chosen this way is an existence proof, not
a typical result -- the mean is in RESULTS_baselines_8seq.md and must be the
number quoted alongside any figure picked here.
"""
import argparse
import os

import numpy as np
from PIL import Image


def arr(path, size):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if w / h > 2.0:           # ours/ is a two-panel gt|pred image
        im = im.crop((w // 2, 0, w, h))
    return np.asarray(im.resize(size), dtype=np.float32) / 255.0


def psnr(a, b, m=None):
    d = (a - b) ** 2
    if m is not None:
        if m.sum() < 32:
            return None
        d = d[m]
    mse = float(d.mean())
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(1.0 / mse))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmp", required=True, help="a comparison dir with gt/ ours/ movies/ mask/")
    ap.add_argument("--label", default="peer")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--min-dyn", type=float, default=0.10,
                    help="skip frames whose mask covers less than this -- an empty "
                         "room flatters every method and shows nothing")
    ap.add_argument("--max-dyn", type=float, default=0.90,
                    help="skip frames whose mask covers nearly everything: those are "
                         "the lens-filling close-ups where all methods fail")
    args = ap.parse_args()

    size = (448, 336)
    rows = []
    names = sorted(set(os.listdir(os.path.join(args.cmp, "gt")))
                   & set(os.listdir(os.path.join(args.cmp, "ours")))
                   & set(os.listdir(os.path.join(args.cmp, "movies"))))
    for n in names:
        g = arr(os.path.join(args.cmp, "gt", n), size)
        o = arr(os.path.join(args.cmp, "ours", n), size)
        p = arr(os.path.join(args.cmp, "movies", n), size)
        mp = os.path.join(args.cmp, "mask", n)
        m = None
        if os.path.exists(mp):
            m = np.asarray(Image.open(mp).convert("L").resize(size)) > 127
        frac = float(m.mean()) if m is not None else 0.0
        if not (args.min_dyn <= frac <= args.max_dyn):
            continue
        od, pd = (psnr(g, o, m), psnr(g, p, m)) if m is not None else (None, None)
        rows.append((psnr(g, o) - psnr(g, p),
                     (od - pd) if (od is not None and pd is not None) else float("nan"),
                     frac, n))

    rows.sort(key=lambda r: -r[0])
    print(f"# {args.cmp}  vs {args.label}   ({len(rows)} frames in the dyn band)")
    for d, dd, frac, n in rows[:args.top]:
        print(f"  {n}  overall {d:+6.2f}  dynamic {dd:+6.2f}  dynfrac {frac:.2f}")


if __name__ == "__main__":
    main()
