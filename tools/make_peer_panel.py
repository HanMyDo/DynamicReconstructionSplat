#!/usr/bin/env python3
"""GT | ours | peer | peer ... contact sheets from build_movies_comparison dirs.

Every comparison directory has the same shape -- gt/ ours/ movies/ mask/ -- with
`movies/` the generic peer slot, so one tool can panel any set of peers as long
as they share held-out frames.

⚠️ They do not always share them. The lad8 ladder holds out frames at one phase
(... 133, 138, 143 ...) and the cmp8 peer protocol at another (... 139, 144 ...),
so those two groups have an EMPTY intersection and cannot go in one row. Panel
each group separately; this tool intersects whatever it is given and says so.

Frames are ranked by masked-dynamic area, highest first: a window with no mover
in it looks fine for every method and shows nothing.
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw


def load(path):
    """The image, and for a two-panel `ours/` file only its prediction half.

    compare_masked is called with --a_panels 2, so everything written under
    `ours/` is gt|pred side by side (1036x392 for a 518x392 render). Pasting it
    whole puts a second copy of the ground truth in the panel and squeezes our
    render to half width. A single 4:3 panel has aspect ~1.33 and the doubled
    one ~2.64, so anything past 2.0 is the doubled form.
    """
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if w / h > 2.0:
        im = im.crop((w // 2, 0, w, h))
    return im


def mask_area(path):
    return float((np.asarray(Image.open(path).convert("L")) > 127).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmp", nargs="+", required=True,
                    help='LABEL=path, e.g. 4DGT=cmp_4dgt/crowd2 "SS 0.27s"=cmp_ss/crowd2_g16')
    ap.add_argument("--title", default="panel")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--frames", nargs="*", help="explicit file names; default = busiest")
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    peers = []
    for spec in args.cmp:
        label, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--cmp wants LABEL=path, got {spec!r}")
        peers.append((label, path))

    shared = None
    for _, p in peers:
        names = set(os.listdir(os.path.join(p, "gt")))
        shared = names if shared is None else (shared & names)
    if not shared:
        raise SystemExit(
            "these comparison dirs share NO held-out frame -- they are different "
            "protocols (lad8 and cmp8 hold out different phases). Panel them separately.")

    base = peers[0][1]
    if args.frames:
        picked = args.frames
    else:
        picked = sorted(shared, key=lambda n: -mask_area(os.path.join(base, "mask", n)))[:args.n]

    os.makedirs(args.out_dir, exist_ok=True)
    for name in picked:
        area = mask_area(os.path.join(base, "mask", name))
        cells = [("GT", load(os.path.join(base, "gt", name))),
                 ("OURS", load(os.path.join(base, "ours", name)))]
        for label, p in peers:
            cells.append((label, load(os.path.join(p, "movies", name))))

        w, h = cells[0][1].size
        pad, hdr = 4, 20
        out = Image.new("RGB", (len(cells) * (w + pad) + pad, h + hdr + 2 * pad), (255, 255, 255))
        draw = ImageDraw.Draw(out)
        for i, (label, im) in enumerate(cells):
            x = pad + i * (w + pad)
            draw.text((x + 2, pad + 4), label, fill=(200, 0, 0))
            out.paste(im.resize((w, h)), (x, pad + hdr))
        path = os.path.join(args.out_dir,
                            f"panel_{args.title}_{os.path.splitext(name)[0]}_dyn{int(area*100):02d}.png")
        out.save(path)
        print(path)


if __name__ == "__main__":
    main()
