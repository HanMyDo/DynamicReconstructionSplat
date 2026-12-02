#!/usr/bin/env python3
"""Qualitative baseline figures, with the shown frame CHOSEN BY MEASURED MARGIN.

WHY THIS EXISTS. Picking a comparison frame by eye picks the frame that flatters
whoever picks it. This ranks every paired frame by (our PSNR - baseline PSNR) and
shows the one the measurement chose, printing the margin and the frame id in the
panel so a reader can look it up. `--rank worst` shows the other tail, which is
what the limitations chapter needs.

⚠️ THE COMPOSITE TRAP. `tools/build_movies_comparison.py` writes `ours/<frame>.png`
as a SIDE-BY-SIDE [GT | ours], twice the render width, while `gt/` and the baseline
dir hold single images. Scoring that composite against the GT reads about 4 dB low
and inverts every sign -- it briefly looked as though we lost to NeoVerse on all
four sequences. This module always takes the right half; see `_ours_half`.

⚠️ The three horizons are NOT interchangeable: the mean margin over NeoVerse runs
+0.49 / +1.30 / +1.72 dB at 8.3 / 12.4 / 16.5 s, so a figure from the 16.5 s rung
is the best case and its caption has to say so. `--mode horizons` draws the rungs
side by side for exactly that reason.

USAGE
  python tools/make_baseline_figure.py --tag lad16 --baseline neoverse
  python tools/make_baseline_figure.py --tag lad16 --baseline neoverse --rank worst
  python tools/make_baseline_figure.py --mode horizons --sequence tum_xyz
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SEQS = ["crowd", "removing", "tum_xyz", "tum_halfsphere"]
NICE = {"crowd": "Bonn crowd", "removing": "Bonn removing box",
        "tum_xyz": "TUM walking xyz", "tum_halfsphere": "TUM walking halfsphere"}
# span = (nf - 1) * stride / 30 fps at nf32. Derived from the tag's trailing digits
# so a new tag prefix (fx16, pair16, ...) does not silently caption itself "?".
def _stride(tag):
    """The rung's stride, from the tag's digits.

    ⚠️ This used to be `tag.replace("lad", "")`, which silently produced "fx16" as a
    stride the moment the ladder was re-run under a different prefix -- the cmp
    directory then never matched and every sequence printed "skip". Derive it the same
    way _span does, so a new prefix cannot break the lookup.
    """
    return "".join(c for c in tag if c.isdigit())


def _span(tag, nf=32):
    d = _stride(tag)
    return f"{(nf - 1) * int(d) / 30:.1f} s" if d else "?"
PRETTY = {"neoverse": "NeoVerse", "movies": "MoVieS"}
INK, SUB, BG = (245, 245, 245), (255, 214, 102), (17, 17, 17)


def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def _ours_half(path):
    """Right half of the [GT | ours] composite. See the composite trap above."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    return im.crop((w // 2, 0, w, h))


def rank(pair_dir):
    """Every paired frame, best margin first: (margin, name, ours_psnr, base_psnr)."""
    rows = []
    for f in sorted(glob.glob(os.path.join(pair_dir, "gt", "*.png"))):
        n = os.path.basename(f)
        o_p, c_p = os.path.join(pair_dir, "ours", n), os.path.join(pair_dir, "movies", n)
        if not (os.path.exists(o_p) and os.path.exists(c_p)):
            continue
        gt = Image.open(f).convert("RGB")
        size, g = gt.size, np.array(gt)
        o = np.array(_ours_half(o_p).resize(size, Image.BICUBIC))
        c = np.array(Image.open(c_p).convert("RGB").resize(size, Image.BICUBIC))
        po, pc = _psnr(g, o), _psnr(g, c)
        rows.append((po - pc, n, po, pc))
    rows.sort(reverse=True)
    return rows


def _panel(im, title, note, height, fnt, fnt_s):
    im = im.resize((int(im.width * height / im.height), height), Image.BICUBIC)
    bar = 44
    out = Image.new("RGB", (im.width, height + bar), BG)
    out.paste(im, (0, bar))
    d = ImageDraw.Draw(out)
    d.text((8, 5), title, fill=INK, font=fnt)
    if note:
        d.text((8, 25), note, fill=SUB, font=fnt_s)
    return out


def build(cells, out_path, height=270, gap=6):
    """cells: list of rows; each row is a list of (PIL image, title, note)."""
    fnt, fnt_s = _font(15), _font(13)
    rows = [[_panel(im, t, n, height, fnt, fnt_s) for im, t, n in row] for row in cells]
    w = max(sum(p.width for p in r) + gap * (len(r) - 1) for r in rows)
    h = sum(r[0].height for r in rows) + gap * (len(rows) - 1)
    out = Image.new("RGB", (w, h), BG)
    y = 0
    for r in rows:
        x = 0
        for p in r:
            out.paste(p, (x, y))
            x += p.width + gap
        y += r[0].height + gap
    out.save(out_path)
    return out.size


def mode_sequences(args):
    """One row per sequence: GT | ours | baseline, at a single horizon."""
    base = PRETTY.get(args.baseline, args.baseline)
    stride = _stride(args.tag)
    cells, lines = [], []
    for seq in args.sequences:
        d = os.path.join(args.root, f"cmp_{args.tag}", f"{seq}_{args.baseline}_s{stride}")
        if not os.path.isdir(d):
            print(f"  skip {seq}: no {d}")
            continue
        rows = rank(d)
        if not rows:
            continue
        m, n, po, pc = rows[0] if args.rank == "best" else rows[-1]
        cells.append([
            (Image.open(os.path.join(d, "gt", n)).convert("RGB"),
             f"{NICE[seq]}  -  ground truth", f"frame {n[:-4]}   span {_span(args.tag)}"),
            (_ours_half(os.path.join(d, "ours", n)), "Ours", f"{po:.1f} dB   ({m:+.1f} vs {base})"),
            (Image.open(os.path.join(d, "movies", n)).convert("RGB"), base, f"{pc:.1f} dB"),
        ])
        win = sum(1 for r in rows if r[0] > 0)
        lines.append(f"  {seq:16s} {args.rank} frame {n[:-4]}  margin {m:+.2f} dB   "
                     f"(sequence mean {np.mean([r[0] for r in rows]):+.2f}, ours wins {win}/{len(rows)})")
    if not cells:
        raise SystemExit("no sequences found")
    out = args.out or f"fig_baseline_{args.tag}_{args.baseline}_{args.rank}.png"
    print("\n".join(lines))
    print(f"  -> {out} {build(cells, out, args.height)}")


def mode_horizons(args):
    """One row per horizon for a single sequence: shows the margin GROWING."""
    base = PRETTY.get(args.baseline, args.baseline)
    cells, lines = [], []
    for tag in args.tags:
        stride = _stride(tag)
        d = os.path.join(args.root, f"cmp_{tag}", f"{args.sequence}_{args.baseline}_s{stride}")
        if not os.path.isdir(d):
            print(f"  skip {tag}: no {d}")
            continue
        rows = rank(d)
        if not rows:
            continue
        m, n, po, pc = rows[0] if args.rank == "best" else rows[-1]
        mean = np.mean([r[0] for r in rows])
        cells.append([
            (Image.open(os.path.join(d, "gt", n)).convert("RGB"),
             f"{_span(tag)}  -  ground truth", f"frame {n[:-4]}"),
            (_ours_half(os.path.join(d, "ours", n)), "Ours", f"{po:.1f} dB   (mean {mean:+.2f} over {len(rows)} frames)"),
            (Image.open(os.path.join(d, "movies", n)).convert("RGB"), base, f"{pc:.1f} dB"),
        ])
        lines.append(f"  {tag:6s} frame {n[:-4]}  margin {m:+.2f} dB   sequence mean {mean:+.2f}")
    if not cells:
        raise SystemExit("no horizons found")
    out = args.out or f"fig_horizons_{args.sequence}_{args.baseline}.png"
    print("\n".join(lines))
    print(f"  -> {out} {build(cells, out, args.height)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="repo root holding cmp_<tag>/")
    ap.add_argument("--mode", choices=["sequences", "horizons"], default="sequences")
    ap.add_argument("--tag", default="fx16", help="sequences mode: cmp_<tag>")
    ap.add_argument("--tags", nargs="+", default=["fx4", "fx8", "fx12", "fx16"],
                    help="horizons mode: the rungs, shortest first")
    ap.add_argument("--sequence", default="tum_xyz", help="horizons mode: which sequence")
    ap.add_argument("--sequences", nargs="+", default=SEQS)
    ap.add_argument("--baseline", default="neoverse", choices=["neoverse", "movies"])
    ap.add_argument("--rank", default="best", choices=["best", "worst"],
                    help="'worst' = our weakest frame, for the limitations chapter")
    ap.add_argument("--height", type=int, default=270)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    (mode_sequences if args.mode == "sequences" else mode_horizons)(args)


if __name__ == "__main__":
    main()
