#!/usr/bin/env python3
"""Every paired frame as GT | ours | NeoVerse | MoVieS, for picking a figure by eye.

WHY. `make_baseline_figure.py` ranks by PSNR margin, and PSNR systematically prefers our
failure mode: a soft, approximately-right surface beats a sharp, wrong one, so the
margin-ranked frames select for our blur and against the baselines' speckle. Choosing a
frame by eye is legitimate -- but it needs the whole set in front of you, and it needs the
chosen frame's place in the distribution printed next to it, or the figure silently becomes
"the frame that flattered whoever picked it" (which is how the Nov 28 render verdict was
retracted).

WHAT IT WRITES, per sequence:
  <out>/<tag>/<seq>/<frame>.jpg   GT | ours | NeoVerse | MoVieS, labelled with each PSNR
  <out>/<tag>/<seq>/index.csv     one row per frame, with the sort keys below

⭐ THE SORT KEY YOU PROBABLY WANT is `nv_edge_excess`: the baseline's mean gradient
magnitude minus the ground truth's. Large positive = the baseline invented structure that
is not there (shredded figures, speckle, duplicated people) -- which is the case where our
smoother rendering is genuinely the better picture rather than merely the better-scoring
one. `ours_edge_deficit` is the mirror: how much detail WE lost, so a candidate frame can
be checked for both at once. Neither is a quality metric; they are search keys.

⚠️ `cmp_*/ours/<frame>.png` is a [GT | ours] composite at twice the render width while the
baseline directories hold single images -- always take the right half (`_right_half`).

USAGE
  python tools/make_browse_sheets.py --tag fx16
  python tools/make_browse_sheets.py --tag fx12 --sequences crowd removing
  python tools/make_browse_sheets.py --tag fx16 --format png     # for a final figure
"""
import argparse
import csv
import glob
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

NICE = {"crowd": "Bonn crowd", "removing": "Bonn removing box", "balloon": "Bonn balloon",
        "sync2": "Bonn synchronous2", "tum_xyz": "TUM walking xyz",
        "tum_halfsphere": "TUM walking halfsphere"}
INK, SUB, BG = (242, 242, 242), (255, 206, 92), (18, 18, 18)
BAR = 40


def _stride(tag):
    return "".join(c for c in tag if c.isdigit())


def _span(tag, nf=32):
    d = _stride(tag)
    return (nf - 1) * int(d) / 30 if d else float("nan")


def _font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _right_half(path):
    im = Image.open(path).convert("RGB")
    return im.crop((im.width // 2, 0, im.width, im.height))


def _psnr(a, b):
    m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 99.0 if m == 0 else 10 * np.log10(255.0 ** 2 / m)


def _edge_energy(a):
    """Mean gradient magnitude -- a blunt proxy for how much structure an image carries."""
    g = np.asarray(Image.fromarray(a).convert("L"), dtype=np.float64)
    gy, gx = np.gradient(g)
    return float(np.mean(np.hypot(gx, gy)))


def _panel(im, title, note, fnt, fnt_s):
    out = Image.new("RGB", (im.width, im.height + BAR), BG)
    out.paste(im, (0, BAR))
    d = ImageDraw.Draw(out)
    d.text((8, 4), title, fill=INK, font=fnt)
    if note:
        d.text((8, 22), note, fill=SUB, font=fnt_s)
    return out


def build_sequence(root, tag, seq, out_root, fmt, quality):
    s = _stride(tag)
    nv_dir = os.path.join(root, f"cmp_{tag}", f"{seq}_neoverse_s{s}")
    mv_dir = os.path.join(root, f"cmp_{tag}", f"{seq}_movies_s{s}")
    if not os.path.isdir(nv_dir):
        print(f"  skip {seq}: no {nv_dir}")
        return 0
    have_mv = os.path.isdir(mv_dir)
    out_dir = os.path.join(out_root, tag, seq)
    os.makedirs(out_dir, exist_ok=True)
    fnt, fnt_s = _font(15), _font(12)
    rows = []

    for f in sorted(glob.glob(os.path.join(nv_dir, "gt", "*.png"))):
        name = os.path.basename(f)
        ours_p = os.path.join(nv_dir, "ours", name)
        nv_p = os.path.join(nv_dir, "movies", name)
        mv_p = os.path.join(mv_dir, "movies", name) if have_mv else None
        if not (os.path.exists(ours_p) and os.path.exists(nv_p)):
            continue

        gt_im = Image.open(f).convert("RGB")
        size = gt_im.size
        gt = np.asarray(gt_im)
        ours_im = _right_half(ours_p).resize(size, Image.BICUBIC)
        nv_im = Image.open(nv_p).convert("RGB").resize(size, Image.BICUBIC)
        ours, nv = np.asarray(ours_im), np.asarray(nv_im)

        p_o, p_n = _psnr(gt, ours), _psnr(gt, nv)
        e_gt, e_o, e_n = _edge_energy(gt), _edge_energy(ours), _edge_energy(nv)

        cells = [(gt_im, "Ground truth", f"frame {name[:-4]}"),
                 (ours_im, "Ours", f"{p_o:.1f} dB"),
                 (nv_im, "NeoVerse", f"{p_n:.1f} dB   ({p_o - p_n:+.1f} vs ours)")]
        p_m = e_m = float("nan")
        if mv_p and os.path.exists(mv_p):
            mv_im = Image.open(mv_p).convert("RGB").resize(size, Image.BICUBIC)
            mv = np.asarray(mv_im)
            p_m, e_m = _psnr(gt, mv), _edge_energy(mv)
            cells.append((mv_im, "MoVieS", f"{p_m:.1f} dB   ({p_o - p_m:+.1f} vs ours)"))

        panels = [_panel(im, t, n, fnt, fnt_s) for im, t, n in cells]
        sheet = Image.new("RGB", (sum(p.width for p in panels) + 3 * (len(panels) - 1),
                                  panels[0].height), BG)
        x = 0
        for p in panels:
            sheet.paste(p, (x, 0))
            x += p.width + 3
        stem = os.path.join(out_dir, name[:-4] + ("." + fmt))
        sheet.save(stem, quality=quality) if fmt == "jpg" else sheet.save(stem)

        rows.append({
            "frame": name[:-4],
            "psnr_ours": round(p_o, 3),
            "psnr_neoverse": round(p_n, 3),
            "psnr_movies": round(p_m, 3) if p_m == p_m else "",
            "margin_vs_neoverse": round(p_o - p_n, 3),
            "margin_vs_movies": round(p_o - p_m, 3) if p_m == p_m else "",
            # search keys -- see the module docstring, not quality metrics
            "nv_edge_excess": round(e_n - e_gt, 3),
            "mv_edge_excess": round(e_m - e_gt, 3) if e_m == e_m else "",
            "ours_edge_deficit": round(e_gt - e_o, 3),
        })

    if rows:
        with open(os.path.join(out_dir, "index.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        top = sorted(rows, key=lambda r: -r["nv_edge_excess"])[:5]
        print(f"  {NICE.get(seq, seq):24s} {len(rows):3d} frames -> {out_dir}")
        print(f"      most NeoVerse over-structure (likely hallucination):")
        for r in top:
            print(f"        frame {r['frame']}  nv_edge_excess {r['nv_edge_excess']:+7.2f}"
                  f"   ours {r['psnr_ours']:.1f} dB  nv {r['psnr_neoverse']:.1f} dB"
                  f"   margin {r['margin_vs_neoverse']:+.2f}")
    return len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--tag", default="fx16")
    ap.add_argument("--sequences", nargs="+",
                    default=["crowd", "removing", "tum_xyz", "tum_halfsphere", "balloon"])
    ap.add_argument("--out", default="browse")
    ap.add_argument("--format", default="jpg", choices=["jpg", "png"])
    ap.add_argument("--quality", type=int, default=93)
    args = ap.parse_args()

    print(f"tag {args.tag}  (span {_span(args.tag):.1f} s)")
    total = sum(build_sequence(args.root, args.tag, s, args.out, args.format, args.quality)
                for s in args.sequences)
    print(f"\n{total} sheets under {args.out}/{args.tag}/")
    print("index.csv per sequence: sort by nv_edge_excess (desc) for baseline hallucination,")
    print("by ours_edge_deficit (asc) for frames where we did NOT blur.")


if __name__ == "__main__":
    main()
