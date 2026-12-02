#!/usr/bin/env python3
"""The same sequence at two horizons: what temporal sampling density costs.

WHY THIS FIGURE. The horizon claim and the mover quality are in tension, and this is
the one picture that shows both at once. With a fixed 32-frame budget, a longer span
means a larger gap between neighbouring source frames -- and a held-out mover is
assembled entirely from relocated copies taken at those neighbouring times, so the gap
is the pose difference being averaged. At stride 4 neighbours are 0.13 s apart and the
mover is recognisable; at stride 16 they are 0.53 s apart, a walking person covers about
0.75 m and changes pose completely, and the mover dissolves.

⚠️ THE TWO ROWS CANNOT SHARE A FRAME. The held-out frame of window w is
`w + 16*stride`, so the rungs pair disjoint frame ranges (tum_xyz: 69-219 at stride 4,
261+ at stride 16). The honest construction is to pick a frame per rung with a
comparable amount of moving content and to say so; `--frames` is therefore explicit
rather than chosen by score, and the caption prints each frame's masked area so a
reader can check the two are comparable.

⚠️ `cmp_*/ours/<frame>.png` is a [GT | ours] composite -- take the right half.

USAGE
  python tools/make_horizon_contrast.py --sequence tum_xyz \
      --tags fx4 fx16 --frames 000174 000426
"""
import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

NICE = {"crowd": "Bonn crowd", "removing": "Bonn removing box", "balloon": "Bonn balloon",
        "tum_xyz": "TUM walking xyz", "tum_halfsphere": "TUM walking halfsphere"}
INK, SUB, ACC, BG = (242, 242, 242), (186, 192, 198), (255, 206, 92), (18, 18, 18)
PBAR, RBAR, GAP = 38, 34, 6


def _stride(tag):
    return int("".join(c for c in tag if c.isdigit()))


def _font(size, bold=True):
    names = ("DejaVuSans-Bold.ttf",) if bold else ("DejaVuSans.ttf",)
    for d in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
        for n in names:
            if os.path.exists(d + n):
                return ImageFont.truetype(d + n, size)
    return ImageFont.load_default()


def _right_half(p):
    im = Image.open(p).convert("RGB")
    return im.crop((im.width // 2, 0, im.width, im.height))


def _masked_psnr(gt, pred, mask):
    m = mask if mask.any() else np.ones_like(mask, dtype=bool)
    mse = ((gt.astype(np.float64) - pred.astype(np.float64)) ** 2)[m].mean()
    return 99.0 if mse <= 0 else 10 * np.log10(255.0 ** 2 / mse)


def _panel(im, title, note, fnt, fnt_s):
    out = Image.new("RGB", (im.width, im.height + PBAR), BG)
    out.paste(im, (0, PBAR))
    d = ImageDraw.Draw(out)
    d.text((9, 3), title, fill=INK, font=fnt)
    if note:
        d.text((9, 21), note, fill=SUB, font=fnt_s)
    return out


def build_row(root, tag, seq, frame, fnt, fnt_s, fnt_r):
    s = _stride(tag)
    d = os.path.join(root, f"cmp_{tag}", f"{seq}_neoverse_s{s}")
    gt_p = os.path.join(d, "gt", f"{frame}.png")
    ou_p = os.path.join(d, "ours", f"{frame}.png")
    mk_p = os.path.join(d, "mask", f"{frame}.png")
    for p in (gt_p, ou_p):
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
    gt_im = Image.open(gt_p).convert("RGB")
    ou_im = _right_half(ou_p).resize(gt_im.size, Image.BICUBIC)
    gt, ou = np.asarray(gt_im), np.asarray(ou_im)
    if os.path.exists(mk_p):
        mask = np.asarray(Image.open(mk_p).convert("L").resize(gt_im.size, Image.NEAREST)) > 127
    else:
        mask = np.zeros(gt.shape[:2], dtype=bool)

    span = (32 - 1) * s / 30.0
    gap = s / 30.0
    p_dyn = _masked_psnr(gt, ou, mask)

    panels = [_panel(gt_im, "Ground truth", f"frame {frame}   moving content {mask.mean()*100:.0f}% of frame", fnt, fnt_s),
              _panel(ou_im, "Ours", f"{p_dyn:.1f} dB inside the moving region", fnt, fnt_s)]
    w = sum(p.width for p in panels) + GAP
    row = Image.new("RGB", (w, RBAR + panels[0].height), BG)
    dr = ImageDraw.Draw(row)
    head = f"{span:.1f} s window"
    dr.text((9, 7), head, fill=ACC, font=fnt_r)
    # Measure, never assume: "16.5 s window" is wider than "4.1 s window" and a fixed
    # offset put the note on top of it.
    dr.text((9 + dr.textlength(head, font=fnt_r) + 16, 10),
            f"neighbouring source frames {gap:.2f} s apart", fill=SUB, font=fnt_s)
    x = 0
    for p in panels:
        row.paste(p, (x, RBAR))
        x += p.width + GAP
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--sequence", default="tum_xyz")
    ap.add_argument("--tags", nargs=2, default=["fx4", "fx16"])
    ap.add_argument("--frames", nargs=2, required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    fnt, fnt_s, fnt_r = _font(15), _font(12, False), _font(16)
    rows = [build_row(args.root, t, args.sequence, f, fnt, fnt_s, fnt_r)
            for t, f in zip(args.tags, args.frames)]

    head = 44
    w = max(r.width for r in rows)
    out = Image.new("RGB", (w, head + sum(r.height for r in rows) + GAP * (len(rows) - 1)), BG)
    d = ImageDraw.Draw(out)
    d.text((9, 8), f"{NICE.get(args.sequence, args.sequence)}  -  same method, same sequence, two window lengths",
           fill=INK, font=fnt_r)
    d.text((9, 27), "32 input frames in both rows; only the spacing between them differs.",
           fill=SUB, font=fnt_s)
    y = head
    for r in rows:
        out.paste(r, (0, y))
        y += r.height + GAP
    path = args.out or f"fig_horizon_contrast_{args.sequence}.png"
    out.save(path)
    print(f"  -> {path} {out.size}")


if __name__ == "__main__":
    main()
