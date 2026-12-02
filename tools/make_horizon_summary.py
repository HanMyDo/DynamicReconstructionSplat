#!/usr/bin/env python3
"""One horizon table across all rungs, plus per-frame win counts.

WHY. `chain_score_nf32.sh` writes one table per rung, so the horizon trend -- the
thesis's actual baseline claim -- only exists in the reader's head. This joins them,
and adds the win COUNT, which answers a different question from the mean: a +2 dB mean
carried by three catastrophic baseline frames is not the same result as a +2 dB mean
won on 55 of 60 frames, and only the second supports "degrades more slowly".

⚠️ WIN COUNTS ARE RECOMPUTED HERE, from `cmp_<tag>/`, not read from the tables. The
published 27/50 -> 42/50 -> 47/50 trend was computed under the pose-association pairing
bug and must not be reused.

⚠️ THE COMPOSITE TRAP. `cmp_*/ours/<frame>.png` is a side-by-side [GT | ours] at twice
the render width while `movies/` holds single images; scoring the composite reads ~4 dB
low and inverts signs. Always take the right half -- see `_ours_half`.

USAGE
  python tools/make_horizon_summary.py                       # all four rungs
  python tools/make_horizon_summary.py --tags fx8 fx16 --baseline neoverse
"""
import argparse
import glob
import os
import re

import numpy as np
from PIL import Image

NICE = {"crowd": "Bonn crowd", "removing": "Bonn removing box", "balloon": "Bonn balloon",
        "sync2": "Bonn synchronous2", "tum_xyz": "TUM walking xyz",
        "tum_halfsphere": "TUM walking halfsphere"}
ROW_RE = re.compile(r"^\|\s*([a-z0-9_]+)\s*\|\s*(neoverse|movies)\s*\|\s*(\d+)\s*\|"
                    r"\s*([+-]?\d+\.\d+)\s*\|\s*([+-]?\d+\.\d+)\s*\|\s*([+-]?\d+\.\d+)\s*\|"
                    r"\s*([+-]?\d+\.\d+)\s*\|\s*([+-]?\d+\.\d+)\s*\|")
MIN_N = 50          # the project's standing bar for quoting a row


def _stride(tag):
    return "".join(c for c in tag if c.isdigit())


def _span(tag, nf=32):
    d = _stride(tag)
    return (nf - 1) * int(d) / 30 if d else float("nan")


def parse_table(path):
    """-> {(seq, baseline): (n, overall, dynamic, static, ssim, lpips)}"""
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        m = ROW_RE.match(line.strip())
        if m:
            seq, base, n = m.group(1), m.group(2), int(m.group(3))
            out[(seq, base)] = (n,) + tuple(float(m.group(i)) for i in range(4, 9))
    return out


def _ours_half(path):
    im = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    return im[:, im.shape[1] // 2:]


def _psnr(a, b):
    m = np.mean((a - b) ** 2)
    return 99.0 if m == 0 else 10 * np.log10(255.0 ** 2 / m)


def win_count(pair_dir):
    """(wins, total, mean margin) over the frames actually paired in this directory."""
    wins = tot = 0
    margins = []
    for f in sorted(glob.glob(os.path.join(pair_dir, "gt", "*.png"))):
        n = os.path.basename(f)
        o_p = os.path.join(pair_dir, "ours", n)
        c_p = os.path.join(pair_dir, "movies", n)
        if not (os.path.exists(o_p) and os.path.exists(c_p)):
            continue
        gt = Image.open(f).convert("RGB")
        g = np.asarray(gt, dtype=np.float64)
        o = np.asarray(Image.fromarray(_ours_half(o_p).astype(np.uint8)).resize(gt.size,
                       Image.BICUBIC), dtype=np.float64)
        c = np.asarray(Image.open(c_p).convert("RGB").resize(gt.size, Image.BICUBIC),
                       dtype=np.float64)
        m = _psnr(g, o) - _psnr(g, c)
        margins.append(m)
        wins += m > 0
        tot += 1
    return wins, tot, (float(np.mean(margins)) if margins else float("nan"))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--tags", nargs="+", default=["fx4", "fx8", "fx12", "fx16"])
    ap.add_argument("--baselines", nargs="+", default=["neoverse", "movies"])
    ap.add_argument("--no_wins", action="store_true", help="skip the per-frame pass")
    ap.add_argument("--out", default="RESULTS_horizon.md")
    args = ap.parse_args()

    tabs = {t: parse_table(os.path.join(args.root, f"nf32_table_{t}.md")) for t in args.tags}
    seqs, L = [], []
    for t in args.tags:
        for (s, _b) in tabs[t]:
            if s not in seqs:
                seqs.append(s)

    L += ["# Ours vs feed-forward baselines, by temporal horizon", "",
          "Held-out-frame reconstruction (`--eval_loo`), 32 input frames per window on both",
          "sides, windows subsampled identically. Deltas are **ours minus baseline**; for",
          "LPIPS negative favours us. Both arms are scored under our masks (the mask selects",
          "the evaluation region; it is not an input to either method).", "",
          f"⚠️ Rows with n < {MIN_N} are marked `*` and should not be quoted.", ""]

    for base in args.baselines:
        pretty = {"neoverse": "NeoVerse", "movies": "MoVieS"}[base]
        L += [f"## vs {pretty}", "",
              "| sequence | metric | " + " | ".join(
                  f"{_span(t):.1f} s" for t in args.tags) + " |",
              "|---|---|" + "---|" * len(args.tags)]
        for s in seqs:
            for mi, mname in enumerate(["overall", "dynamic", "static", "SSIM", "LPIPS"]):
                cells = []
                for t in args.tags:
                    r = tabs[t].get((s, base))
                    if r is None:
                        cells.append("—")
                    else:
                        v = r[1 + mi]
                        star = "*" if r[0] < MIN_N else ""
                        cells.append((f"{v:+.2f}" if mi < 3 else f"{v:+.4f}") + star)
                label = NICE.get(s, s) if mi == 0 else ""
                L.append(f"| {label} | {mname} | " + " | ".join(cells) + " |")
        # mean over the quotable rows only
        L.append("| **mean (n>=%d)** | overall | " % MIN_N + " | ".join(
            (lambda vs: f"**{np.mean(vs):+.2f}** ({sum(v > 0 for v in vs)}/{len(vs)})"
             if vs else "—")(
                [tabs[t][(s, base)][1] for s in seqs
                 if (s, base) in tabs[t] and tabs[t][(s, base)][0] >= MIN_N])
            for t in args.tags) + " |")
        L.append("")

    if not args.no_wins:
        L += ["## Per-frame win rate (PSNR), recomputed from the paired frames", "",
              "⚠️ Recomputed here. The previously published counts predate the pairing fix.", "",
              "| sequence | baseline | " + " | ".join(f"{_span(t):.1f} s" for t in args.tags) + " |",
              "|---|---|" + "---|" * len(args.tags)]
        for base in args.baselines:
            for s in seqs:
                cells = []
                for t in args.tags:
                    d = os.path.join(args.root, f"cmp_{t}", f"{s}_{base}_s{_stride(t)}")
                    if not os.path.isdir(d):
                        cells.append("—")
                        continue
                    w, n, mm = win_count(d)
                    cells.append(f"{w}/{n}" if n else "—")
                if any(c != "—" for c in cells):
                    L.append(f"| {NICE.get(s, s)} | {base} | " + " | ".join(cells) + " |")
        L.append("")

    out = os.path.join(args.root, args.out)
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
