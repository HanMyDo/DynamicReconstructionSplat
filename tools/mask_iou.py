#!/usr/bin/env python3
"""Score a predicted mask set against ground truth, per sequence.

Dynamic Replica is the only dataset we have with per-frame GT foreground masks,
so it is the only place the detector itself can be measured rather than assumed.

Reports IoU plus PRECISION and RECALL separately, because they fail differently
and the distinction drives the method: a precision failure means the mask eats
static background (the Bonn failure mode, and what `--dyn_unsupported static`
was hiding), a recall failure means the mover is not covered at all.
"""
import argparse
import os

import numpy as np
from PIL import Image


def load(path, size=None):
    im = Image.open(path).convert("L")
    if size is not None and im.size != size:
        im = im.resize(size, Image.NEAREST)
    return np.asarray(im) > 127


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-root", required=True, help="<mask_out>/<SET>")
    ap.add_argument("--gt-root", required=True, help="<mask_out>/gtmask")
    ap.add_argument("--seqs", nargs="+", required=True)
    args = ap.parse_args()

    print("%-18s %6s %7s %7s %7s %9s %9s" %
          ("sequence", "n", "IoU", "prec", "recall", "pred_frac", "gt_frac"))
    tot = []
    for s in args.seqs:
        pd = os.path.join(args.pred_root, s, "masks")
        gd = os.path.join(args.gt_root, s, "masks")
        names = sorted(set(os.listdir(pd)) & set(os.listdir(gd))) if (
            os.path.isdir(pd) and os.path.isdir(gd)) else []
        if not names:
            print("%-18s %6s  no overlap" % (s, "-"))
            continue
        I = U = TP = FP = FN = 0
        pf = gf = 0.0
        for n in names:
            g = load(os.path.join(gd, n))
            p = load(os.path.join(pd, n), size=(g.shape[1], g.shape[0]))
            I += int((p & g).sum()); U += int((p | g).sum())
            TP += int((p & g).sum()); FP += int((p & ~g).sum()); FN += int((~p & g).sum())
            pf += float(p.mean()); gf += float(g.mean())
        iou = I / U if U else float("nan")
        prec = TP / (TP + FP) if TP + FP else float("nan")
        rec = TP / (TP + FN) if TP + FN else float("nan")
        n = len(names)
        print("%-18s %6d %7.3f %7.3f %7.3f %9.3f %9.3f" %
              (s, n, iou, prec, rec, pf / n, gf / n))
        tot.append((iou, prec, rec))
    if tot:
        a = np.array(tot)
        print("%-18s %6s %7.3f %7.3f %7.3f" % ("MEAN", "", *a.mean(axis=0)))


if __name__ == "__main__":
    main()
