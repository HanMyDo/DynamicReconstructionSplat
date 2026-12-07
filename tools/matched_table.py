"""One matched results table: every arm scored on the SAME frames at the same size.

Possible only since 4DGT was re-run on the ladder grid: vanilla, ours, 4DGT,
NeoVerse and MoVieS now share a held-out frame set, so this is a true
five-method table and not five pairwise runs glued together.

⛔ StreamSplat cannot join. It holds out a disjoint residue class AND renders
16:9; it needs its own table (tools/make_ss_panel.py).

CONVENTIONS, matched to tools/compare_masked.py so the numbers are comparable to
every other table in the project:
  - everything resized DOWN to 448x336, the smallest render in the set, with
    INTER_AREA; GT is the raw frame resized the same way. Never upsample a render.
  - PSNR full frame.
  - SSIM/LPIPS reported BOTH full-frame and on the dynamic crop (mask bounding
    box + 8 px, skipped under 32 px), because the project's published SSIM/LPIPS
    are the crop variant and a standalone table is usually read as full-frame.

usage: matched_table.py [seq ...]
"""
import os, sys, glob
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT = os.path.expanduser("~/DynamicReconstructionSplat")
BONN = os.path.expanduser("~/data/bonn/rgbd_bonn_dataset")
TUM = os.path.expanduser("~/data/tum")
SEQ = {"crowd": ("rgbd_bonn_crowd", BONN), "crowd2": ("rgbd_bonn_crowd2", BONN),
       "crowd3": ("rgbd_bonn_crowd3", BONN),
       "moving_obs": ("rgbd_bonn_moving_obstructing_box", BONN),
       "removing_non": ("rgbd_bonn_removing_nonobstructing_box", BONN),
       "removing": ("rgbd_bonn_removing_obstructing_box", BONN),
       "tum_xyz": ("rgbd_dataset_freiburg3_walking_xyz", TUM),
       "tum_halfsphere": ("rgbd_dataset_freiburg3_walking_halfsphere", TUM)}
NEW_FOUR = {"crowd2", "crowd3", "moving_obs", "removing_non"}
ARMS = ["vanilla", "4DGT", "MoVieS", "NeoVerse", "ours"]
W, H = 448, 336

def armdir(seq): return seq.replace("rgbd_bonn_", "")

def stem_map(d, idx):
    out = {}
    for f in glob.glob(d + "/*.png"):
        p = os.path.basename(f)[:-4].split("_")
        if len(p) >= 3 and p[2] in idx:
            out[idx[p[2]]] = f
    return out

def flat(d):
    return {int(os.path.basename(f)[:-4]): f for f in glob.glob(d + "/*.png")}

def sources(key):
    seq, root = SEQ[key]
    fr = sorted(glob.glob(f"{root}/{seq}/rgb/*.png"))
    idx = {os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(fr)}
    otag = "lad8" if key in NEW_FOUR else "fx8"
    C = "cmp_lad8" if key in NEW_FOUR else "cmp_fx8"
    s = {"ours": (stem_map(f"{ROOT}/output_probe_frozen_ours_{armdir(seq)}_{otag}/images", idx), "r"),
         "vanilla": (stem_map(f"{ROOT}/output_probe_frozen_van_{armdir(seq)}_lad8/images", idx), "r"),
         "4DGT": (flat(f"{ROOT}/cmp_4dgt/{key}_lad8/movies"), None),
         "NeoVerse": (flat(f"{ROOT}/{C}/{key}_neoverse_s8/movies"), None),
         "MoVieS": (flat(f"{ROOT}/{C}/{key}_movies_s8/movies"), None)}
    mask = flat(f"{ROOT}/{C}/{key}_neoverse_s8/mask")
    return fr, s, mask

def load(p, half):
    im = cv2.imread(p)
    if half:                                   # our renders are gt|pred side by side
        w = im.shape[1]
        im = im[:, w // 2:] if half == "r" else im[:, :w // 2]
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)

def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else 10 * np.log10(255.0 ** 2 / mse)

def main():
    import torch
    from src.evaluation.metrics import compute_lpips, compute_ssim

    def tens(im):
        c = im[..., :3][..., ::-1].copy()                 # BGR -> RGB
        return torch.from_numpy(c).permute(2, 0, 1).float().div(255.).unsqueeze(0)

    only = sys.argv[1:] or list(SEQ)
    acc = {a: {k: [] for k in ("psnr", "ssim", "lpips", "cssim", "clpips")} for a in ARMS}
    per_seq = {}
    for key in [k for k in SEQ if k in only]:
        fr, s, mask = sources(key)
        common = sorted(set.intersection(*[set(m) for m, _ in s.values()]) & set(mask))
        if not common:
            print(f"  {key}: no shared frame"); continue
        loc = {a: {k: [] for k in ("psnr", "ssim", "lpips", "cssim", "clpips")} for a in ARMS}
        for i in common:
            g = cv2.resize(cv2.imread(fr[i]), (W, H), interpolation=cv2.INTER_AREA)
            m = cv2.resize(cv2.imread(mask[i], cv2.IMREAD_GRAYSCALE), (W, H),
                           interpolation=cv2.INTER_NEAREST) > 127
            box = None
            if m.any():
                ys, xs = np.where(m)
                y0, y1 = max(0, ys.min() - 8), min(H, ys.max() + 9)
                x0, x1 = max(0, xs.min() - 8), min(W, xs.max() + 9)
                if (y1 - y0) >= 32 and (x1 - x0) >= 32:
                    box = (y0, y1, x0, x1)
            gt_t = tens(g)
            gc_t = tens(g[box[0]:box[1], box[2]:box[3]]) if box else None
            for a in ARMS:
                x = load(s[a][0][i], s[a][1])
                loc[a]["psnr"].append(psnr(x, g))
                x_t = tens(x)
                loc[a]["ssim"].append(compute_ssim(x_t, gt_t).mean().item())
                loc[a]["lpips"].append(compute_lpips(gt_t, x_t).mean().item())
                if box:
                    xc = tens(x[box[0]:box[1], box[2]:box[3]])
                    loc[a]["cssim"].append(compute_ssim(xc, gc_t).mean().item())
                    loc[a]["clpips"].append(compute_lpips(gc_t, xc).mean().item())
        per_seq[key] = {a: {k: float(np.mean(v)) for k, v in loc[a].items() if v} for a in ARMS}
        for a in ARMS:
            for k in acc[a]:
                acc[a][k].extend(loc[a][k])
        print(f"{key:<15} n={len(common):<4} " +
              "  ".join(f"{a} {np.mean(loc[a]['psnr']):.2f}" for a in ARMS))

    n = len(acc["ours"]["psnr"])
    print(f"\n==== MATCHED TABLE, {len(per_seq)} sequences, {n} held-out frames, {W}x{H} ====")
    print(f"{'method':<10}{'PSNR':>8}{'SSIM':>9}{'LPIPS':>9}  |{'SSIM_c':>9}{'LPIPS_c':>9}")
    for a in ARMS:
        d = {k: float(np.mean(v)) for k, v in acc[a].items()}
        print(f"{a:<10}{d['psnr']:>8.2f}{d['ssim']:>9.4f}{d['lpips']:>9.4f}  |"
              f"{d['cssim']:>9.4f}{d['clpips']:>9.4f}")

    # ⚠️ The table above is FRAME-weighted: sequences with more held-out frames
    # count more (59 vs 41). The macro average weights every sequence equally and
    # is the one to quote if a reader asks "mean over the eight sequences".
    print(f"\n==== MACRO AVERAGE, every sequence weighted equally ====")
    print(f"{'method':<10}{'PSNR':>8}{'SSIM':>9}{'LPIPS':>9}  |{'SSIM_c':>9}{'LPIPS_c':>9}")
    for a in ARMS:
        d = {k: float(np.mean([per_seq[s2][a][k] for s2 in per_seq if k in per_seq[s2][a]]))
             for k in ("psnr", "ssim", "lpips", "cssim", "clpips")}
        print(f"{a:<10}{d['psnr']:>8.2f}{d['ssim']:>9.4f}{d['lpips']:>9.4f}  |"
              f"{d['cssim']:>9.4f}{d['clpips']:>9.4f}")

    print(f"\n---- per-sequence wins for ours (of {len(per_seq)}) ----")
    for a in ARMS:
        if a == "ours":
            continue
        w = {k: 0 for k in ("psnr", "ssim", "lpips", "cssim", "clpips")}
        for key, v in per_seq.items():
            for k in w:
                if k not in v["ours"]:
                    continue
                w[k] += (v["ours"][k] > v[a][k]) if k in ("psnr", "ssim", "cssim") \
                    else (v["ours"][k] < v[a][k])
        print(f"ours vs {a:<10} " + "  ".join(f"{k} {w[k]}/{len(per_seq)}" for k in
              ("psnr", "ssim", "lpips", "cssim", "clpips")))

if __name__ == "__main__":
    main()
