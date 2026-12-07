"""Generate every promising render comparison, grouped into per-sequence sheets.

Three families, because the thesis needs three different figures and they live
on two disjoint held-out grids:

  A  ablation   GT | vanilla | ours                        ladder grid, Ch. 5
  B  sixway     GT | vanilla | ours | 4DGT | NeoVerse | MoVieS   ladder grid, Ch. 6
  C  ss<gap>    GT | vanilla | ours | 4DGT | StreamSplat   cmp8 grid, Ch. 6

⛔ A and B cannot share frames with C: the two grids hold out disjoint residue
classes. C is rendered at 512x288 because StreamSplat squashes 4:3 into 16:9 and
resizing it UP would stretch it; everything else is resized DOWN to meet it.

Rows are the top-K frames by worst-case margin over that family's peers,
restricted to a sensible dynamic fraction so empty rooms do not win. Each row is
labelled with the frame id and the per-arm PSNR, so a sheet can be judged
without going back to a table.

⚠️ FOR PICKING FIGURES ONLY. The scoring tables remain the record.

usage: candidate_sheets.py <outdir> [K] [seq ...]
"""
import os, sys, glob
import numpy as np
from PIL import Image, ImageDraw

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
SECS = {16: 0.27, 32: 0.53, 64: 1.07, 128: 2.13}
PAD = 26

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

def family(key, fam):
    """-> (arms ordered for display, mask dict, peers that set the margin)."""
    seq, root = SEQ[key]
    fr = sorted(glob.glob(f"{root}/{seq}/rgb/*.png"))
    idx = {os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(fr)}
    C = "cmp_lad8" if key in NEW_FOUR else "cmp_fx8"
    if fam.startswith("ss"):
        gap = int(fam[2:])
        arms = [("vanilla", stem_map(f"{ROOT}/output_probe_frozen_van_{armdir(seq)}_cmp8/images", idx), "r"),
                ("ours", stem_map(f"{ROOT}/output_probe_frozen_ours_{armdir(seq)}_cmp8/images", idx), "r"),
                ("4DGT", flat(f"{ROOT}/cmp_4dgt/{key}/movies"), None),
                (f"StreamSplat {SECS[gap]}s", flat(f"{ROOT}/cmp_ss/{key}_g{gap}/movies"), None)]
        mask = flat(f"{ROOT}/cmp_ss/{key}_g{gap}/mask")
        return fr, arms, mask, (512, 288)
    otag = "lad8" if key in NEW_FOUR else "fx8"
    arms = [("vanilla", stem_map(f"{ROOT}/output_probe_frozen_van_{armdir(seq)}_lad8/images", idx), "r"),
            ("ours", stem_map(f"{ROOT}/output_probe_frozen_ours_{armdir(seq)}_{otag}/images", idx), "r")]
    if fam == "sixway":
        arms += [("4DGT", flat(f"{ROOT}/cmp_4dgt/{key}_lad8/movies"), None),
                 ("NeoVerse", flat(f"{ROOT}/{C}/{key}_neoverse_s8/movies"), None),
                 ("MoVieS", flat(f"{ROOT}/{C}/{key}_movies_s8/movies"), None)]
    mask = flat(f"{ROOT}/{C}/{key}_neoverse_s8/mask")
    return fr, arms, mask, (448, 336)

def arr(p, size, half=None):
    im = Image.open(p).convert("RGB")
    if half:
        w, h = im.size
        im = im.crop((w // 2, 0, w, h)) if half == "r" else im.crop((0, 0, w // 2, h))
    return np.asarray(im.resize(size, Image.BILINEAR)).astype(np.float32)

def cell(p, size, half=None):
    im = Image.open(p).convert("RGB")
    w, h = im.size
    if half and w / h > 2.0:
        im = im.crop((w // 2, 0, w, h)) if half == "r" else im.crop((0, 0, w // 2, h))
    return im.resize(size, Image.BILINEAR)

def psnr(a, b):
    v = ((a - b) ** 2).mean()
    return 10.0 * np.log10(255.0 ** 2 / max(v, 1e-9))

def build(key, fam, K, outdir, log):
    fr, arms, mask, S = family(key, fam)
    common = sorted(set.intersection(*[set(m) for _, m, _ in arms]) & set(mask))
    if not common:
        log.append(f"{key:<15}{fam:<10} no shared frame"); return
    oi = [a[0] for a in arms].index("ours")
    rows = []
    for i in common:
        gt = arr(arms[oi][1][i], S, "l")
        m = np.asarray(Image.open(mask[i]).convert("L").resize(S, Image.NEAREST)) > 127
        p = [psnr(arr(d[i], S, h), gt) for _, d, h in arms]
        peers = [v for j, v in enumerate(p) if j != oi]
        rows.append((min(p[oi] - v for v in peers), i, float(m.mean()), p))
    band = [r for r in rows if 0.12 <= r[2] <= 0.85]
    if not band:
        band = rows
    band.sort(key=lambda r: -r[0])
    pick = band[:K]
    head = ["GROUND TRUTH"] + [a[0].upper() if a[0] == "ours" else a[0] for a in arms]
    W, H = S
    sheet = Image.new("RGB", (W * len(head), (H + PAD) * len(pick)), "white")
    d = ImageDraw.Draw(sheet)
    for ri, (mm, i, dyn, p) in enumerate(pick):
        cells = [cell(arms[oi][1][i], S, "l")] + [cell(dd[i], S, h) for _, dd, h in arms]
        y = ri * (H + PAD)
        d.text((6, y + 8), f"{key} {i:06d}  dyn {dyn:.2f}  margin {mm:+.2f}", fill="black")
        for ci, c in enumerate(cells):
            lab = head[ci] if ci == 0 else f"{head[ci]}  {p[ci - 1]:.2f} dB"
            d.text((ci * W + 120, y + 8), lab, fill=(150, 0, 0))
            sheet.paste(c, (ci * W, y + PAD))
        log.append(f"{key:<15}{fam:<10}{i:>7}  dyn {dyn:.2f}  margin {mm:+6.2f}   "
                   + "  ".join(f"{h2[0]} {v:.2f}" for h2, v in zip(arms, p)))
    out = f"{outdir}/{fam}/{key}.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet.save(out)
    print(f"  {out}  {sheet.size}  from {len(band)} banded of {len(common)}")

if __name__ == "__main__":
    outdir = sys.argv[1]
    K = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    only = sys.argv[3:] or list(SEQ)
    log = []
    for fam in ("ablation", "sixway", "ss16", "ss128"):
        print(f"=== {fam}")
        for key in [k for k in SEQ if k in only]:
            try:
                build(key, fam, K, outdir, log)
            except Exception as e:
                print(f"  {key}: {type(e).__name__}: {e}")
    os.makedirs(outdir, exist_ok=True)
    with open(f"{outdir}/INDEX.txt", "w") as f:
        f.write("Every row on every sheet, with its margin and per-arm PSNR.\n"
                "margin = ours minus the best peer on that sheet. FOR PICKING ONLY.\n\n")
        f.write("\n".join(log) + "\n")
    print(f"\nwrote {outdir}/INDEX.txt  ({len(log)} rows)")
