"""Generate every promising render comparison, grouped into per-sequence sheets.

Three families, because the thesis needs three different figures and they live
on two disjoint held-out grids:

  A  ablation   GT | vanilla | ours                        ladder grid, Ch. 5
  B  sixway     GT | vanilla | ours | 4DGT | NeoVerse | MoVieS   ladder grid, Ch. 6
  C  ss<gap>    GT | vanilla | ours | 4DGT | StreamSplat   cmp8 grid, Ch. 6

⛔ A and B cannot share frames with C: the two grids hold out disjoint residue
classes. C is rendered at 512x288 because StreamSplat squashes 4:3 into 16:9 and
resizing it UP would stretch it; everything else is resized DOWN to meet it.

Rows are the top-K frames by worst-case margin over that family's peers, among
frames where A MOVER IS ACTUALLY VISIBLE IN THE GROUND TRUTH.

⛔⛔ THAT FILTER IS THE POINT OF THIS SCRIPT. Ranking by margin alone tops out on
frames where GT shows an empty room and the baseline hallucinates a person into
it: moving_obs 133 and 138 score +6.2 dB that way. Those are real ablation wins
and useless as dynamics figures. The mask fraction does NOT protect against it,
because the mask fires where the person no longer is.

`pres` is the mean absolute difference between GT and the sequence's temporal
median background, inside the mask.

⛔⛔ IT IS ADVISORY ONLY AND NOTHING IS FILTERED ON IT. Two attempts to use it
as a gate both failed and the failures are worth recording. An absolute floor
does not transfer: where the camera moves the temporal median is a blur, so
every frame differs from it whether or not a person is there (moving_obs reads
32-60, crowd 72-89), and the empty-room frames still passed. A per-sequence
percentile then threw out moving_obs 153 and 158 (pres 49 and 47), which show
the man plainly, while keeping frames at 80 and 98 that do not. On a moving
camera this signal measures camera motion, not people.

⇒ **The sheets are ranked by margin and judged BY EYE.** `pres` is printed as a
hint, and the first thing to check on any row is simply whether the ground truth
contains a person at all: the top of a margin ranking often does not.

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
PAD = 46          # two text lines: row id, then the column headers
# `pres` is reported, never thresholded. See the module docstring for why.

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

def background(fr, size, n=80):
    """Temporal median of the sequence: what the room looks like with nobody in it."""
    pick = np.linspace(0, len(fr) - 1, min(n, len(fr))).astype(int)
    return np.median(np.stack([arr(fr[k], size) for k in pick]), axis=0)

def build(key, fam, K, outdir, log):
    fr, arms, mask, S = family(key, fam)
    common = sorted(set.intersection(*[set(m) for _, m, _ in arms]) & set(mask))
    if not common:
        log.append(f"{key:<15}{fam:<10} no shared frame"); return
    oi = [a[0] for a in arms].index("ours")
    bg = background(fr, S)
    rows = []
    for i in common:
        gt = arr(arms[oi][1][i], S, "l")
        m = np.asarray(Image.open(mask[i]).convert("L").resize(S, Image.NEAREST)) > 127
        pres = float(np.abs(gt - bg).mean(axis=2)[m].mean()) if m.any() else 0.0
        p = [psnr(arr(d[i], S, h), gt) for _, d, h in arms]
        peers = [v for j, v in enumerate(p) if j != oi]
        rows.append((min(p[oi] - v for v in peers), i, float(m.mean()), p, pres))
    band = [r for r in rows if 0.12 <= r[2] <= 0.85] or rows
    band.sort(key=lambda r: -r[0])
    pick = band[:K]
    head = ["GROUND TRUTH"] + [a[0].upper() if a[0] == "ours" else a[0] for a in arms]
    W, H = S
    sheet = Image.new("RGB", (W * len(head), (H + PAD) * len(pick)), "white")
    d = ImageDraw.Draw(sheet)
    for ri, (mm, i, dyn, p, pres) in enumerate(pick):
        cells = [cell(arms[oi][1][i], S, "l")] + [cell(dd[i], S, h) for _, dd, h in arms]
        y = ri * (H + PAD)
        d.text((6, y + 6), f"{key}  {i:06d}      margin {mm:+.2f} dB      "
                           f"dyn {dyn:.2f}      mover visible {pres:.0f}", fill="black")
        for ci, c in enumerate(cells):
            lab = head[ci] if ci == 0 else f"{head[ci]}   {p[ci - 1]:.2f} dB"
            d.text((ci * W + 8, y + 26), lab, fill=(150, 0, 0))
            sheet.paste(c, (ci * W, y + PAD))
        log.append(f"{key:<15}{fam:<10}{i:>7}  margin {mm:+6.2f}  dyn {dyn:.2f}  "
                   f"pres {pres:4.0f}   "
                   + "  ".join(f"{h2[0]} {v:.2f}" for h2, v in zip(arms, p)))
    out = f"{outdir}/{fam}/{key}.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet.save(out)
    print(f"  {out}  {sheet.size}  from {len(band)} usable of {len(common)}")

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
                "margin = ours minus the best peer on that sheet.\n"
                "pres   = ADVISORY hint only, nothing is filtered on it: mean\n"
                "         |GT - temporal median background| inside the mask. On a\n"
                "         moving camera it measures camera motion, not people.\n"
                "CHECK BY EYE WHETHER GT CONTAINS A PERSON. The top of a margin\n"
                "ranking often does not: the baseline hallucinates one into an empty\n"
                "room and we score well for rendering the room correctly.\n"
                "FOR PICKING FIGURES ONLY; the scoring tables remain the record.\n\n")
        f.write("\n".join(log) + "\n")
    print(f"\nwrote {outdir}/INDEX.txt  ({len(log)} rows)")
