"""GT | vanilla | ours | NeoVerse | MoVieS on the phase-aligned LADDER grid.

The companion to make_fiveway_panel.py: these two peers hold out a different
residue class, so they need their own sheet. `van` here is the VAN_ONLY arm of
chain_nf32_ladder.sh, which exists purely so the control can appear beside them.

usage: lad5.py rank            -> rank shared frames
       lad5.py panel <out.png> <seq:frame> ...
"""
import os, glob, sys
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
CW, CH, PAD = 448, 336, 24

def arm(seq): return seq.replace("rgbd_bonn_", "")

# ⚠️ THE PEER GRID LIVES UNDER TWO TAGS. The original four sequences were
# re-run with --batch_phase and stem-named renders under tag `fx8`; their old
# `lad8` dirs are the PRE-FIX ones (filenames `b0010_v16.png`, no stem, no
# phase) and pair zero frames. The four added in December are correct under
# `lad8`. Picking the wrong one silently yields an empty intersection.
# My VAN_ONLY arm was submitted at TAGP=lad for all eight, and lands on the
# same phase either way -- van_crowd_lad8's first file is byte-for-byte the
# same name as ours_crowd_fx8's, so the join is exact.
NEW_FOUR = {"crowd2", "crowd3", "moving_obs", "removing_non"}
def ourstag(key): return "lad8" if key in NEW_FOUR else "fx8"
def cmpdir(key):  return "cmp_lad8" if key in NEW_FOUR else "cmp_fx8"

def frames_for(key):
    seq, root = SEQ[key]
    fr = sorted(glob.glob(f"{root}/{seq}/rgb/*.png"))
    idx = {os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(fr)}
    out = {}
    for a in ("van", "ours"):
        tag = "lad8" if a == "van" else ourstag(key)
        d = f"{ROOT}/output_probe_frozen_{a}_{arm(seq)}_{tag}/images"
        out[a] = {idx[os.path.basename(f)[:-4].split("_")[2]]: f for f in glob.glob(d + "/*.png")}
    C = cmpdir(key)
    nv = f"{ROOT}/{C}/{key}_neoverse_s8"; mv = f"{ROOT}/{C}/{key}_movies_s8"
    out["nv"] = {int(os.path.basename(f)[:-4]): f for f in glob.glob(nv + "/movies/*.png")}
    out["mv"] = {int(os.path.basename(f)[:-4]): f for f in glob.glob(mv + "/movies/*.png")}
    out["mask"] = {int(os.path.basename(f)[:-4]): f for f in glob.glob(nv + "/mask/*.png")}
    return out

def arr(p, size, half=None):
    im = Image.open(p).convert("RGB")
    if half:
        w, h = im.size
        im = im.crop((0, 0, w // 2, h)) if half == "l" else im.crop((w // 2, 0, w, h))
    return np.asarray(im.resize(size, Image.BILINEAR)).astype(np.float32)

def psnr(a, b, m=None):
    d = ((a - b) ** 2).mean(2)
    v = d[m].mean() if m is not None and m.any() else d.mean()
    return 10.0 * np.log10(255.0 ** 2 / max(v, 1e-9))

if sys.argv[1] == "rank":
    S = (448, 336); rows = []
    only = sys.argv[2:] or list(SEQ)
    for key in [k for k in SEQ if k in only]:
        g = frames_for(key)
        common = sorted(set(g["van"]) & set(g["ours"]) & set(g["nv"]) & set(g["mv"]) & set(g["mask"]))
        if not common:
            print(f"  {key}: van={len(g['van'])} ours={len(g['ours'])} nv={len(g['nv'])} mv={len(g['mv'])} -> no shared frame")
            continue
        for i in common:
            gt = arr(g["ours"][i], S, "l")
            m = np.asarray(Image.open(g["mask"][i]).convert("L").resize(S, Image.NEAREST)) > 127
            p = {"ours": psnr(arr(g["ours"][i], S, "r"), gt), "van": psnr(arr(g["van"][i], S, "r"), gt),
                 "nv": psnr(arr(g["nv"][i], S), gt), "mv": psnr(arr(g["mv"][i], S), gt)}
            rows.append(dict(key=key, i=i, dyn=float(m.mean()),
                             mm=min(p["ours"] - p[k] for k in ("van", "nv", "mv")), **p))
    band = [r for r in rows if 0.10 <= r["dyn"] <= 0.90]
    print(f"\n{len(rows)} shared frames, {len(band)} banded")
    print(f"{'seq':<15}{'frame':>7}{'dyn':>6}{'minD':>7}{'ours':>7}{'van':>7}{'neo':>7}{'mov':>7}")
    for r in sorted(band, key=lambda r: -r["mm"])[:16]:
        print(f"{r['key']:<15}{r['i']:>7}{r['dyn']:>6.2f}{r['mm']:>7.2f}"
              f"{r['ours']:>7.2f}{r['van']:>7.2f}{r['nv']:>7.2f}{r['mv']:>7.2f}")
else:
    out = sys.argv[2]; specs = sys.argv[3:]
    head = ["GROUND TRUTH", "VANILLA (no dynamics)", "OURS", "NeoVerse", "MoVieS"]
    sheet = Image.new("RGB", (CW * 5, (CH + PAD) * len(specs)), "white")
    d = ImageDraw.Draw(sheet)
    for ri, sp in enumerate(specs):
        key, fi = sp.split(":"); fi = int(fi); g = frames_for(key)
        im = [Image.open(g["ours"][fi]).convert("RGB"), Image.open(g["van"][fi]).convert("RGB"),
              Image.open(g["ours"][fi]).convert("RGB"),
              Image.open(g["nv"][fi]).convert("RGB"), Image.open(g["mv"][fi]).convert("RGB")]
        cells = []
        for ci, x in enumerate(im):
            w, h = x.size
            if ci < 3 and w / h > 2.0:
                x = x.crop((0, 0, w // 2, h)) if ci == 0 else x.crop((w // 2, 0, w, h))
            cells.append(x.resize((CW, CH), Image.BILINEAR))
        y = ri * (CH + PAD)
        d.text((6, y + 7), f"{key}  {fi:06d}", fill="black")
        for ci, c in enumerate(cells):
            d.text((ci * CW + 150, y + 7), head[ci], fill=(150, 0, 0))
            sheet.paste(c, (ci * CW, y + PAD))
    sheet.save(out); print(out, sheet.size)
