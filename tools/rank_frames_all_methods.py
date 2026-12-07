"""Rank cmp8-grid frames where OURS beats vanilla AND the peers sharing that grid.

⚠️ Two groups, because the peers render at different aspects and compare_masked
resizes DOWN to the smaller render. 4DGT is 448x336 (4:3); StreamSplat is
512x288 (16:9). Mixing them in one canvas would stretch one of them, so each
group is scored at its own common size, exactly as the published tables do.

Numbers are for PICKING FRAMES. The tables remain the source of record.
"""
import os, glob, sys
import numpy as np
from PIL import Image

ROOT = os.path.expanduser("~/DynamicReconstructionSplat")
BONN = os.path.expanduser("~/data/bonn/rgbd_bonn_dataset")
TUM = os.path.expanduser("~/data/tum")
SSGAP = sys.argv[1] if len(sys.argv) > 1 else "g128"

SEQS = [("crowd", "rgbd_bonn_crowd", BONN), ("crowd2", "rgbd_bonn_crowd2", BONN),
        ("crowd3", "rgbd_bonn_crowd3", BONN),
        ("moving_obs", "rgbd_bonn_moving_obstructing_box", BONN),
        ("removing_non", "rgbd_bonn_removing_nonobstructing_box", BONN),
        ("removing", "rgbd_bonn_removing_obstructing_box", BONN),
        ("tum_xyz", "rgbd_dataset_freiburg3_walking_xyz", TUM),
        ("tum_halfsphere", "rgbd_dataset_freiburg3_walking_halfsphere", TUM)]

def armdir(seq):                      # Bonn dirs drop the rgbd_bonn_ prefix, TUM keeps its name
    return seq.replace("rgbd_bonn_", "")

def arr(p, size, half=None):
    im = Image.open(p).convert("RGB")
    if half:
        w, h = im.size
        im = im.crop((0, 0, w // 2, h)) if half == "l" else im.crop((w // 2, 0, w, h))
    return np.asarray(im.resize(size, Image.BOX if im.size[0] > size[0] else Image.BILINEAR)).astype(np.float32)

def psnr(a, b, m=None):
    d = ((a - b) ** 2).mean(2)
    v = d[m].mean() if m is not None and m.any() else d.mean()
    return 10.0 * np.log10(255.0 ** 2 / max(v, 1e-9))

def run(peer, size, label):
    rows = []
    for key, seq, root in SEQS:
        fr = sorted(glob.glob(f"{root}/{seq}/rgb/*.png"))
        idx = {os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(fr)}
        abl = {}
        for arm in ("van", "ours"):
            g = glob.glob(f"{ROOT}/output_probe_frozen_{arm}_{armdir(seq)}_cmp8/images/*.png")
            abl[arm] = {idx[os.path.basename(f)[:-4].split("_")[2]]: f for f in g}
        pd_ = f"{ROOT}/cmp_4dgt/{key}" if peer == "4dgt" else f"{ROOT}/cmp_ss/{key}_{SSGAP}"
        have = {int(os.path.basename(f)[:-4]) for f in glob.glob(pd_ + "/movies/*.png")}
        mdir = f"{ROOT}/cmp_4dgt/{key}/mask"
        common = sorted(set(abl["van"]) & set(abl["ours"]) & have)
        if not common:
            print(f"  {key}: no shared frame"); continue
        for i in common:
            mp = f"{mdir}/{i:06d}.png"
            if not os.path.exists(mp):
                continue
            gt = arr(abl["ours"][i], size, "l")
            m = np.asarray(Image.open(mp).convert("L").resize(size, Image.NEAREST)) > 127
            im = {"ours": arr(abl["ours"][i], size, "r"), "van": arr(abl["van"][i], size, "r"),
                  peer: arr(f"{pd_}/movies/{i:06d}.png", size)}
            p = {k: psnr(v, gt) for k, v in im.items()}
            d = {k: psnr(v, gt, m) for k, v in im.items()}
            rows.append(dict(key=key, i=i, dyn=float(m.mean()),
                             mm=min(p["ours"] - p["van"], p["ours"] - p[peer]),
                             md=min(d["ours"] - d["van"], d["ours"] - d[peer]),
                             po=p["ours"], pv=p["van"], pp=p[peer],
                             do=d["ours"], dv=d["van"], dp=d[peer]))
    band = [r for r in rows if 0.10 <= r["dyn"] <= 0.90]
    print(f"\n##### {label}: {len(rows)} shared frames, {len(band)} in the dynfrac band")
    for t, k, pre in (("worst-case margin, FULL frame", "mm", ("po", "pv", "pp")),
                      ("worst-case margin, MASKED dynamic", "md", ("do", "dv", "dp"))):
        print(f"--- top 10 by {t}")
        print(f"{'seq':<15}{'frame':>7}{'dyn':>6}{'minD':>7}{'ours':>7}{'van':>7}{peer:>7}")
        for r in sorted(band, key=lambda r: -r[k])[:10]:
            print(f"{r['key']:<15}{r['i']:>7}{r['dyn']:>6.2f}{r[k]:>7.2f}"
                  f"{r[pre[0]]:>7.2f}{r[pre[1]]:>7.2f}{r[pre[2]]:>7.2f}")
    return rows

a = run("4dgt", (448, 336), "GROUP 1 (4:3) van | ours | 4DGT")
b = run("ss", (512, 288), f"GROUP 2 (16:9) van | ours | StreamSplat {SSGAP}")
ga = {(r["key"], r["i"]): r for r in a}
print("\n##### FRAMES THAT WIN IN BOTH GROUPS (full-frame, dynfrac banded)")
print(f"{'seq':<15}{'frame':>7}{'dyn':>6}{'vs4dgt':>8}{'vsSS':>8}")
both = [(r, ga[(r['key'], r['i'])]) for r in b
        if (r['key'], r['i']) in ga and 0.10 <= r['dyn'] <= 0.90
        and r['mm'] > 0 and ga[(r['key'], r['i'])]['mm'] > 0]
for rb, ra in sorted(both, key=lambda t: -min(t[0]['mm'], t[1]['mm']))[:14]:
    print(f"{ra['key']:<15}{ra['i']:>7}{ra['dyn']:>6.2f}{ra['mm']:>8.2f}{rb['mm']:>8.2f}")
print(f"\n{len(both)} frames beat vanilla AND both peers.")
