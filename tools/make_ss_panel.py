"""GT | vanilla | ours | 4DGT | StreamSplat on the cmp8 grid, at 512x288.

StreamSplat's own sheet. It needs one because it is the only peer that does not
render 4:3 -- but the reason it can still be compared honestly, and the reason
4DGT is allowed in this row, is that StreamSplat SQUASHES rather than crops:
512x288 holds the full 4:3 field of view, compressed vertically (verified on
balloon frame 0, see tools/streamsplat_bonn_loo.py). So resizing every 4:3
render DOWN to 512x288 applies exactly the transform StreamSplat already applied
to the scene, and all five images end up in identical geometry.

⛔⛔ NEVER resize StreamSplat UP to 4:3. That undoes its squash by stretching,
and cost it ~5 dB (10 dB readings) the one time it was done.

⚠️ `g<N>` is a gap in frames of a 60 fps render, so the temporal baseline is
G/2 frames: g16 = 0.27 s, g32 = 0.53 s, g64 = 1.07 s, g128 = 2.13 s. **g16 is
the rung matched to our --frame_stride 8**, and it is the rung where StreamSplat
is strongest; the published claim is that we are FLAT across the ladder while it
falls 4.3-8.5 dB, not that we are better at every rung.

usage: ss.py rank <gap> [seq ...]     -> rank shared frames at one gap
       ss.py panel <out.png> <gap> <seq:frame> ...
       ss.py ladder <out.png> <seq:frame> ...  -> ours vs StreamSplat at all 4 gaps
       ss.py drift <gap> <seq:frame> ...       -> which raw frame each arm actually drew
       ss.py drawn <out.png> <gap> <seq:frame> ...  -> asked-for | render | what it drew

⭐ WHY `drift` EXISTS. At g64/g128 StreamSplat's render of a held-out frame is a
CLEAN image of a DIFFERENT MOMENT: crowd2 234 -> raw 253 (MAE 14.2 there vs 49.7
at the frame it was asked for), moving_obs 159 -> raw 129, the empty room before
the man walks in. This is NOT a pairing bug on our side and no published number
is affected -- it was checked three ways:
  1. every cmp dir's own `gt/<i>.png` is byte-equal to raw frame i;
  2. the render videos are 1:1 with source frames, length floor((N-1)/G)*G+1,
     i.e. truncated at the last anchor and never resampled;
  3. ⭐⭐ THE ANCHORS, which were inputs, reconstruct at MAE 2.4-3.3 and match
     their OWN index at every gap -- so the video is aligned, and the slip is
     StreamSplat's reconstruction drifting along the trajectory, not our indexing.
⭐ Ours matches its own frame at both sites; vanilla and NeoVerse drift a few
frames (that IS the ghosting), 4DGT is degenerate rather than mistimed.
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
GAPS = (16, 32, 64, 128)
SECS = {16: 0.27, 32: 0.53, 64: 1.07, 128: 2.13}
S = (512, 288)
CW, CH, PAD = 512, 288, 24
PEERS = ("van", "fd", "ss")

def arm(seq): return seq.replace("rgbd_bonn_", "")   # Bonn dirs drop the prefix, TUM keeps it

def frames_for(key, gap):
    seq, root = SEQ[key]
    fr = sorted(glob.glob(f"{root}/{seq}/rgb/*.png"))
    idx = {os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(fr)}
    out = {}
    for a in ("van", "ours"):
        d = f"{ROOT}/output_probe_frozen_{a}_{arm(seq)}_cmp8/images"
        out[a] = {idx[os.path.basename(f)[:-4].split("_")[2]]: f for f in glob.glob(d + "/*.png")}
    ss = f"{ROOT}/cmp_ss/{key}_g{gap}"
    out["fd"] = {int(os.path.basename(f)[:-4]): f
                 for f in glob.glob(f"{ROOT}/cmp_4dgt/{key}/movies/*.png")}
    out["ss"] = {int(os.path.basename(f)[:-4]): f for f in glob.glob(ss + "/movies/*.png")}
    out["mask"] = {int(os.path.basename(f)[:-4]): f for f in glob.glob(ss + "/mask/*.png")}
    return out

def arr(p, size=S, half=None):
    im = Image.open(p).convert("RGB")
    if half:
        w, h = im.size
        im = im.crop((0, 0, w // 2, h)) if half == "l" else im.crop((w // 2, 0, w, h))
    return np.asarray(im.resize(size, Image.BILINEAR)).astype(np.float32)

def psnr(a, b, m=None):
    d = ((a - b) ** 2).mean(2)
    v = d[m].mean() if m is not None and m.any() else d.mean()
    return 10.0 * np.log10(255.0 ** 2 / max(v, 1e-9))

def cell(p, two_panel, which=None):
    im = Image.open(p).convert("RGB")
    w, h = im.size
    if two_panel and w / h > 2.0:
        im = im.crop((0, 0, w // 2, h)) if which == "l" else im.crop((w // 2, 0, w, h))
    return im.resize((CW, CH), Image.BILINEAR)

mode = sys.argv[1]

def drew(key, i, img, span=45):
    """The raw frame `img` actually resembles, and the error there vs at `i`."""
    seq, root = SEQ[key]
    fr = sorted(glob.glob(f"{root}/{seq}/rgb/*.png"))
    lo, hi = max(0, i - span), min(len(fr), i + span + 1)
    ref = {k: arr(fr[k], (256, 192)) for k in range(lo, hi)}
    sm = np.asarray(Image.fromarray(img.astype(np.uint8)).resize((256, 192), Image.BILINEAR)
                    ).astype(np.float32)
    e = sorted((float(np.abs(sm - v).mean()), k) for k, v in ref.items())
    return e[0][1], e[0][0], float(np.abs(sm - ref[i]).mean()), fr

if mode == "rank":
    gap = int(sys.argv[2]); rows = []
    only = sys.argv[3:] or list(SEQ)
    for key in [k for k in SEQ if k in only]:
        g = frames_for(key, gap)
        common = sorted(set(g["van"]) & set(g["ours"]) & set(g["fd"]) & set(g["ss"]) & set(g["mask"]))
        if not common:
            print(f"  {key}: van={len(g['van'])} ours={len(g['ours'])} "
                  f"fd={len(g['fd'])} ss={len(g['ss'])} -> no shared frame")
            continue
        for i in common:
            gt = arr(g["ours"][i], half="l")
            m = np.asarray(Image.open(g["mask"][i]).convert("L").resize(S, Image.NEAREST)) > 127
            p = {"ours": psnr(arr(g["ours"][i], half="r"), gt),
                 "van": psnr(arr(g["van"][i], half="r"), gt),
                 "fd": psnr(arr(g["fd"][i]), gt), "ss": psnr(arr(g["ss"][i]), gt)}
            rows.append(dict(key=key, i=i, dyn=float(m.mean()),
                             mm=min(p["ours"] - p[k] for k in PEERS), **p))
    band = [r for r in rows if 0.10 <= r["dyn"] <= 0.90]
    print(f"\ngap g{gap} = {SECS[gap]} s baseline.  {len(rows)} shared frames, {len(band)} banded")
    print(f"{'seq':<15}{'frame':>7}{'dyn':>6}{'minD':>7}{'ours':>7}{'van':>7}{'4dgt':>7}{'ss':>7}")
    for r in sorted(band, key=lambda r: -r["mm"])[:16]:
        print(f"{r['key']:<15}{r['i']:>7}{r['dyn']:>6.2f}{r['mm']:>7.2f}"
              + "".join(f"{r[c]:>7.2f}" for c in ("ours", "van", "fd", "ss")))
    print(f"    {sum(1 for r in band if r['mm'] > 0)}/{len(band)} banded frames beat "
          f"vanilla AND 4DGT AND StreamSplat at this rung")

elif mode == "drift":
    gap = int(sys.argv[2])
    print(f"{'seq':<12}{'frame':>6}{'arm':>10}{'drew':>7}{'MAE@drew':>10}{'MAE@asked':>11}")
    for sp in sys.argv[3:]:
        key, fi = sp.split(":"); fi = int(fi); g = frames_for(key, gap)
        for lbl, k, half in (("ours", "ours", "r"), ("van", "van", "r"),
                             ("4dgt", "fd", None), (f"ss g{gap}", "ss", None)):
            if fi not in g[k]:
                print(f"{key:<12}{fi:>6}{lbl:>10}   missing"); continue
            j, ej, ei = drew(key, fi, arr(g[k][fi], (256, 192), half))[:3]
            flag = "   <-- WRONG MOMENT" if j != fi and ej * 1.8 < ei else ""
            print(f"{key:<12}{fi:>6}{lbl:>10}{j:>7}{ej:>10.2f}{ei:>11.2f}{flag}")

elif mode == "drawn":
    out = sys.argv[2]; gap = int(sys.argv[3]); specs = sys.argv[4:]
    sheet = Image.new("RGB", (CW * 3, (CH + PAD) * len(specs)), "white")
    d = ImageDraw.Draw(sheet)
    for ri, sp in enumerate(specs):
        key, fi = sp.split(":"); fi = int(fi); g = frames_for(key, gap)
        j, ej, ei, fr = drew(key, fi, arr(g["ss"][fi], (256, 192)))
        ims = [cell(fr[fi], False), cell(g["ss"][fi], False), cell(fr[j], False)]
        head = [f"GT {fi} - what it was ASKED for",
                f"StreamSplat {SECS[gap]} s render of {fi}",
                f"GT {j} - what it actually DREW (MAE {ej:.1f} vs {ei:.1f})"]
        y = ri * (CH + PAD)
        d.text((6, y + 7), key, fill="black")
        for ci, im in enumerate(ims):
            d.text((ci * CW + 90, y + 7), head[ci], fill=(150, 0, 0))
            sheet.paste(im, (ci * CW, y + PAD))
    sheet.save(out); print(out, sheet.size)

elif mode == "panel":
    out = sys.argv[2]; gap = int(sys.argv[3]); specs = sys.argv[4:]
    head = ["GROUND TRUTH", "VANILLA (no dynamics)", "OURS", "4DGT",
            f"StreamSplat g{gap} ({SECS[gap]} s)" + (" [MATCHED]" if gap == 16 else "")]
    sheet = Image.new("RGB", (CW * len(head), (CH + PAD) * len(specs)), "white")
    d = ImageDraw.Draw(sheet)
    for ri, sp in enumerate(specs):
        key, fi = sp.split(":"); fi = int(fi); g = frames_for(key, gap)
        cells = [cell(g["ours"][fi], True, "l"), cell(g["van"][fi], True, "r"),
                 cell(g["ours"][fi], True, "r"), cell(g["fd"][fi], False),
                 cell(g["ss"][fi], False)]
        y = ri * (CH + PAD)
        d.text((6, y + 7), f"{key}  {fi:06d}", fill="black")
        for ci, c in enumerate(cells):
            d.text((ci * CW + 170, y + 7), head[ci], fill=(150, 0, 0))
            sheet.paste(c, (ci * CW, y + PAD))
    sheet.save(out); print(out, sheet.size)

else:   # ladder: ours fixed, StreamSplat walking the whole horizon
    out = sys.argv[2]; specs = sys.argv[3:]
    # ⚠️ ONLY the 0.27 s column is a like-for-like comparison: our held-out view is
    # 8 frames from its nearest source, and so is StreamSplat's at g16. The later
    # rungs thin THEIR anchors out while ours stays fixed -- the figure shows how
    # each method degrades as its own baseline grows, not four matched contests.
    head = ["GROUND TRUTH", "OURS (fixed, 8 frames to nearest source)"] + [
        f"StreamSplat {SECS[g]} s" + (" [MATCHED]" if g == 16 else "") for g in GAPS]
    sheet = Image.new("RGB", (CW * len(head), (CH + PAD) * len(specs)), "white")
    d = ImageDraw.Draw(sheet)
    for ri, sp in enumerate(specs):
        key, fi = sp.split(":"); fi = int(fi)
        g0 = frames_for(key, GAPS[0])
        cells = [cell(g0["ours"][fi], True, "l"), cell(g0["ours"][fi], True, "r")]
        for gp in GAPS:
            gg = frames_for(key, gp)
            if fi not in gg["ss"]:
                raise SystemExit(f"{key} {fi} missing at g{gp}; pick one present at every rung")
            cells.append(cell(gg["ss"][fi], False))
        y = ri * (CH + PAD)
        d.text((6, y + 7), f"{key}  {fi:06d}", fill="black")
        for ci, c in enumerate(cells):
            d.text((ci * CW + 170, y + 7), head[ci], fill=(150, 0, 0))
            sheet.paste(c, (ci * CW, y + PAD))
    sheet.save(out); print(out, sheet.size)
