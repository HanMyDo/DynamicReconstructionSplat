"""GT | vanilla | ours | 4DGT | StreamSplat sheets on the cmp8 grid.

⚠️ WHY NeoVerse AND MoVieS ARE NOT HERE. They are evaluated on the
phase-aligned ladder grid (held-out ...168,173,178) and this one holds out
...139,144,149. The two share ZERO frames, so no single panel can contain all
four peers; put those two in their own sheet at the same sequence.

⚠️ StreamSplat renders 16:9 (512x288) and everything else is 4:3. It is
LETTERBOXED into the cell rather than stretched, so each method is shown at its
own aspect. Its `g<N>` is a gap in frames of a 60 fps render: g16 = 0.27 s,
g128 = 2.13 s. g128 is its LONGEST rung and the one past the crossing point --
at g16 StreamSplat beats us. Always print the gap in the caption.

usage: make_fiveway_panel.py <gap> <out.png> <seq:frame> [<seq:frame> ...]
"""
import os, glob, sys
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
GAP = sys.argv[1]; OUT = sys.argv[2]; SPEC = sys.argv[3:]

def cell(im, fit=False):
    if not fit:
        return im.resize((CW, CH), Image.BILINEAR)
    w, h = im.size
    nh = round(CH * (h / w) * (CW / CH) / (CW / CH))
    nh = round(CW * h / w)
    c = Image.new("RGB", (CW, CH), (235, 235, 235))
    c.paste(im.resize((CW, nh), Image.BILINEAR), (0, (CH - nh) // 2))
    return c

def half(p, side):
    im = Image.open(p).convert("RGB"); w, h = im.size
    return im.crop((0, 0, w // 2, h)) if side == "l" else im.crop((w // 2, 0, w, h))

rows, labels = [], []
for s in SPEC:
    key, fi = s.split(":"); fi = int(fi)
    seq, root = SEQ[key]
    fr = sorted(glob.glob(f"{root}/{seq}/rgb/*.png"))
    idx = {os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(fr)}
    ad = seq.replace("rgbd_bonn_", "")
    g = {}
    for arm in ("van", "ours"):
        for f in glob.glob(f"{ROOT}/output_probe_frozen_{arm}_{ad}_cmp8/images/*.png"):
            if idx[os.path.basename(f)[:-4].split("_")[2]] == fi:
                g[arm] = f
    rows.append([cell(half(g["ours"], "l")), cell(half(g["van"], "r")), cell(half(g["ours"], "r")),
                 cell(Image.open(f"{ROOT}/cmp_4dgt/{key}/movies/{fi:06d}.png").convert("RGB")),
                 cell(Image.open(f"{ROOT}/cmp_ss/{key}_{GAP}/movies/{fi:06d}.png").convert("RGB"), fit=True)])
    labels.append(f"{key}  {fi:06d}")

head = ["GROUND TRUTH", "VANILLA (no dynamics)", "OURS", "4DGT", f"StreamSplat {GAP}"]
sheet = Image.new("RGB", (CW * 5, (CH + PAD) * len(rows)), "white")
d = ImageDraw.Draw(sheet)
for ri, r in enumerate(rows):
    y = ri * (CH + PAD)
    d.text((6, y + 7), labels[ri], fill="black")
    for ci, c in enumerate(r):
        d.text((ci * CW + 150, y + 7), head[ci], fill=(150, 0, 0))
        sheet.paste(c, (ci * CW, y + PAD))
sheet.save(OUT); print(OUT, sheet.size)
