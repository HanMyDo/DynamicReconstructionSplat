"""Which raw frame did each arm ACTUALLY draw? Swept over every shared frame.

Born from the StreamSplat finding: at long baselines it renders a CLEAN image of
a DIFFERENT timestep rather than degrading into blur. That was two anecdotes;
this measures it over whole sequences, and does the same for every other peer, so
"temporally faithful" is a measured property and not a flattering story about us.

METHOD. For an arm's render of held-out frame i, search raw frames in [i-W, i+W]
for the one it best matches (MAE at low resolution -- we are identifying a scene
layout, not scoring quality). Report:
  drift       median |drew - asked|
  moved       %% of frames where the best match is not the frame asked for
  WRONG       %% of frames that are a clean render of ANOTHER moment, i.e. the
              best match is elsewhere AND beats the asked-for frame by >=1.8x.
              `moved` alone is weak -- a blurry render wanders by a frame or two
              and means nothing. WRONG is the diagnostic column.
  mae@asked   mean MAE against the frame it was supposed to draw

⚠️ A low-resolution match is enough to name the timestep and is NOT a quality
metric; never quote mae@asked as a result. The scoring tables stay the record.

usage: drift_check.py ladder [seq ...]        # van ours 4DGT NeoVerse MoVieS
       drift_check.py cmp8 <gap> [seq ...]    # van ours 4DGT StreamSplat
"""
import os, glob, sys
import numpy as np
from PIL import Image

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
R = (80, 60)        # enough to name a timestep, small enough to sweep
W = 45              # search radius in frames
RATIO = 1.8         # how much better the other frame must be to count as WRONG

def armdir(seq): return seq.replace("rgbd_bonn_", "")

def small(p, half=None):
    im = Image.open(p).convert("RGB")
    if half:
        w, h = im.size
        im = im.crop((0, 0, w // 2, h)) if half == "l" else im.crop((w // 2, 0, w, h))
    return np.asarray(im.resize(R, Image.BILINEAR), dtype=np.int16)

def stem_map(d, idx):
    out = {}
    for f in glob.glob(d + "/*.png"):
        parts = os.path.basename(f)[:-4].split("_")
        if len(parts) < 3:          # pre-batch_phase renders carry no stem
            continue
        if parts[2] in idx:
            out[idx[parts[2]]] = f
    return out

def run(grid, gap, only):
    tot = {}
    for key in [k for k in SEQ if k in only]:
        seq, root = SEQ[key]
        fr = sorted(glob.glob(f"{root}/{seq}/rgb/*.png"))
        idx = {os.path.splitext(os.path.basename(p))[0]: i for i, p in enumerate(fr)}
        if grid == "ladder":
            otag = "lad8" if key in NEW_FOUR else "fx8"
            C = "cmp_lad8" if key in NEW_FOUR else "cmp_fx8"
            arms = {"ours": (stem_map(f"{ROOT}/output_probe_frozen_ours_{armdir(seq)}_{otag}/images", idx), "r"),
                    "van": (stem_map(f"{ROOT}/output_probe_frozen_van_{armdir(seq)}_lad8/images", idx), "r"),
                    "4DGT": (flat(f"{ROOT}/cmp_4dgt/{key}_lad8/movies"), None),
                    "NeoVerse": (flat(f"{ROOT}/{C}/{key}_neoverse_s8/movies"), None),
                    "MoVieS": (flat(f"{ROOT}/{C}/{key}_movies_s8/movies"), None)}
        else:
            arms = {"ours": (stem_map(f"{ROOT}/output_probe_frozen_ours_{armdir(seq)}_cmp8/images", idx), "r"),
                    "van": (stem_map(f"{ROOT}/output_probe_frozen_van_{armdir(seq)}_cmp8/images", idx), "r"),
                    "4DGT": (flat(f"{ROOT}/cmp_4dgt/{key}/movies"), None),
                    f"SS g{gap}": (flat(f"{ROOT}/cmp_ss/{key}_g{gap}/movies"), None)}
        common = sorted(set.intersection(*[set(m) for m, _ in arms.values()]))
        if not common:
            print(f"  {key}: no shared frame "
                  + " ".join(f"{a}={len(m)}" for a, (m, _) in arms.items()))
            continue
        lo = max(0, min(common) - W); hi = min(len(fr), max(common) + W + 1)
        ref = np.stack([small(fr[k]) for k in range(lo, hi)])
        for a, (m, half) in arms.items():
            rows = []
            for i in common:
                img = small(m[i], half)
                s, e = max(lo, i - W), min(hi, i + W + 1)
                d = np.abs(ref[s - lo:e - lo] - img).mean(axis=(1, 2, 3))
                j = int(np.argmin(d)) + s
                rows.append((j - i, float(d[j - s]), float(d[i - s])))
            tot.setdefault(a, []).extend(rows)
            report(f"{key:<15}{a:<10}", rows)
    print("\n" + "=" * 74)
    for a, rows in tot.items():
        report(f"{'ALL ' + str(len(set(only))) + ' seqs':<15}{a:<10}", rows)

def flat(d):
    return {int(os.path.basename(f)[:-4]): f for f in glob.glob(d + "/*.png")}

def report(label, rows):
    dr = np.array([r[0] for r in rows]); ed = np.array([r[1] for r in rows])
    ea = np.array([r[2] for r in rows])
    wrong = (dr != 0) & (ed * RATIO < ea)
    # ⭐ SIGNED median separates the two explanations. A CONSTANT signed offset
    # would be an INDEXING BUG in the pairing; a signed median near 0 with a wide
    # |drift| is reconstruction wander. Quote both before blaming a peer.
    mv = dr[dr != 0]
    print(f"{label}n={len(rows):<5} |drift| {np.median(np.abs(dr)):>5.1f}  "
          f"signed {np.median(dr):>+5.1f}  pos {100 * (mv > 0).mean() if len(mv) else 0:>5.1f}%  "
          f"moved {100 * (dr != 0).mean():>5.1f}%  WRONG {100 * wrong.mean():>5.1f}%  "
          f"mae@asked {ea.mean():>5.1f}")

if __name__ == "__main__":
    grid = sys.argv[1]
    gap = int(sys.argv[2]) if grid == "cmp8" else None
    only = (sys.argv[3:] if grid == "cmp8" else sys.argv[2:]) or list(SEQ)
    print(f"grid={grid}" + (f" gap=g{gap}" if gap else "")
          + f"   search +-{W} frames at {R[0]}x{R[1]}, WRONG needs {RATIO}x better elsewhere")
    print(f"{'seq':<15}{'arm':<10}{'':<6}{'':<12}{'':<14}{'':<16}")
    run(grid, gap, only)
