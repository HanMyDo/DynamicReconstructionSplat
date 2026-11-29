"""Our render must be scored against the GT of the frame it actually rendered.

THE BUG THIS PINS DOWN (measured Nov 29 2026). `VideoFrameDataset` drops every frame
whose timestamp has no GT pose within max_dt, so window b starts at the b-th
SURVIVING frame -- raw frame b + d, where d is the number dropped at or before it.
`build_movies_comparison.py` read `b{b}` as a RAW index, so it copied our render of
raw frame N next to the GT of raw frame N-d and scored them together. Measured over
the paired range: d = 1 crowd, 1 removing, 2 tum_xyz, 3 tum_halfsphere, and it ran
AGAINST us -- the tum_xyz margin over NeoVerse at 16.5 s went +2.04 -> +4.21 dB.
⚠️ d is NOT the total drop count; crowd drops 2 but the second is past every paired
frame. DROPPED below is this scene's own constant, not a measured one.

TWO SYMPTOMS, TWO CAUSES -- both reproduced below.
  * The published ladder ran windows 0, 5, 10, ... With `--ours_offset HALF` those
    claim exactly the baseline's frames, so the table LOOKED fine while every one of
    our renders sat d frames ahead of its GT (`test_legacy_offset_too_small_...`).
  * Correcting only the offset then paired NOTHING, because our true frames are the
    baseline's grid shifted by d (`test_correcting_only_the_offset_...`). That is the
    `paired 0 frames` we hit on the cluster, and what `--batch_phase` exists to fix.

THE FIX is to stop doing arithmetic: `eval_gaussian_head.py` writes the source stem
into the filename (b{batch}_v{view}_{stem}.png), the baselines are already
pred_{idx}_{stem}.png, and pairing matches stem to stem. The property that matters is
not "the offset is right" but "a wrong offset CANNOT silently shift the GT".
"""
import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "build_movies_comparison.py"
N_RAW, HALF, DROPPED, WSTEP = 40, 16, 2, 5
STEMS = [f"{1548339800 + i * 0.0333:.5f}" for i in range(N_RAW)]
BASE_FRAMES = [16, 21, 26, 31]                  # baseline: start + HALF, start = 0, 5, 10, 15
LADDER_WINDOWS = (0, 5, 10)                     # what --batch_stride 5 processes today
PHASED_WINDOWS = (3, 8, 13)                     # what --batch_phase 3 would process


def _mkscene(tmp, windows, stems_for_ours):
    """A scene where the raw index is READABLE OFF THE PIXELS, so a shift is visible.

    Every image is filled with `raw_index * 5`. Our renders are [GT | pred] composites
    like the real ones, with the right half carrying the index we TRULY rendered:
    window b holds out associated index b + HALF, which is raw b + HALF + DROPPED.
    """
    for d in ("rgb", "base", "ours", "masks"):
        (tmp / d).mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(STEMS):
        Image.fromarray(np.full((8, 8, 3), i * 5, np.uint8)).save(tmp / "rgb" / f"{s}.png")
        Image.fromarray(np.full((8, 8), 255 if i % 2 else 0, np.uint8)).save(tmp / "masks" / f"{s}.png")
    for i in BASE_FRAMES:
        Image.fromarray(np.full((8, 8, 3), i * 5, np.uint8)).save(
            tmp / "base" / f"pred_{i:06d}_{STEMS[i]}.png")
    truth = []
    for b in windows:
        raw = b + HALF + DROPPED
        truth.append(raw)
        comp = np.concatenate([np.full((8, 8, 3), 7, np.uint8),
                               np.full((8, 8, 3), raw * 5, np.uint8)], axis=1)
        tail = f"_{STEMS[raw]}" if stems_for_ours else ""
        Image.fromarray(comp).save(tmp / "ours" / f"b{b:04d}_v{HALF:02d}{tail}.png")
    return truth


def _run(tmp, out, extra=()):
    r = subprocess.run([sys.executable, str(TOOL),
                        "--movies_dir", str(tmp / "base"), "--ours_images", str(tmp / "ours"),
                        "--bonn_rgb", str(tmp / "rgb"), "--mask_dir", str(tmp / "masks"),
                        "--out", str(out), *extra],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def _triples(out):
    """(raw index from the filename, GT index, our index, baseline index) per pair."""
    rows = []
    for f in sorted(glob.glob(os.path.join(out, "gt", "*.png"))):
        n = os.path.basename(f)
        o = np.array(Image.open(os.path.join(out, "ours", n)).convert("RGB"))
        rows.append((int(n[:-4]),
                     int(np.array(Image.open(f).convert("RGB"))[0, 0, 0]) // 5,
                     int(o[0, o.shape[1] // 2, 0]) // 5,
                     int(np.array(Image.open(os.path.join(out, "movies", n)).convert("RGB"))[0, 0, 0]) // 5))
    return rows


# ---- the fix -----------------------------------------------------------------

def test_stem_pairing_aligns_all_three(tmp_path):
    """GT, our render and the baseline must all be the SAME source frame."""
    truth = _mkscene(tmp_path, PHASED_WINDOWS, stems_for_ours=True)
    # A deliberately WRONG --ours_offset: with stems it must make no difference.
    out = _run(tmp_path, tmp_path / "out", ("--ours_offset", "256"))
    assert "BY STEM" in out
    rows = _triples(tmp_path / "out")
    assert [r[0] for r in rows] == truth, "paired exactly the frames we rendered"
    for name, gt, ours, base in rows:
        assert gt == ours == base == name, f"frame {name}: gt={gt} ours={ours} base={base}"


def test_stem_pairing_skips_frames_we_never_rendered(tmp_path):
    """Raw 16 is in the baseline but not in ours; it must be dropped, not substituted."""
    _mkscene(tmp_path, PHASED_WINDOWS, stems_for_ours=True)
    out = _run(tmp_path, tmp_path / "out")
    assert "paired 3 frames" in out and "SKIPPED 1" in out
    assert not (tmp_path / "out" / "gt" / "000016.png").exists()


def test_masks_follow_the_stem_too(tmp_path):
    """The dyn/static split must be masked with the PAIRED frame's mask, not frame i's."""
    _mkscene(tmp_path, PHASED_WINDOWS, stems_for_ours=True)
    _run(tmp_path, tmp_path / "out")
    for f in sorted(glob.glob(str(tmp_path / "out" / "mask" / "*.png"))):
        raw = int(os.path.basename(f)[:-4])
        want = 255 if raw % 2 else 0
        assert int(np.array(Image.open(f))[0, 0]) == want, f"mask for {raw} is the wrong frame's"


# ---- the two symptoms, so a regression is recognisable -----------------------

def test_legacy_offset_too_small_shifts_the_gt(tmp_path):
    """THE PUBLISHED BUG: a plausible table in which every GT is DROPPED frames behind.

    This is why it survived so long -- the pair count is full and nothing complains.
    """
    _mkscene(tmp_path, LADDER_WINDOWS, stems_for_ours=False)
    out = _run(tmp_path, tmp_path / "out", ("--ours_offset", str(HALF)))
    assert "BY STEM" not in out
    rows = _triples(tmp_path / "out")
    assert [r[0] for r in rows] == [b + HALF for b in LADDER_WINDOWS]
    for name, gt, ours, base in rows:
        assert gt == base == name                     # GT follows the baseline's index
        assert ours == name + DROPPED                 # our render is DROPPED frames ahead


def test_correcting_only_the_offset_pairs_nothing(tmp_path):
    """THE CLUSTER SYMPTOM: the honest offset has no partners on the baseline's grid.

    Our true frames are the baseline's grid plus DROPPED, and both sides subsample by
    WSTEP, so the corrected sets are disjoint. Fixing the index arithmetic alone is not
    enough; the run has to be re-rendered at the matching `--batch_phase`.
    """
    _mkscene(tmp_path, LADDER_WINDOWS, stems_for_ours=False)
    out = _run(tmp_path, tmp_path / "out", ("--ours_offset", str(HALF + DROPPED)))
    assert "paired 0 frames" in out
    assert not list((tmp_path / "out" / "gt").glob("*.png"))


def test_phase_shift_makes_the_grids_meet_again(tmp_path):
    """--batch_phase (WSTEP - DROPPED) puts our held-out frames back on the grid.

    Shown on the LEGACY naming on purpose: the phase and the stem are independent
    fixes, and this is the one that recovers the pairable frames.
    """
    truth = _mkscene(tmp_path, PHASED_WINDOWS, stems_for_ours=False)
    out = _run(tmp_path, tmp_path / "out", ("--ours_offset", str(HALF + DROPPED)))
    assert "paired 3 frames" in out
    rows = _triples(tmp_path / "out")
    assert [r[0] for r in rows] == truth
    for name, gt, ours, base in rows:
        assert gt == ours == base == name


def test_disjoint_stems_report_zero_not_a_plausible_table(tmp_path):
    """With stems, the wrong phase is LOUD rather than silently off by DROPPED."""
    _mkscene(tmp_path, LADDER_WINDOWS, stems_for_ours=True)
    out = _run(tmp_path, tmp_path / "out")
    assert "paired 0 frames" in out and "⛔" in out
    assert not list((tmp_path / "out" / "gt").glob("*.png"))
