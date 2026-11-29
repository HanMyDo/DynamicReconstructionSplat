"""`tools/tum_assoc.py` must stay the same definition as the training module's.

WHY A TEST AND NOT A COMMENT. The pairing bug cost a published ladder because an
analysis tool and the data loader disagreed about which frames exist. The fix was to
make the tools use the loader's OWN helpers -- but importing them drags in
AnySplat -> jaxtyping -> torch, which broke submission from a plain shell. So the
helpers are mirrored into a numpy-only leaf module, and this test is what makes the
mirror trustworthy: it compares the parsed source of both copies and fails on any
difference, down to a comment.

It accepts BOTH arrangements on purpose:
  * the training module still defines the functions  -> the texts must be identical;
  * the training module imports them from the leaf   -> there is only one copy, done.
The second is the intended end state. The first is where we are, because the edit was
deferred while ladder jobs were queued against the working tree.

Runs without torch, numpy only -- it has to, or it could not guard what it guards.
"""
import ast
import os
import sys
import textwrap

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(REPO, "tools")
sys.path.insert(0, TOOLS)

LEAF = os.path.join(TOOLS, "tum_assoc.py")
TRAIN = os.path.join(REPO, "train_temporal_gaussian_head.py")
NAMES = ("parse_tum_groundtruth", "parse_tum_rgb_index", "associate_poses_to_frames")


def _functions(path):
    """name -> exact source text, for every top-level function in `path`."""
    src = open(path).read()
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = "".join(lines[node.lineno - 1:node.end_lineno])
    return out, tree


def _imports_leaf(tree, name):
    """Does this module import `name` from the leaf, rather than defining it?"""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("tum_assoc"):
            if any(a.name == name for a in node.names):
                return True
    return False


def test_leaf_imports_nothing_heavy():
    """The whole point of the leaf is that reading rgb.txt needs no GPU stack.

    An import of torch/jaxtyping/the repo here would quietly restore the failure this
    file exists to prevent: `tools/assoc_phase.py` runs at SUBMIT time, and when its
    import died the ladder reported "NO pairable phase" for all twelve rows and
    submitted nothing. numpy is the only dependency allowed.
    """
    _, tree = _functions(LEAF)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            mods.add((node.module or "").split(".")[0])
    assert mods <= {"numpy"}, f"leaf module grew non-numpy imports: {sorted(mods - {'numpy'})}"


@pytest.mark.parametrize("name", NAMES)
def test_leaf_defines_it(name):
    leaf, _ = _functions(LEAF)
    assert name in leaf, f"{name} missing from tools/tum_assoc.py"


@pytest.mark.parametrize("name", NAMES)
def test_no_drift_from_the_training_module(name):
    """Identical text, or no second copy at all. Nothing in between."""
    leaf, _ = _functions(LEAF)
    train, train_tree = _functions(TRAIN)
    if name not in train:
        assert _imports_leaf(train_tree, name), (
            f"{name} is neither defined in train_temporal_gaussian_head.py nor imported "
            f"from tools/tum_assoc.py. Something deleted the canonical copy without "
            f"redirecting to the mirror.")
        return
    assert train[name] == leaf[name], (
        f"{name} has DRIFTED between train_temporal_gaussian_head.py and "
        f"tools/tum_assoc.py. The analysis tools would then disagree with the data "
        f"loader about which frames exist, which is exactly the pairing bug. Make the "
        f"two texts identical, or delete the training module's copy and import from "
        f"the leaf.")


# ---------------------------------------------------------------------------
# What the pairing actually depends on: a DROPPED MIDDLE FRAME shifts every
# later index. These cases are the mechanism behind --batch_phase.
# ---------------------------------------------------------------------------

def _seq(tmp_path, rgb_ts, pose_ts):
    root = tmp_path / "seq"
    (root / "rgb").mkdir(parents=True)
    names = []
    for t in rgb_ts:
        n = f"{t:.6f}.png"
        names.append(n)
        (root / "rgb" / n).write_bytes(b"")
    (root / "rgb.txt").write_text(
        "# color images\n" + "".join(f"{t:.6f} rgb/{t:.6f}.png\n" for t in rgb_ts))
    (root / "groundtruth.txt").write_text(
        "# ground truth\n" + "".join(f"{t:.6f} 0 0 0 0 0 0 1\n" for t in pose_ts))
    return root, names


def _assoc2raw(root):
    """The mapping the tools build: filtered position -> raw position."""
    from tum_assoc import (associate_poses_to_frames, parse_tum_groundtruth,
                           parse_tum_rgb_index)
    raw = sorted(os.listdir(os.path.join(str(root), "rgb")))
    pos = {n: i for i, n in enumerate(raw)}
    assoc = associate_poses_to_frames(parse_tum_rgb_index(str(root / "rgb.txt")),
                                      parse_tum_groundtruth(str(root / "groundtruth.txt")))
    return [pos[os.path.basename(str(fn))] for fn, p in assoc if p is not None]


def test_a_dropped_middle_frame_shifts_every_later_index(tmp_path):
    """Frame 1 has no pose within 20 ms, so filtered index 1 IS raw frame 2.

    This single off-by-one, applied to a window index, is what scored our renders
    against a GT one frame behind.
    """
    root, _ = _seq(tmp_path, [0.0, 0.1, 0.2, 0.3], [0.005, 0.205, 0.305])
    assert _assoc2raw(root) == [0, 2, 3]


def test_drift_is_a_step_function_not_the_total_drop_count(tmp_path):
    """Two drops, but the second is past the region of interest.

    crowd drops 2 of 928 frames and its drift over the paired range is 1, not 2 --
    which is why the phase has to be measured per sequence instead of read off the
    "Associated N/M" line.
    """
    root, _ = _seq(tmp_path, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
                   [0.005, 0.205, 0.305, 0.505])
    a2r = _assoc2raw(root)
    assert a2r == [0, 2, 3, 5]
    drift = [r - i for i, r in enumerate(a2r)]
    assert drift == [0, 1, 1, 2]          # steps up, and 1 over the middle region


def test_no_pose_file_means_identity(tmp_path):
    """A sequence without rgb.txt/groundtruth.txt needs no correction at all."""
    root, _ = _seq(tmp_path, [0.0, 0.1, 0.2], [0.005, 0.105, 0.205])
    assert _assoc2raw(root) == [0, 1, 2]


def test_the_docstring_promise_holds_for_a_long_run(tmp_path):
    """Every frame associated -> the phase correction is a no-op, and must be."""
    ts = [i / 30.0 for i in range(50)]
    root, _ = _seq(tmp_path, ts, ts)
    assert _assoc2raw(root) == list(range(50))
