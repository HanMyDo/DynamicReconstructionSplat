"""The TUM pose-association parsers, with NOTHING heavy behind them.

WHY THIS FILE EXISTS. These three functions are the canonical definition of which
frames survive pose association, and the analysis tools need exactly that definition
-- re-deriving it is how the pairing bug happened in the first place. But they live
in `train_temporal_gaussian_head.py`, and importing that module pulls in
AnySplat -> Encoder -> jaxtyping -> torch. On Nov 29 that cost a submission: the
ladder computes `--batch_phase` by running `tools/assoc_phase.py` at submit time,
the shell had the base conda env, the import died on `No module named 'jaxtyping'`,
and all twelve rows were reported as "NO pairable phase". Reading `rgb.txt` must not
need a GPU training stack.

⚠️ THE BODIES BELOW ARE A VERBATIM MIRROR of `train_temporal_gaussian_head.py`, and
`tests/test_tum_assoc_no_drift.py` FAILS if the two ever differ by so much as a
comment. Do not edit one without the other; the test compares the parsed source, so
a "harmless" tweak to either copy is caught. Pure numpy on purpose -- if you find
yourself adding an import here that is not numpy, the point of the file is gone.

The intended end state is for the training module to import FROM here, leaving one
definition; that edit was deferred because 12 ladder jobs were queued against the
working tree at the time. The drift test already accepts either arrangement.
"""
import numpy as np


def parse_tum_groundtruth(filepath: str) -> dict:
    """
    Parse a TUM-format groundtruth.txt file.

    Each line: timestamp tx ty tz qx qy qz qw
    Poses are camera-to-world.

    Returns:
        dict mapping timestamp (float) -> 4x4 camera-to-world numpy matrix
    """
    poses = {}
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) != 8:
                continue

            timestamp = float(parts[0])
            tx, ty, tz = float(parts[1]), float(parts[2]), float(parts[3])
            qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])

            # Normalize quaternion
            n = np.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
            if n < 1e-10:
                continue
            qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n

            # Quaternion to rotation matrix
            R = np.array([
                [1 - 2*(qy**2 + qz**2),   2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
                [2*(qx*qy + qz*qw),       1 - 2*(qx**2 + qz**2),  2*(qy*qz - qx*qw)],
                [2*(qx*qz - qy*qw),       2*(qy*qz + qx*qw),      1 - 2*(qx**2 + qy**2)]
            ])

            T_c2w = np.eye(4)
            T_c2w[:3, :3] = R
            T_c2w[:3, 3] = [tx, ty, tz]
            poses[timestamp] = T_c2w

    return poses


def parse_tum_rgb_index(filepath: str) -> list:
    """
    Parse a TUM-format rgb.txt index file.

    Each line: timestamp filename

    Returns:
        List of (timestamp, filename) tuples, sorted by timestamp.
    """
    entries = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) != 2:
                continue
            timestamp = float(parts[0])
            filename = parts[1]
            entries.append((timestamp, filename))

    entries.sort(key=lambda x: x[0])
    return entries


def associate_poses_to_frames(
    rgb_entries: list,
    gt_poses: dict,
    max_dt: float = 0.02,
) -> list:
    """
    Associate each RGB frame with the nearest ground truth pose by timestamp.

    Args:
        rgb_entries: List of (timestamp, filename) from rgb.txt
        gt_poses: Dict of timestamp -> 4x4 matrix from groundtruth.txt
        max_dt: Maximum allowed time difference (seconds) for association

    Returns:
        List of (filename, 4x4_matrix) for frames that have a matching pose,
        or (filename, None) if no pose is close enough.
    """
    gt_timestamps = sorted(gt_poses.keys())
    gt_timestamps_np = np.array(gt_timestamps)

    associations = []
    for rgb_ts, rgb_filename in rgb_entries:
        # Find nearest GT timestamp
        idx = np.argmin(np.abs(gt_timestamps_np - rgb_ts))
        dt = abs(gt_timestamps_np[idx] - rgb_ts)

        if dt <= max_dt:
            associations.append((rgb_filename, gt_poses[gt_timestamps[idx]]))
        else:
            associations.append((rgb_filename, None))

    return associations
