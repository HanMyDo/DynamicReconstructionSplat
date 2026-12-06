#!/usr/bin/env python3
"""Fetch the handheld (camera 0) RGB stream of DyCheck iPhone scenes.

WHY NOT rclone. The documented route is `scripts/download_iphone_dataset.sh
<DRIVE_NAME>`, which needs an rclone remote with Google OAuth. The release
folder is world-readable, so the files can be pulled anonymously instead, and
no credentials have to live on the cluster.

WHY ONLY CAMERA 0. Each multi-camera scene ships three streams: `0_*` is the
hand-held moving phone (the monocular training stream, 426-472 frames) and
`1_*`/`2_*` are the two static validation cameras. We reconstruct from the
moving one. We also skip depth/ (LiDAR .npy, the bulk of the 28 GB) and the
per-frame camera/*.json, because our pipeline estimates its own poses -- GT
poses measured WORSE than VGGT's own. One camera json is kept so the
intrinsics can be read off.

Writes <out>/<scene>/rgb/%06d.png, flat, which is the layout the mask
precompute and the probe both expect.

⚠️ FRAMES ARE RENAMED. DyCheck names them `0_00000.png`, but our stem-based
pairing and assoc_phase.py read the stem as an integer frame index, so a stem
with an underscore breaks them silently. Frames are written as a zero-padded
6-digit index in capture order and `frame_map.txt` records the original name
against the new one, so nothing is lost.
"""
import argparse
import importlib
import os
import sys
import time

import requests

SCENES = {
    "apple": "1MjRhPYR26duqA9GtIasAlZpf3-DglD0U",
    "backpack": "1SkxKuYoI5PkJwJ81YQsiXjtOSPPY8UfC",
    "block": "1BOGNIhjk2GV58L04Rcb_ApK1sMoxrzhH",
    "creeper": "18xuAErpRdnluu5igCM5DPRpNtA3Ezpkc",
    "handwavy": "1tsUBSaUTNRaWjANjyXYavbfVBZhhEbXz",
    "haru-sit": "1COqFLfl2VnWlVIhLgqj7yEanTF3K6HvP",
    "mochi-high-five": "1UdiWbXppp2IjVyBMHr33zzpOxmyb8KV8",
    "paper-windmill": "1RRaur0RbqjZz1uFm44TKS9zLaC4wOHvI",
    "pillow": "1sX4CUnED6CwS_NGXGPq_Idc3qpcnKcX-",
    "space-out": "18M5kTBYBj09Lupujhcym7zgbd82Pc-4s",
    "spin": "1SzOkb_r32-1Jvi4lewwI7hEVcbT8c1Tp",
    "sriracha-tree": "1eB15zEt-BwNK1iERki1kblxGf3-1mzmt",
    "teddy": "1sOJ8Gi3e5OijbnNIkJOqo-wU5L7Kcws0",
    "wheel": "1Q72ElRFTD7swHnv4mPrz8pssUAmYBXU7",
}

_df = importlib.import_module("gdown.download_folder")
_parse = getattr(_df, "_parse_embedded_folder_view")
_sess = requests.session()
_sess.headers.update({"User-Agent": "Mozilla/5.0"})


def children(folder_id, tries=4):
    for k in range(tries):
        try:
            return _parse(sess=_sess, folder_id=folder_id, verify=True, timeout=60)[1]
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))
    return []


def fetch(file_id, dest, tries=4):
    import gdown
    for k in range(tries):
        try:
            gdown.download(id=file_id, output=dest, quiet=True)
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                return True
        except Exception:
            pass
        time.sleep(2 * (k + 1))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True, help=f"from {sorted(SCENES)}")
    ap.add_argument("--out", default=os.path.expanduser("~/data/dycheck"))
    ap.add_argument("--scale", default="2x", help="2x is ~360x480; 1x is the full res")
    ap.add_argument("--camera", default="0", help="0 = the hand-held stream")
    args = ap.parse_args()

    for scene in args.scenes:
        if scene not in SCENES:
            sys.exit(f"unknown scene {scene!r}; have {sorted(SCENES)}")
        root = os.path.join(args.out, scene)
        rgb_out = os.path.join(root, "rgb")
        os.makedirs(rgb_out, exist_ok=True)

        top = children(SCENES[scene])
        rgb = [i for i, n, _ in top if n == "rgb"]
        if not rgb:
            print(f"{scene}: no rgb/ folder, skipping")
            continue
        scales = children(rgb[0])
        pick = [i for i, n, _ in scales if n == args.scale]
        if not pick:
            print(f"{scene}: no {args.scale} scale, have {[n for _, n, _ in scales]}")
            continue

        files = [(i, n) for i, n, _ in children(pick[0])
                 if n.startswith(args.camera + "_") and n.endswith(".png")]
        files.sort(key=lambda t: t[1])
        print(f"{scene}: {len(files)} frames on camera {args.camera} ({args.scale})")

        done = 0
        mapping = []
        for idx, (fid, name) in enumerate(files):
            newname = f"{idx:06d}.png"
            mapping.append(f"{newname}\t{name}")
            dest = os.path.join(rgb_out, newname)
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                done += 1
                continue
            if fetch(fid, dest):
                done += 1
            else:
                print(f"  FAILED {name}")
            if done % 50 == 0:
                print(f"  {done}/{len(files)}", flush=True)
        with open(os.path.join(root, "frame_map.txt"), "w") as fh:
            fh.write("\n".join(mapping) + "\n")

        # one camera json, purely to read intrinsics off
        cam = [i for i, n, _ in top if n == "camera"]
        if cam:
            cj = [(i, n) for i, n, _ in children(cam[0]) if n.startswith(args.camera + "_")]
            if cj:
                cj.sort(key=lambda t: t[1])
                os.makedirs(os.path.join(root, "camera"), exist_ok=True)
                fetch(cj[0][0], os.path.join(root, "camera", cj[0][1]))
        print(f"{scene}: {done}/{len(files)} frames in {rgb_out}")


if __name__ == "__main__":
    main()
