#!/usr/bin/env python3
"""The controlled ablation: our dynamic handling vs the same system without it.

WHY THIS AND NOT A BASELINE TABLE. Every external comparison (NeoVerse, MoVieS)
confounds the dynamics mechanism with the whole rest of the system -- backbone,
splatting, protocol. This table changes ONE group of flags and holds the sequence,
the windows, the views, the masks and the checkpoint fixed, which is the only
measurement in the project that attributes a number to the mechanism itself. It is
the lead result precisely because it needs no competitor.

⚠️ WINDOW COUNT CHANGES THE ANSWER. The first run of this (`rb`, 20 batches) read
crowd +0.03 dB and looked like a null; at 250 batches (`rb2`) the same arms read
+1.61. A sparse ablation is not a weak version of a dense one, it is a different
number -- so this script REFUSES to emit a row whose two arms disagree about the
window configuration, and prints the per-window n it actually paired.

⚠️ `van` IS NOT ASSUMED. The arm definition is read back out of the two
eval_config.json files and printed above the table, so the document records what was
actually compared rather than what someone remembered configuring.

PAIRING. per_window.json is a list of {window, view, psnr, ssim, lpips}; both arms
scored the same (window, view) grid, so the join is exact and the win rate is a real
per-sample count. psnr_dynamic / psnr_static exist only as run-level means in
metrics.json, so those two columns are differences of means, not paired.

USAGE
  python tools/make_ablation_table.py --tag rb2
  python tools/make_ablation_table.py --tag rb2 --arms ours van --out RESULTS_ablation.md
"""
import argparse
import glob
import json
import os

NICE = {"crowd": "Bonn crowd", "removing": "Bonn removing box", "balloon": "Bonn balloon",
        "synchronous2": "Bonn synchronous2", "sync2": "Bonn synchronous2",
        "rgbd_dataset_freiburg3_walking_xyz": "TUM walking xyz",
        "rgbd_dataset_freiburg3_walking_halfsphere": "TUM walking halfsphere",
        "dynrep_0cde48": "Dynamic Replica 0cde48", "dynrep_216ba3": "Dynamic Replica 216ba3"}
# Changing any of these changes which frames are scored, so the arms must agree.
GRID = ("image_batch_start", "max_image_batches", "batch_stride", "frame_stride",
        "num_frames", "image_views", "image_size", "eval_loo", "dyn_mask_dir")


def load(d):
    cfg = json.load(open(os.path.join(d, "eval_config.json")))["argv"]
    met = json.load(open(os.path.join(d, "metrics.json")))
    pw = {(r["window"], r["view"]): r for r in json.load(open(os.path.join(d, "per_window.json")))}
    return cfg, met, pw


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--tag", default="rb2")
    ap.add_argument("--arms", nargs=2, default=["ours", "van"],
                    help="treatment then control; deltas are treatment MINUS control")
    ap.add_argument("--out", default="RESULTS_ablation.md")
    args = ap.parse_args()
    A, B = args.arms

    pre = os.path.join(args.root, f"output_probe_frozen_{A}_")
    suf = f"_{args.tag}"
    seqs = sorted(d[len(pre):-len(suf)] for d in glob.glob(pre + "*" + suf))
    if not seqs:
        raise SystemExit(f"no {A} runs for tag {args.tag} under {args.root}")

    rows, skipped, armdiff = [], [], None
    for s in seqs:
        da = os.path.join(args.root, f"output_probe_frozen_{A}_{s}{suf}")
        db = os.path.join(args.root, f"output_probe_frozen_{B}_{s}{suf}")
        if not os.path.isdir(db):
            skipped.append((s, f"no {B} arm")); continue
        ca, ma, pa = load(da)
        cb, mb, pb = load(db)
        bad = [k for k in GRID if ca.get(k) != cb.get(k)]
        if bad:
            skipped.append((s, "arms disagree on " + ", ".join(bad))); continue
        if armdiff is None:
            armdiff = {k: (ca.get(k), cb.get(k)) for k in sorted(set(ca) | set(cb))
                       if ca.get(k) != cb.get(k) and k != "output_dir"}

        keys = sorted(set(pa) & set(pb))
        if not keys:
            skipped.append((s, "no common (window, view) samples")); continue
        d_psnr = [pa[k]["psnr"] - pb[k]["psnr"] for k in keys]
        d_ssim = [pa[k]["ssim"] - pb[k]["ssim"] for k in keys]
        d_lpip = [pa[k]["lpips"] - pb[k]["lpips"] for k in keys]
        mean = lambda v: sum(v) / len(v)
        rows.append({
            "seq": s, "n": len(keys),
            "windows": len({w for w, _v in keys}),
            "psnr": mean(d_psnr), "ssim": mean(d_ssim), "lpips": mean(d_lpip),
            "dyn": ma["psnr_dynamic"] - mb["psnr_dynamic"],
            "sta": ma["psnr_static"] - mb["psnr_static"],
            "wins": sum(x > 0 for x in d_psnr),
        })

    L = [f"# Ablation: `{A}` minus `{B}`  (tag `{args.tag}`)", "",
         "One system, one group of flags switched off. Sequence, windows, views, masks",
         "and weights are identical between the two arms; the join is per (window, view),",
         "so `n` is a real paired-sample count and the win rate is exact.", "",
         "⚠️ `dynamic` and `static` are differences of run-level means (they are not in",
         "per_window.json), so they carry no win rate. For LPIPS, negative favours "
         f"`{A}`.", ""]
    if armdiff:
        L += [f"## What `{B}` actually is", "",
              f"| flag | `{A}` | `{B}` |", "|---|---|---|"]
        L += [f"| `{k}` | `{v[0]!r}` | `{v[1]!r}` |" for k, v in armdiff.items()]
        L += [""]
    L += ["## Results", "",
          "| sequence | windows | n | overall | dynamic | static | SSIM | LPIPS | win rate |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {NICE.get(r['seq'], r['seq'])} | {r['windows']} | {r['n']} | "
                 f"{r['psnr']:+.2f} | {r['dyn']:+.2f} | {r['sta']:+.2f} | "
                 f"{r['ssim']:+.4f} | {r['lpips']:+.4f} | {r['wins']}/{r['n']} |")
    if rows:
        m = lambda k: sum(r[k] for r in rows) / len(rows)
        pos = sum(r["psnr"] > 0 for r in rows)
        L.append(f"| **mean** | | | **{m('psnr'):+.2f}** ({pos}/{len(rows)}) | "
                 f"**{m('dyn'):+.2f}** | {m('sta'):+.2f} | {m('ssim'):+.4f} | "
                 f"{m('lpips'):+.4f} | "
                 f"{sum(r['wins'] for r in rows)}/{sum(r['n'] for r in rows)} |")
    L.append("")
    if skipped:
        L += ["## Skipped", ""] + [f"- `{s}`: {why}" for s, why in skipped] + [""]

    out = os.path.join(args.root, args.out)
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
