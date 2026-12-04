# `--src_window_dyn` at nf32: the flag is subsumed, not tuned

`KSWEEP=1 TAGP=sw ./chain_ablation.sh`, 4 Dec 2026, crowd and TUM walking xyz,
K ∈ {4, 6, 8, 12}, **50 windows × 32 views = 1600 paired samples per arm**, span
8.3 s (`frame_stride 8`, `num_frames 32`). Each arm is the adopted configuration `F`
with only `--src_window_dyn` substituted; `k8` reconstructs `F` byte-for-byte and so
doubles as a replication check.

## Why this was run

`--src_window_dyn 4` was adopted at **nf16** (`result-src-window-sweep`, commit
`a302ab3`): clipping the movers' source window bought crowd +1.19 psnr / +2.66
static, 2/2, with the renders agreeing. Commit `84f74cd` ("the nf32 horizon ladder,
matched inputs", 27 Nov) then silently rescaled it **4 → 8** — the same *fraction* of
a 32-frame window as 4 was of a 16-frame one. Plausible, never measured. It was the
only flag in `F` carried to nf32 without a measurement behind it, so every nf32
number rested on an untested assumption.

## Results — each arm minus `k8` (= `F`)

| K | overall | dynamic | static | SSIM | LPIPS | samples differing |
|---|---|---|---|---|---|---|
| 4 | −0.01 (0/2) | −0.02 | −0.01 | −0.0001 | −0.0001 | 1556/3200 |
| 6 | +0.01 (1/2) | +0.01 | −0.01 | +0.0001 | −0.0001 | 1637/3200 |
| 12 | +0.02 (2/2) | +0.01 | +0.00 | +0.0001 | +0.0001 | 1769/3200 |

Tripling the window moves overall PSNR by 0.03 dB and SSIM by 0.0004. Against a
measured noise floor of 0.0064 dB these are not all ties, but nothing here is within
two orders of magnitude of any effect we act on (the mask change was +0.54, the
density change +3.6).

## Why it is flat: `--dyn_nearest_source 4` subsumes it

The two flags restrict the same thing, and in `F` the stricter one always wins:

* `--dyn_nearest_source 4` keeps, for each target view *j*, the **4 temporally
  nearest source frames** ranked by |x − j| with *j* excluded
  (`decoder_splatting_cuda.py:395`). In the interior of a 32-frame window that is
  {j−2, j−1, j+1, j+2}, so **|fidx − j| ≤ 2**, rising to ≤ 4 only at the two edge
  views.
* `--src_window_dyn K` keeps sources with **|fidx − j| ≤ K**
  (`decoder_splatting_cuda.py:245`).

So for **any K ≥ 4** the window is a strictly weaker constraint than nearest-4 and
never binds. K would have to be ≤ 3 to change which sources a mover is built from.

The residual, non-zero differences come from the one population nearest-source does
*not* touch. `--dyn_nearest_scope` defaults to `flow`, so nearest-source restricts
only the **flow-supported** Gaussians — the genuine mover — and leaves every
unsupported one alone, deliberately, because our masks over-flag and dropping those
punches holes in walls. Those unsupported Gaussians are still dynamic-flagged, so
they still feel `src_window_dyn`, and they are rendered at quarter weight
(`--dyn_unsup_gain 0.25`). A ±0.03 dB effect from a quarter-opacity population of
mask false positives is exactly the right order of magnitude.

## Consequences

1. ⭐ **The silent 4 → 8 rescale was harmless.** No published nf32 number is
   affected, because no value in [4, ∞) changes the mover's reconstruction. The
   audit item is closed; `F` stays at 8.
2. ⭐⭐ **`--src_window_dyn` is a dead flag in the adopted configuration at nf32.**
   The nf16 result that justified it is correct but **superseded**:
   `--dyn_nearest_source 4` was adopted later and does the same job harder, on the
   population that matters. Do not present the source window as a contributing
   component of the method — it earns nothing in `F` as shipped.
3. ⚠️ **It redistributes credit inside the component ablation.** The "copy
   reduction" half of the matched pair (`RESULTS_ablation_components.md`) is
   `--dyn_nearest_source 4` **alone**; `--src_window_dyn 8` rides along contributing
   nothing. The pair is still a pair — copy reduction ↔ opacity restoration — but it
   is a two-flag pair, not a four-flag one.

## Open, cheap, not run

K ∈ {0, 2} would turn "effectively inert" into "measured inert": **K = 0** switches
the window off for movers entirely (isolating the unsupported population's
contribution), **K = 2** is the only setting tighter than nearest-4 and so the only
one that can still bind. Two arms × two sequences ≈ 1.2 h. Worth it only if the
write-up needs the flag's inertness stated as a measurement rather than derived from
the two code paths above.
