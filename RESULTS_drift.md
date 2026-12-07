# Temporal drift: which frame did each method actually draw?

`tools/drift_check.py`. For every shared held-out frame, search raw frames in
`[i-45, i+45]` for the one the render best matches (MAE at 80x60 — we are naming
a timestep, not scoring quality) and report:

- **|drift|** median `|drew - asked|` in frames
- **signed** median signed drift, and **pos** the share of moved frames that are
  positive. ⭐ This separates the two explanations: a *constant signed* offset
  would be an **indexing bug in our pairing**; a signed median at 0 with a wide
  `|drift|` is the method's own reconstruction wandering.
- **WRONG** share of frames that are a clean render of *another* moment — best
  match elsewhere **and** at least 1.8x better there than at the frame asked for.
  `moved` alone is weak (a soft render wanders a frame and means nothing);
  **WRONG is the diagnostic column.**

⚠️ `mae@asked` is a low-resolution sanity number, **not a result**. The scoring
tables stay the record.

## Ladder grid — 420 frames, 8 sequences

| arm | \|drift\| | signed | moved | **WRONG** |
|---|---|---|---|---|
| ours | 0 | +0.0 | 35.2% | **2.1%** |
| vanilla | 0 | +0.0 | 49.3% | 1.4% |
| 4DGT | 1 | +0.0 | 64.8% | 2.6% |
| **NeoVerse** | **2** | **+0.0** | **86.4%** | **13.6%** |
| MoVieS | 0 | +0.0 | 49.3% | 1.2% |

**MoVieS is temporally faithful.** **NeoVerse wanders ~2 frames** and renders
another moment on 13.6% of frames — present in 6 of 8 sequences (tum_xyz 23.7%,
removing_non 19.1%, removing 18.6%, tum_halfsphere 18.6%, moving_obs 16.7%,
crowd 6.8%) and absent on crowd2 and crowd3.

⚠️ **Its signed median is +0.0 with 47.4% of moves positive ⇒ symmetric wander,
NOT an off-by-N in our pairing.** NeoVerse's published numbers stand.

## cmp8 grid — StreamSplat, the same frames at four anchor spacings

| arm | g16 (0.27 s) | g32 (0.53 s) | g64 (1.07 s) | g128 (2.13 s) |
|---|---|---|---|---|
| **StreamSplat \|drift\|** | 1 | 4 | 13 | **26** |
| **StreamSplat WRONG** | 11.5% | 26.2% | 58.1% | **67.7%** |
| StreamSplat moved | 76.8% | 93.2% | 99.5% | 99.7% |
| ours (control) | 1.9% | 1.8% | 1.8% | 1.8% |
| vanilla (control) | 1.4% | 1.3% | 1.3% | 1.3% |
| 4DGT (control) | 3.0% | 2.9% | 3.1% | 3.1% |

⭐⭐ **The three control arms do not move at all across the four runs** — same
frames, same code, only StreamSplat's gap changes. That is the internal control
that makes the StreamSplat column a measurement rather than an artefact.

Signed median stays ~0 (+3 at g128, 53% positive) ⇒ symmetric again, so this is
not an extraction offset either. It was separately ruled out three ways:

1. every `cmp_ss/<key>_g<G>/gt/<i>.png` is byte-equal to raw frame `i`;
2. the render videos are 1:1 with source frames — length `floor((N-1)/G)*G+1`,
   truncated at the last anchor, never resampled;
3. ⭐⭐ **the anchors, which were INPUTS, reconstruct at MAE 2.4–3.3 and match
   their own index at every gap**, so the video is aligned.

## What this says
At 2.13 s StreamSplat's median temporal error is **26 frames (~0.87 s at 30 fps)**
and two thirds of its renders are clean images of a different moment. It does not
degrade into blur — it **slips along the trajectory** between distant anchors.
`figures/SS_wrong_moment.png`: `moving_obs 159` draws raw 129, the empty room
before the man walks in.

⛔ Do not write "collapse" or "hallucinate" for StreamSplat. Its renders are
sharp; they are of the wrong time.

## Caveat
`moving_obs` shows elevated WRONG for **every** arm including ours (ours 10.4%,
4DGT 22.9%, NeoVerse 16.7%): the camera sweeps and neighbouring frames resemble
each other, so the test is least discriminative there. Read the 8-sequence means,
not that row.

```
PY=/data/hanmydo/conda/envs/dynrec/bin/python
$PY tools/drift_check.py ladder            # van ours 4DGT NeoVerse MoVieS
$PY tools/drift_check.py cmp8 128          # van ours 4DGT StreamSplat
```
