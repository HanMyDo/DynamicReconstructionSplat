# The cost axis

Measured for the thesis's comparison chapter, Dec 3 2026.

## Why this axis exists

Against per-scene-optimized methods we cannot win a quality argument and should not
try: they fit each scene for thousands of steps and we do a single forward pass. The
positioning decision already taken is to **compare those methods on cost only**, and
to own the number nobody publishes — Ground4D runs essentially our stage 1 and then
10k per-scene optimization steps, and never reports what its initialization renders
at on its own. That number is our contribution's natural home.

⚠️ This file separates what we **measured** from what needs a **citation**. Do not
let the two blur together in the writing.

## Measured: wall clock on our own hardware

Same node (hex-4gpu, one card), same sequences, same protocol: nf32 at stride 1, 60
windows per sequence, held-out-frame reconstruction. Our arm renders all 32 views of
each window (`--eval_loo`); both baselines render the one held-out frame per window.
Timings are whole-job elapsed, so each includes its own one-time model load.

| method | s / window | views per window | s / rendered view | sequences |
|---|---|---|---|---|
| **ours** | **30.30** | 32 | **0.95** | 4 |
| NeoVerse | 2.66 | 1 | 2.66 | 6 |
| MoVieS | 4.66 | 1 | 4.66 | 6 |

Spread is small: ours 25.6–32.7 s/window, NeoVerse 2.63–2.68, MoVieS 4.63–4.70.

### ⛔ How to read this honestly

1. **Per reconstruction we are the slowest of the three** — 11× NeoVerse, 6.5×
   MoVieS. State this plainly; it is the number a sceptical reader will compute.
2. **The 0.95 s/view figure is the flattering unit** and must not lead. It is lower
   only because one reconstruction serves 32 held-out views while theirs serves one.
   It is a fair number for "cost of rendering a whole window", not for "our method is
   faster".
3. ⇒ **We have no speed advantage over feed-forward peers.** The cost argument is not
   against NeoVerse and MoVieS at all. Do not make it there.

## Needs a citation — fill from the papers, do not estimate

The real cost claim is categorical, not a stopwatch: what the method *requires*.

| method | per-scene optimization | task-specific training | reported per-scene cost |
|---|---|---|---|
| **ours** | **none** | **none** (frozen VGGT + AnySplat + RAFT + SAM 2) | n/a — single forward pass |
| Ground4D | 10k steps | — | ⬜ fill from paper |
| NeoVerse | none | trained feed-forward | ⬜ fill from paper |
| MoVieS | none | trained feed-forward | ⬜ fill from paper |
| per-scene 4DGS family | yes | — | ⬜ fill from paper |

⚠️ Our row's "none" is the whole claim and it is exact: no per-scene fitting, no
test-time optimization, and no training of the dynamics mechanism. Every component is
used frozen and off the shelf. That is verifiable from the code and needs no number.

## The sentences to write

> Against feed-forward peers we hold no runtime advantage: a window costs us 30 s
> against 2.7 s for NeoVerse and 4.7 s for MoVieS on identical hardware. The cost
> argument is made against per-scene-optimized methods instead, and it is categorical
> rather than a matter of degree — our pipeline performs no per-scene optimization at
> all, so the comparison is between a single forward pass and a fitting procedure.

> Ground4D is the closest relative: its first stage is essentially our pipeline,
> followed by 10k per-scene optimization steps. It does not report what that
> initialization renders at on its own. Our results are a measurement of exactly that
> quantity.

## Traps

- ⛔ **No baseline-shopping.** Adding a weaker competitor to win a row is not a
  contribution, and it is the move this chapter is structured to avoid.
- ⛔ **Do not claim a speed win.** See reading note 3.
- ⚠️ The 30 s includes RAFT tracking and mask loading, which the baselines do not do.
  That is a true cost of our method, not an unfairness to correct for.
- ⚠️ These are *evaluation harness* timings, not optimized inference. They are fair
  for a relative comparison on the same harness and should not be quoted as the
  method's achievable throughput.
