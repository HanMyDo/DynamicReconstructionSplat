# What actually speaks for this method, and how to present it

Written Dec 3 2026, after the ablation, horizon and cost rounds closed.

## The problem this file solves

The last weeks of work produced a long run of null and negative findings — four
oracles null, coverage closed, compositing saturated, tracker negative, no speed
advantage. That is a distorted sample. Those were *probes for further improvement*,
and probes that fail say the method is finished, not that it is bad. The results
that constitute the thesis are almost all positive. They are listed here so the
writing starts from the right impression.

## 1. The strongest result needs no competitor

**The controlled ablation.** One system, one group of flags, everything else held
fixed — the only measurement here that attributes a number to the mechanism itself.

| rung | result |
|---|---|
| 4.1 s, 7 sequences | **+3.39 dB overall, +4.01 dynamic, 7/7 on every metric, 92.5% of 10,016 paired samples** |
| 8.3 s, 4 sequences | +0.77 overall, 3/4 |

+3.39 dB is a large effect, not a marginal one. It is immune to every protocol
objection, because both arms run the same protocol. **This is the lead result and
the thesis should open its results chapter with it**, not with a baseline table.

Supporting, same character: scene-flow handling 5/5 positive; flow-gated compositing
is the mechanism that visibly works; Dynamic Replica **+3.57 dB dynamic**, with gains
that track object travel (1087 px → +3.57, 203 px → +1.50, 50 px → +0.21) — a dose
response, which is much better evidence than a single delta.

## 2. There is a law here, not just a number

The horizon ladder is a *characterization*, and characterizations outlast deltas.

| vs NeoVerse | 1.0 s | 4.1 s | 8.3 s | 12.4 s | 16.5 s |
|---|---|---|---|---|---|
| overall | −0.93 (1/5) | −0.13 (1/3) | **+2.35** (4/4) | **+2.64** (4/4) | **+2.78** (4/4) |

Per-frame win rate climbs monotonically on **every** sequence: crowd 18/59 → 57/59,
halfsphere 22/59 → 59/59, tum_xyz 29/59 → 59/59, removing 15/59 → 42/59.

Two findings make this a contribution rather than a score:
- **The crossing is bracketed** — measured on both sides, not asserted.
- **It is PSNR-specific.** SSIM and LPIPS already favour us 4/4 at 4.1 s. So the
  perceptual crossing happens *earlier* than the PSNR crossing.

The companion law is density: dynamic content needs dense temporal sampling. At 1.0 s
we render **complete, opaque people** — the first in the project — and at 16.5 s they
dissolve. Same axis, both directions, measured.

## 3. The null results are a contribution, not an absence

GT depth, GT masks, perfect relocation and GT poses are **all null or negative**. GT
poses are actively *worse* than VGGT's own, because depth and pose are jointly
estimated and a self-consistent wrong pose beats an accurate inconsistent one.

That is a bounded-headroom argument: **the remaining error is not in the components.**
Very few theses can say where their ceiling is and show it with four oracles. Write
this as a chapter with a table, not as an apology scattered through the text.

The error budget is the same kind of asset: compositing amplifies displacement error
~15×, so the mechanism needs centimetre accuracy and monocular depth delivers
decimetres, and the error enters at the *lift*, not the match — which is why a better
2D tracker cannot help. That answers "why didn't you try another tracker?" with
arithmetic instead of a shrug.

## 4. Methodological rigor is a real asset here

Examiners weight this more than students expect, and the record is unusually strong:
measured noise floor (0.006 dB, so every adopted gain is 20–30× noise); a pairing bug
found, fixed, and the affected published numbers retracted and re-run; a seeding
confound found and removed with a cache until A/Bs were pixel-identical; renders
required to agree with metrics before any flag was adopted, which killed several
flags that looked good numerically.

Most importantly: **we measured ourselves at the field's own protocol and reported
that we lose there.** That single fact buys more credibility than any delta.

## 5. The categorical claim

No per-scene optimization, no test-time fitting, no training of the dynamics — every
component frozen and off the shelf. Verifiable from the code, needs no benchmark.
Ground4D runs essentially this pipeline and then 10k optimization steps, and never
reports what its initialization renders at. **This thesis measures that quantity.**

## ⭐ THE CANONICAL RESULT LINE

Use this wording. It was chosen over the flatter "our training-free method roughly
keeps up with trained feed-forward methods", which is defensible but concedes the
bracketed crossing — the best finding in the thesis — to buy a vaguer claim.

> At the field's standard sampling density our training-free pipeline trails two
> trained feed-forward baselines by under 1 dB (−0.93 vs NeoVerse, −0.50 vs MoVieS).
> Beyond roughly 6 s of temporal baseline it leads NeoVerse by 2.4–2.8 dB on all four
> sequences and remains at parity with MoVieS, while performing no training and no
> per-scene optimization.

The numbers behind it (`RESULTS_horizon.md`, mean over rows with n ≥ 50):

| vs | 1.0 s | 4.1 s | 8.3 s | 12.4 s | 16.5 s |
|---|---|---|---|---|---|
| NeoVerse | −0.93 (1/5) | −0.13 (1/3) | +2.35 (4/4) | +2.64 (4/4) | +2.78 (4/4) |
| MoVieS | −0.50 (2/5) | +1.25 (2/3) | +0.01 (1/4) | +0.24 (2/4) | +0.36 (3/4) |

Conditions attached to it, all of which must travel with the sentence:

- ⚠️ **Say "two trained feed-forward baselines", never "trained feed-forward
  methods".** n = 2; the plural generalises to a class you did not test.
- ⚠️ **The rung sets differ** — 5 sequences at 1.0 s, 3 at 4.1 s, 4 at 8.3–16.5 s —
  so the columns are not all the same scenes. State it once near the table.
- ⛔ **Do not let "leads" imply better pictures.** At long spans the renders
  disagree: the +4.2 static on crowd is NeoVerse hallucinating a crowd while we
  render an empty room. PSNR parity between two different failure modes is not
  quality parity. See [[renders-say-no-superiority-claim]].
- ⚠️ **Define "training-free" in the introduction, before a reader defines it less
  generously**: no training of the dynamics mechanism and no per-scene optimization.
  The pipeline does build on four frozen pretrained networks (VGGT, AnySplat, RAFT,
  SAM 2), and that must be visible early. It is the same distinction that makes the
  Ground4D comparison land.
- ⭐ Conceding the short-baseline loss is what makes the long-baseline lead
  credible. It is not a weakness in the sentence; it is the reason it works.

## Strategy

1. **Open with the ablation.** Largest effect, no competitor, no protocol objection.
2. **Frame the thesis as "when does training-free feed-forward dynamic
   reconstruction work?"** — not as a race. You have an answer with a measured
   boundary on both sides. A race you half-win is weaker than a boundary you locate.
3. **Make the baseline table the second result, and present the whole ladder.**
   Showing the rungs where you lose is what makes the rungs where you win credible.
4. **Claim consistency, not magnitude**: the win rate climbs while the margin is
   flat, so the honest and stronger sentence is "wins more consistently".
5. **Give the limitations their own chapter with numbers.** Saturation table, error
   budget, the `removing_obstructing_box` negative, the translucency diagnosis.
6. **Every figure ships best *and* worst.** You have cases where you score +1.5 dB
   while deleting a person; if you do not show one, a reader who finds one discounts
   everything else.

## ⛔ Do not

- Claim you beat NeoVerse generally — it is horizon-dependent and the renders
  disagree at long spans.
- Claim better dynamics overall — the crossing is carried by static.
- Claim a speed advantage — you are 11× slower per reconstruction.
- Quote the 7-sequence ablation at the 8.3 s rung.
- Add a weaker competitor to win a row.
