# Thesis outline, storyline and writing plan

Written Dec 7 2026. Companion to `THESIS_STRATEGY.md` (Dec 3), which holds the
positive inventory and the do-not list and is **still valid except where this
file supersedes it** — see "What changed since Dec 3" at the end.

---

# 1. The storyline

## The question the thesis answers

> **How much dynamic-scene reconstruction can you get without training anything
> and without optimizing per scene — and where exactly does that stop?**

Everything in the project fits this question, including the failures. That is
the whole trick. A thesis that asks *"is my method the best?"* has to win rows it
cannot win: we are 11x slower than the fastest peer, we lose at the field's
standard sampling density, and "we beat the peers" is false against both trained
baselines. A thesis that asks *"what does the free option buy, and where is its
ceiling?"* turns each of those into a finding it was supposed to produce.

## Why this is honest and still flattering

| the awkward fact | what the question turns it into |
|---|---|
| 11x slower per reconstruction | a **categorical** claim: zero per-scene optimization. The axis is "does it need fitting", not seconds. |
| we lose at 0.27 s sampling | the **lower bracket** of a measured operating range. Conceding it is what makes the upper bracket credible. |
| four oracles null, tracker negative | a **bounded-headroom** result: the remaining error is not in depth, pose, masks or tracking. Few theses can locate their own ceiling. |
| renders disagree with PSNR | a **methodological** contribution: we show PSNR rewards absence, with a figure where a render with no person beats one with a person. |
| people are translucent, sometimes deleted | the **boundary itself** — the answer to the second half of the question. |

## The one-sentence contribution

> A training-free, per-scene-optimization-free pipeline of four frozen networks
> recovers a measurable and visually verified share of dynamic-scene quality;
> this thesis quantifies that share under a stricter-than-standard protocol,
> locates the temporal range where it is competitive with trained feed-forward
> baselines, and shows with four oracles that the remaining gap lies outside the
> components it is built from.

---

# 2. Chapter structure

## Ch. 1 — Introduction  (~6 pages)
- The gap: feed-forward **static** reconstruction is now effectively free;
  dynamics is not. Two existing answers — train a dynamics model, or optimize
  per scene — both cost something nobody has priced against doing neither.
- ⚠️ **Define "training-free" here, before a reader defines it less generously:**
  no training of the dynamics mechanism and no per-scene optimization; the
  pipeline *does* build on four frozen pretrained networks (VGGT, AnySplat,
  RAFT, SAM 2). Putting this in the introduction is what makes the Ground4D
  comparison land later.
- Contributions, four, in this order: (i) the mechanism and its controlled
  measurement; (ii) the operating-range characterization against trained peers;
  (iii) two evaluation axes nobody reports — categorical cost, temporal drift;
  (iv) the bounded-headroom study.

## Ch. 2 — Related work  (~10 pages)
Structure from `related-work-structure-and-neighbours`.
- **Ground4D is the closest relative and must be named early**: it runs
  essentially this pipeline and then 10k per-scene optimization steps, and never
  reports what its initialization renders at. *This thesis measures that
  quantity.* That single sentence justifies the entire work.
- The competitor **taxonomy** paragraph (`RESEARCH_competitors.md`): the 2021-2026
  sweep found nothing else runnable beyond the four peers, each excluded by one
  of four stated criteria. ⭐ This is the paragraph that defends the baseline
  choice against "why didn't you compare to X?" — write it as a taxonomy, never
  as a list of excuses.
- Pano4DGS as the "dynamic-by-design" pole.

## Ch. 3 — Method  (~12 pages)
- The frozen stack and what each part contributes.
- Dynamic detection: flow residual + SAM 2 whole-sequence propagation.
- **Flow-gated compositing** — the actual mechanism: relocate off-frame dynamic
  Gaussians where tracks support it, drop them where they do not.
- ⭐ State the structural constraint early and plainly: **Gaussian positions are
  frozen**, so dynamics cannot be fixed by fine-tuning — it needs a position
  mechanism. This motivates the whole design and pre-empts "why not just train
  the head?". The trained-head experiments belong here in two paragraphs as the
  rejected alternative, not in results.

## Ch. 4 — Experimental protocol  (~8 pages) ⭐ its own chapter, not a subsection
This is a contribution and a defence, so give it room.
- **The protocol asymmetry**, from `protocol-framing-for-writeup`: the field
  holds out a *camera* at a timestep that other cameras observed; we hold out a
  *timestep observed by nothing*. This single difference explains both their
  pristine published figures and why MoVieS collapses on our benchmark. DyCheck
  makes the strictness citable.
- Datasets and the **face-valid exclusion criterion**: of 14 expanded Bonn
  sequences only 4 were usable (`RESULTS_masks.md`); state the dyn-area screen
  *before* showing results, so the 8-sequence set looks principled rather than
  selected.
- Metrics, the dynamic/static split, and ⚠️ the rule that `dynamic`/`static` are
  **not comparable across mask sets** while overall/SSIM/LPIPS are.
- **The rigor record** — put it here, compactly: noise floor 0.006 dB; the
  pairing bug found, fixed and the affected numbers re-run; the SAM seeding
  confound removed until A/Bs were pixel-identical; renders required to agree
  before any flag was adopted. Examiners weight this more than students expect.

## Ch. 5 — Does the dynamics stage work?  (~10 pages) ⭐ THE LEAD RESULTS CHAPTER
Open the results here, **not** with a baseline table. One system, one group of
flags, everything else fixed — the only measurement that attributes a number to
the mechanism itself, and it is immune to every protocol objection because both
arms run the same protocol.
- Headline: **+1.49 dB overall, 7/8 sequences, 10,180 of 12,704 paired samples**
  at the 8.3 s rung (`RESULTS_ablation_8seq`), and **+3.39 dB, 7/7** at 4.1 s.
  ⚠️ Quote the rung with every number; they are different rungs, not a range.
- **The answer to "you graded yourself on your own masks"**:
  ours−van is **+4.50 with our detector and +4.48 with Dynamic Replica ground
  truth**, 2/2 both ways, renders indistinguishable
  (`RESULTS_gtmask_replication.md`, `VALIDATION_gtmask_equivalence.png`).
  Put this immediately after the headline — it is the objection a grader reaches
  for first, and answering it unprompted is worth more than the delta.
- The **dose response** on Dynamic Replica: 1087 px travel → +3.57, 203 px →
  +1.50, 50 px → +0.21. Dose responses are much stronger evidence than deltas.
- **Component decomposition** (`RESULTS_ablation_components.md`, 8 seqs):
  trk +0.74, gate +0.51, full +1.49. Include `removing_obstructing_box` going
  negative (−7.65 on one arm) and say why — 40% mask area, almost no motion.
- ⭐ The honest sting, and it is a *finding*: on crowd3 w155 the `pfd` arm
  renders a **spotless empty room with no person** and still beats vanilla by
  +0.21 overall / +5.77 static. **PSNR rewards absence.** Introduce this here;
  it is the licence to distrust metrics later in the thesis.

## Ch. 6 — How does it compare?  (~14 pages)
Frame as a **map of failure modes**, never as a race.
- ⛔ `"we beat the peers"` is false and must not appear. The defensible claims:
  - **SSIM 8/8 against both trained peers** — the only clean sweep, and it is
    perceptual. Lead the chapter with it.
  - vs **MoVieS**: dynamic **+1.03 (6/8)**, static −0.32 (2/8).
  - vs **NeoVerse**: static **+3.22 (7/8)**, dynamic −1.37 (2/8).
  - ⭐ **They fail in opposite halves, and we are the only arm that is not bad at
    either.** That is the real result and it is stronger than a win claim.
- **The horizon law** (`result-nf32-ladder`, `result-stride1-solid-people`): the
  crossing is **bracketed on both sides** — measured, not asserted — and the
  per-frame win rate climbs monotonically on every sequence. Claim
  **consistency, not magnitude**: the win rate climbs while the margin is flat.
- **StreamSplat, its own sheet** (`result-streamsplat-own-sheet`): the crossing
  as a per-frame count, 14 → 34 → 46 → **49%** over 0.27 → 2.13 s.
  ⚠️⚠️ Only the 0.27 s rung is a matched contest, and **we lead on 14% of frames
  there.** Say it first; it is what makes the rest credible.
- **Temporal drift** (`RESULTS_drift.md`) — an axis nobody in this literature
  reports. Ours 2.1%, MoVieS 1.2%, NeoVerse 13.6%, StreamSplat 11.5 → 67.7%.
  Include the two sentences that make it bulletproof: the three control arms
  stay flat across all four runs, and every signed median is zero so it is not
  our pairing. Pitch as a **diagnostic that explains the tables**, not a metric.
- **Cost** (`RESULTS_cost.md`): ⛔ **no speed claim.** We are 30.3 s/window
  against NeoVerse 2.66 and MoVieS 4.66 — the slowest. The cost argument is
  **categorical** (zero per-scene optimization) and is aimed at the optimized
  family and Ground4D, not at the feed-forward peers. State our slowness in the
  text, not in a footnote.
- Figures: `SIXWAY_best_all_peers.png`, `SS_horizon_ladder.png`,
  `SS_wrong_moment.png`. ⭐ Every figure ships a best **and** a worst case.

## Ch. 7 — Where does it stop?  (~8 pages) ⭐ the chapter that makes it a thesis
Present as a **bounded-headroom study**, with a table, not as scattered apology.
- The **four oracles, all null**: GT depth, GT masks, perfect relocation, GT
  poses — and GT poses are actively *worse* (−0.79 dB), because depth and pose
  are jointly estimated and a self-consistent wrong pose beats an accurate
  inconsistent one. That is a genuinely interesting result in its own right.
- **Coverage is closed**: five mechanisms, all raise dynamic PSNR and all lose on
  renders.
- **The error budget**, which answers "why not a better tracker?" with
  arithmetic: coverage and accuracy multiply, compositing amplifies displacement
  error ~15x, so the mechanism needs centimetres and monocular depth delivers
  decimetres — and the error enters at the **lift**, not the match, so a better
  2D tracker cannot help.
- Conclusion of the chapter: the ceiling is in the **frozen reconstructor and the
  monocular depth**, not in the dynamics mechanism. That is a scoping result,
  and it is why the search for further improvement stopped.

## Ch. 8 — Limitations and failure modes  (~6 pages)
Visual honesty, concentrated so it reads as deliberate.
- **No opaque person at long spans** — the axial depth-scatter diagnosis.
- **We sometimes delete the mover entirely** (`removing_non`) — show it.
- **Inverted-mask failure**: camera motion >> object motion breaks the flow
  detector; `LIMITATION_mask_inversion.png`.
- The detector's blind spot: a mask with **IoU 0.000 passes the area screen**.
- ⛔ `crowd2 000198` / `crowd 000279` as worked examples of a metric win with a
  worse picture. Showing one yourself is what stops a reader discounting the
  rest.

## Ch. 9 — Conclusion  (~4 pages)
Answer the title question with the measured range and the measured ceiling.
Future work follows from Ch. 7 and is therefore specific, not generic.

---

# 3. The canonical result line — ⚠️ NEEDS UPDATING

`THESIS_STRATEGY.md` fixes a canonical sentence built on the **4-sequence**
ladder ("leads NeoVerse by 2.4-2.8 dB on all four sequences"). The benchmark is
now **8 sequences** and that phrasing no longer holds: on 8, NeoVerse is static
7/8 but dynamic 2/8. Proposed replacement, to be checked against the final
tables before it goes in:

> At the field's standard sampling density our training-free pipeline trails two
> trained feed-forward baselines by under 1 dB. Across eight sequences at an
> 8.3 s temporal baseline it leads both on SSIM (8/8), leads MoVieS on dynamic
> content (+1.03 dB, 6/8) and NeoVerse on static content (+3.22 dB, 7/8) — the
> two peers fail in opposite halves of the frame and ours is the only method
> that is weak in neither — while performing no training and no per-scene
> optimization.

Conditions that must travel with it, unchanged from Dec 3: say **"two trained
feed-forward baselines"**, never "trained feed-forward methods"; state that rung
sets differ; ⛔ never let "leads" imply better pictures.

---

# 4. The honesty ledger — where each uncomfortable fact is placed

Placing these deliberately is what converts them from weaknesses into rigor.
None of them is omitted; each appears where it does the least damage and the
most credibility work.

| fact | placed in | framed as |
|---|---|---|
| we lose at 0.27 s | Ch. 6, **first**, before the wins | the measured lower bracket |
| 11x slower | Ch. 6, in the text | the cost axis is categorical, not temporal |
| "we beat the peers" is false | Ch. 6 opening | opposite failure modes |
| PSNR rewards absence | Ch. 5, as a finding | licence to distrust metrics |
| renders disagree at long spans | Ch. 6 + Ch. 8 | failure-mode difference, not quality parity |
| 10/14 Bonn masks unusable | Ch. 4, **before** any result | a face-valid exclusion criterion |
| four oracles null | Ch. 7, as the chapter | bounded headroom |
| we delete people | Ch. 8, with the figure | the boundary |
| pairing bug, seeding confound | Ch. 4 rigor record | found, fixed, re-run |

---

# 5. Writing order (Dec 7 → end of December)

Write in the order that de-risks, not in reading order.

1. **Ch. 5 (lead results)** — the numbers are final, the figures exist, and it
   is the chapter the thesis stands on. Writing it first fixes the vocabulary
   everything else inherits.
2. **Ch. 4 (protocol)** — the defence for every number in Ch. 5 and 6. Writing
   it second means Ch. 6 can reference instead of re-arguing.
3. **Ch. 6 (comparison)** — the longest and the most dangerous for overclaiming;
   write it with the do-not list open beside you.
4. **Ch. 7 (bounded headroom)** — mostly assembled from existing tables.
5. **Ch. 3 (method)** — easy once the vocabulary is fixed.
6. **Ch. 2 (related work)** — ⚠️ needs the Ground4D and per-scene-cost numbers
   filled in from the papers; `RESULTS_cost.md` has four ⬜ placeholders. Do that
   reading early even though the chapter is written late.
7. **Ch. 8, Ch. 9, Ch. 1** — introduction last, as always.

## Open items that need a decision, not more experiments
- ⚠️ **The registered title no longer matches the work.** The story is
  training-free feed-forward dynamic reconstruction; the registered title
  predates the pivot. Resolve with the advisor early — it affects the cover page
  and the framing of Ch. 1.
- ⬜ Fill the four per-scene-cost placeholders in `RESULTS_cost.md` from the
  papers. It is the only missing evidence in the whole plan.
- Decide whether Ch. 7 and Ch. 8 stay separate. Recommended: **yes** — Ch. 7 is
  a positive result about the ceiling, Ch. 8 is visual honesty. Merging makes
  both read as apology.

---

# 6. What changed since `THESIS_STRATEGY.md` (Dec 3)

- Benchmark **4 → 8 sequences** (Bonn expansion). The lead ablation number is
  now **+1.49 (7/8)**; the canonical sentence above is updated accordingly.
- **4DGT** added as a third peer, and re-run on the ladder grid so four peers
  share a row (`SIXWAY_best_all_peers.png`).
- **GT-mask replication** closes the "your own answer sheet" objection.
- **StreamSplat** gets its own sheet, the per-frame crossing count, and the
  wrong-moment diagnosis.
- **Temporal drift** is a new, previously unmeasured evaluation axis.
- **DyCheck dropped** (user decision, Dec 6) — do not reopen.
- The competitor pool is **closed**, with the taxonomy written.
