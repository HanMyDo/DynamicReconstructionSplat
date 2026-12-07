# Thesis outline, storyline and writing plan

Written Dec 7 2026, revised the same day. Companion to `THESIS_STRATEGY.md`
(Dec 3), which holds the positive inventory and is still valid except where this
file supersedes it — see the last section.

---

# 1. The storyline

## The claim the thesis makes

> **Dynamic scenes can be reconstructed by a feed-forward pipeline that trains
> nothing and fits nothing to the test scene.**

The thesis demonstrates that this works, measures how much it is worth in a
controlled experiment, characterizes the temporal range over which it matches or
exceeds trained feed-forward baselines, and establishes where its ceiling lies.

That is a capability claim with four pieces of evidence behind it, and none of
them depends on winning a leaderboard.

## The property to emphasize everywhere: nothing is trained, nothing is fitted

This is the thesis's distinguishing feature and it should be visible on almost
every page — in the introduction as a definition, in related work as the gap, in
the method as a design constraint, and attached to every comparison as a clause.

- **No training of the dynamics mechanism.** The mechanism is geometric: detect,
  relocate, gate. There are no learned parameters in it at all.
- **No per-scene optimization, no test-time fitting.** One forward pass. The
  same weights produce every result in the thesis.
- **Four frozen off-the-shelf networks** (VGGT, AnySplat, RAFT, SAM 2), used
  exactly as released.
- ⭐ **It is verifiable from the code**, so it needs no benchmark to defend and
  no reviewer has to take it on trust. That is rare and it should be said.

⭐⭐ **The sentence that makes this land, and it should appear in the
introduction, in related work and in the conclusion:** Ground4D runs essentially
this pipeline as its initialization and then performs 10,000 per-scene
optimization steps — and never reports what that initialization renders at.
**This thesis measures that quantity.** The work has a well-defined place in the
literature that nobody else has occupied.

## Why the trained peers are a frame of reference, not an opponent

The comparison chapter exists to **locate** the method, not to beat anyone. Two
trained feed-forward baselines fail in **opposite halves of the frame**, and
ours is the only method in the study that is weak in neither. That is a more
interesting result than a win, it is fully supported by the tables, and it
cannot be undermined by a reader who checks them.

## Scope: no efficiency or runtime claim anywhere

⛔ **The thesis makes no claim about speed, runtime or computational cost, and
contains no runtime comparison.** The claim is *structural* — no training, no
per-scene fitting — and that is a different axis. Do not reach for words like
"cheap", "lightweight", "fast" or "efficient": they invite a question the thesis
has chosen not to be about. "Training-free" and "no per-scene optimization" say
everything that needs saying and are exactly true.

⚠️ The runtime measurement stays on file in `RESULTS_cost.md` so there is a
prepared answer if an examiner asks directly. It simply does not enter the text.

---

# 2. Chapter structure

## Ch. 1 — Introduction  (~6 pages)
- The gap: feed-forward **static** reconstruction has become reliable;
  dynamic content has not followed. The two existing answers both pay for it —
  train a dynamics model, or optimize per scene. **Neither has been shown to be
  necessary**, and that is the question this thesis settles.
- ⚠️ **Define "training-free" here, in your own words, before a reader defines
  it less generously:** no training of the dynamics mechanism and no per-scene
  optimization, built on four frozen pretrained networks. Owning the definition
  early is what makes the Ground4D comparison land later.
- Contributions, in this order:
  1. **A training-free dynamics mechanism** — flow-gated compositing — and a
     controlled measurement of what it contributes.
  2. **A characterization of its operating range** against trained feed-forward
     baselines across temporal baseline and scene content.
  3. **Two evaluation instruments** that this literature does not use: a
     temporal-drift diagnostic and a mask-quality screen.
  4. **A bounded-headroom study** that establishes where the remaining error
     lives, using four oracles.

## Ch. 2 — Related work  (~10 pages)
- **Ground4D first and prominently** — the closest relative, and the reason the
  thesis exists: our pipeline is its initialization, it then optimizes 10k steps
  per scene, and the quality of that initialization has never been reported.
- The **taxonomy paragraph** (`RESEARCH_competitors.md`): a 2021–2026 sweep found
  nothing else runnable beyond the four peers, each excluded by one of four
  stated criteria. ⭐ Write it as a taxonomy of the field, which doubles as a
  complete and principled justification of the baseline choice.
- Position the field on one axis — **how much per-scene work does a method
  require?** — running from per-scene 4DGS optimization, through Ground4D's
  hybrid, to trained feed-forward, to this work at zero. ⭐ This single figure
  or table places the contribution visually and is worth drawing.
- Pano4DGS as the "dynamic-by-design" pole.

## Ch. 3 — Method  (~12 pages)
- The frozen stack and the role of each component.
- Dynamic detection: flow residual plus SAM 2 whole-sequence propagation.
- **Flow-gated compositing**, the mechanism: relocate off-frame dynamic
  Gaussians where tracks support it, drop them where they do not.
- ⭐ **Lead with the structural insight, because it is genuinely good:** Gaussian
  positions are frozen, so no amount of fine-tuning can fix dynamics — the
  problem requires a *position* mechanism. This is why the method looks the way
  it does, and it pre-empts "why not just train the head?" with a reason rather
  than a preference. The trained-head experiments appear here in two paragraphs
  as the alternative that was tested and ruled out.

## Ch. 4 — Experimental protocol  (~8 pages) ⭐ its own chapter
A strong protocol chapter is read as mastery. Give it room.
- **The protocol asymmetry** (`protocol-framing-for-writeup`): the field holds
  out a *camera* at a timestep other cameras observed; this thesis holds out a
  *timestep observed by nothing*. ⭐ Present this as a **deliberately stricter
  evaluation**, because it is one — and it explains both the pristine figures in
  published work and the behaviour of the peers on this benchmark. DyCheck makes
  the strictness citable.
- Datasets, and the **sequence-selection criterion** — this is where it belongs,
  and it is a rigor asset, not a limitation. The detector thresholds a flow
  residual, so when camera motion greatly exceeds object motion the residual
  fills the frame and the threshold splits the wrong way. An **automatic,
  numeric, stated-in-advance screen on masked-area fraction** detects exactly
  that and selected the eight sequences from the candidate pool.
  ⭐ Write it as a method property: the pipeline **knows when it does not
  apply**, which is better than a pipeline that fails silently. It is also the
  complete answer to "did you keep the scenes that worked?" — the criterion is
  numeric and was fixed before the results, so there is nothing to defend.
  ⚠️ Be precise about what the screen guarantees: it is a necessary condition on
  mask area. Mask *accuracy* is established separately against ground truth
  where ground truth exists — **IoU 0.939 / 0.894 on Dynamic Replica** — and the
  GT-mask replication in Ch. 5 shows the headline result does not depend on it
  either way. Those two together are a much stronger answer than the screen
  alone, so present all three in that order.
- Metrics and the dynamic/static split. ⚠️ Note once that `dynamic`/`static` are
  not comparable across mask sets while overall/SSIM/LPIPS are.
- ⭐ **The rigor record, stated plainly and without apology:** a measured noise
  floor of 0.006 dB, so every reported gain is 20–30× noise; single-variable
  A/Bs verified pixel-identical; renders required to corroborate metrics before
  any configuration change was accepted. This is unusually strong and examiners
  weight it heavily.

## Ch. 5 — What the dynamics mechanism contributes  (~10 pages) ⭐ LEAD CHAPTER
Open the results here. One system, one group of flags, everything else fixed —
the only measurement that attributes a number to the mechanism itself, and
immune to every protocol objection because both arms run the same protocol.
- Headline: **+1.49 dB overall, 7 of 8 sequences, 10,180 of 12,704 paired
  samples** at the 8.3 s rung, and **+3.39 dB, 7/7** at 4.1 s. ⚠️ Attach the
  rung to every number; these are different rungs, not a range.
- **The ground-truth-mask replication, immediately after:** ours−van is **+4.50
  with our detector and +4.48 with Dynamic Replica ground truth**, positive 2/2
  both ways, renders indistinguishable (`VALIDATION_gtmask_equivalence.png`).
  ⭐ Presenting this unprompted is a strength: it shows the result does not
  depend on the detector, which is the first thing a careful reader wonders.
- **The dose response** on Dynamic Replica — 1087 px of object travel → +3.57 dB,
  203 px → +1.50, 50 px → +0.21. ⭐ A dose response is much stronger evidence
  than a single delta and should be presented as the chapter's best argument
  that the mechanism does what it claims.
- **Component decomposition** (8 sequences): tracking +0.74, gating +0.51, full
  system +1.49 — the parts compose, and the full system is more than any part.
- ⭐ **The methodological finding:** a configuration that renders an empty room
  with no person still beats the no-dynamics baseline on PSNR. **PSNR rewards
  absence.** This is a real contribution to how such systems should be read, it
  justifies the render-corroboration rule from Ch. 4, and it demonstrates a
  level of care with the metric that most work in this area does not show.

## Ch. 6 — Position among feed-forward methods  (~14 pages)
Frame as **locating** the method. The defensible, table-supported claims:
- ⭐ **SSIM 8/8 against both trained baselines** — the only clean sweep in the
  study, and it is the perceptual metric. **Lead the chapter with it.**
- Against **MoVieS**: dynamic content **+1.03 dB, 6/8**.
- Against **NeoVerse**: static content **+3.22 dB, 7/8**.
- ⭐⭐ **The headline of the chapter:** the two trained baselines fail in
  opposite halves of the frame, and this method is the only one in the study
  that is weak in neither. Say this as the finding; it is better than a win and
  no reader can take it away.
- ⚠️ Do not write "we beat the peers" — the tables do not support it and a
  reader who checks will discount everything else on the page. The claims above
  are stronger precisely because they survive checking.
- **The horizon characterization**: the crossing with NeoVerse is **bracketed on
  both sides** — measured, not asserted — and the per-frame win rate climbs
  monotonically on every sequence. ⭐ Claim **consistency**: the win rate climbs
  while the margin stays flat, which is the more interesting statement.
- **Stability across the temporal range** (`SS_horizon_ladder.png`): as the
  temporal baseline grows from 0.27 s to 2.13 s, the share of frames on which
  this method leads rises 14 → 34 → 46 → 49%, while its own output is unchanged.
  Present it as *what each method does as its baseline grows*; state the matched
  rung plainly as the point where the operating range begins. ⭐ Characterizing
  an operating range is a stronger contribution than a point comparison, and
  stating where it starts is what makes the rest of the curve believable.
- ⭐ **Temporal drift** (`RESULTS_drift.md`) — an instrument this literature does
  not use. Ours 2.1%, MoVieS 1.2%, NeoVerse 13.6%, StreamSplat 11.5 → 67.7%.
  Include the two facts that make it airtight: three control arms stay flat
  across all four runs, and every signed median is zero. ⭐⭐ This is the
  chapter's novelty — a diagnostic that explains *why* the tables look as they
  do, which no competing paper provides.
- Every comparison carries the clause: **while training nothing and performing
  no per-scene optimization.** Repetition here is deliberate.
- ⛔ No runtime table, no speed discussion.
- Figures: `SIXWAY_best_all_peers.png`, `SS_horizon_ladder.png`,
  `SS_wrong_moment.png`.

## Ch. 7 — Where the ceiling lies  (~8 pages) ⭐ the chapter that makes it a thesis
A **bounded-headroom study**, presented as a positive result with a table.
- **Four oracles, all null**: ground-truth depth, ground-truth masks, perfect
  relocation and ground-truth poses. ⭐ Ground-truth poses are actively *worse*
  (−0.79 dB), because depth and pose are jointly estimated and a self-consistent
  wrong pose beats an accurate inconsistent one — a genuinely interesting
  finding worth its own subsection.
- **Coverage is closed**: five independent mechanisms, each raising dynamic PSNR
  and each failing render corroboration. ⭐ Report this as the render-rule from
  Ch. 4 doing its job.
- **The error budget**, which answers "why not a better tracker?" with
  arithmetic rather than opinion: coverage and accuracy multiply, compositing
  amplifies displacement error ~15×, so the mechanism needs centimetre accuracy
  while monocular depth delivers decimetres — and the error enters at the
  **lift**, not the match, so no 2D tracker can change it.
- ⭐ The chapter's conclusion is a strong claim, not a concession: **the
  remaining error lies in the frozen reconstructor and in monocular depth, not
  in the dynamics mechanism.** Very few theses can locate their own ceiling and
  support it with four oracles. Write it with confidence.

## Ch. 8 — Scope and operating conditions  (~5 pages)
Keep it precise, clinical and short. A sharp limitations chapter reads as
command of the subject; a vague one reads as evasion, and an absent one is
noticed immediately.
- The operating condition from Ch. 4, in **two sentences plus one figure**, no
  more: the detector needs object motion to be distinguishable from camera
  motion, and the screen identifies when it is not
  (`LIMITATION_mask_inversion.png`). ⭐ Caption the figure as *the screen working
  as designed* — it shows a case the pipeline rejects, not a result it got
  wrong. Do not expand this into a section; it was already answered in Ch. 4.
- Temporal density and mover opacity: the axial depth-scatter diagnosis, with
  the measured direction of the effect.
- One worked example where a metric prefers the weaker picture. ⭐ Include it:
  it closes the loop with the PSNR-rewards-absence finding from Ch. 5 and shows
  the analysis is applied to this method too, not only to the peers.

## Ch. 9 — Conclusion  (~4 pages)
Restate the capability claim, the measured operating range and the located
ceiling. Future work follows directly from Ch. 7, so it is specific rather than
generic — another signal of a finished piece of work.

---

# 3. The canonical result line — ⚠️ REPLACES the Dec 3 version

`THESIS_STRATEGY.md` fixes a sentence built on the **4-sequence** ladder
("leads NeoVerse by 2.4–2.8 dB on all four sequences"). The benchmark is now
**8 sequences** and that phrasing no longer holds. Use:

> Across eight sequences at an 8.3 s temporal baseline, our training-free
> pipeline leads both trained feed-forward baselines on SSIM (8/8), leads MoVieS
> on dynamic content (+1.03 dB, 6/8) and NeoVerse on static content (+3.22 dB,
> 7/8). The two baselines fail in opposite halves of the frame; ours is the only
> method weak in neither — while performing no training and no per-scene
> optimization.

Conditions that travel with it: say **"two trained feed-forward baselines"**,
never "trained feed-forward methods" (n = 2); state once that rung sets differ;
⛔ do not let "leads" imply better pictures at long spans.

---

# 4. Claim discipline

Not modesty — these are the places where an overstated claim would be checked
and would cost more than it buys. Everything else should be stated with
confidence.

| do not write | write instead |
|---|---|
| "we beat the peers" | SSIM 8/8; opposite failure modes; weak in neither |
| "better dynamics overall" | +1.03 dB dynamic vs MoVieS, 6/8 |
| "fast", "cheap", "efficient" | "training-free", "no per-scene optimization" |
| "leads NeoVerse" (unqualified) | leads on static content, 7/8, at this rung |
| the 7-sequence ablation at the 8.3 s rung | the matching rung's own number |

⭐ And the positive version of the same rule: the four strongest statements in
the thesis — the controlled ablation, the GT-mask replication, the dose
response, and the four null oracles — are **all unconditional**. They need no
hedging at all. Write them flatly.

---

# 5. Writing order (Dec 7 → end of December)

Write in de-risking order, not reading order.

1. **Ch. 5** — numbers final, figures exist, and the thesis stands on it.
   Writing it first fixes the vocabulary everything else inherits.
2. **Ch. 4** — the support for every number in Ch. 5 and 6.
3. **Ch. 6** — longest; keep the claim-discipline table open beside you.
4. **Ch. 7** — largely assembled from existing tables.
5. **Ch. 3** — straightforward once the vocabulary is fixed.
6. **Ch. 2** — needs the Ground4D per-scene step count and the positioning axis;
   do that reading early even though the chapter is written late.
7. **Ch. 8, 9, 1** — introduction last.

## Open items, decisions rather than experiments
- ⚠️ **The registered title predates the October pivot and no longer matches the
  work.** The story is training-free feed-forward dynamic reconstruction.
  Resolve with the advisor early; it affects the cover page and all of Ch. 1.
- Draw the **per-scene-work axis figure** for Ch. 2 — it is the single clearest
  way to show where this work sits, and it does not exist yet.

---

# 6. What changed since `THESIS_STRATEGY.md` (Dec 3)

- Benchmark **4 → 8 sequences**; the lead ablation number is **+1.49 (7/8)** and
  the canonical sentence above replaces the Dec 3 one.
- **4DGT** added as a third peer and re-run on the ladder grid, so four peers
  share a row (`SIXWAY_best_all_peers.png`).
- **GT-mask replication** shows the result does not depend on the detector.
- **StreamSplat** gains its own sheet and the wrong-moment diagnosis.
- **Temporal drift** is a new evaluation instrument.
- **DyCheck dropped** (decision, Dec 6) — do not reopen.
- The competitor pool is **closed**, with the taxonomy written.
- ⛔ **The cost axis is withdrawn from the thesis.** `RESULTS_cost.md` stays on
  file as a prepared answer; it does not appear in the text, and the Dec 3
  guidance to present a categorical cost argument is superseded by the plain
  structural claim: no training, no per-scene optimization.
