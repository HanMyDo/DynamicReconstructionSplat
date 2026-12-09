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


# 2. Chapter structure (German convention)

⚠️ **Revised Dec 9 2026 against the registered skeleton.** That skeleton is
structurally sound and **better suited to a German thesis than the first version
of this file**, which had no `Grundlagen` chapter and merged Results with
Diskussion. Both of those are Anglo-American habits. Keep the German scaffold:

> Einleitung &rarr; **Grundlagen** &rarr; Verwandte Arbeiten &rarr; Methodik &rarr;
> **Evaluation (setup)** &rarr; **Ergebnisse** &rarr; **Diskussion** &rarr;
> Zusammenfassung und Ausblick &rarr; Anhang

What must change is the **content of chapters 4 to 7**, which predates the
October pivot: they describe Track A (VGGT-Ω) and Track B (VGGT4D backbone,
temporal Gaussian head, dynamics-aware objectives, head fine-tuning). Every one
of those is now a null or archived result, and **the actual method — flow-gated
compositing — appears nowhere in the old outline.**

## ⭐⭐⭐ The old research question SURVIVES, and is now answered
Old §1.2 *"Where should dynamics enter the pipeline?"* is still exactly the right
question, and the thesis now answers it by elimination with evidence at each level:

| level | verdict | evidence |
|---|---|---|
| in the **backbone** | ⛔ no | VGGT4D vs VGGT is flat null, −0.03 dB, 3/3 |
| in the **head** | ⛔ impossible | positions are frozen; training either diverges or learns to delete movers |
| in **compositing** | ✅ **yes** | flow-gated relocation, +1.49 dB, 7/8 |

⭐ This converts three dead arms from "failed experiments" into a **structured
elimination argument** that gives the thesis its spine. Do not hide them; they
are the reason the method looks the way it does.

## 1 Einleitung  (~6 pp)
Keep §§1.1–1.5 as registered. Changes: §1.2 keeps its title and gains the
answer above as a roadmap; §1.4 states the four contributions (mechanism +
controlled measurement, operating-range characterization, two evaluation
instruments, bounded-headroom study). ⚠️ Define "training-free" here in your own
words before a reader defines it less generously.

## 2 Grundlagen  (~10 pp)
⭐ Keep this chapter — it is expected here and the first outline wrongly dropped it.
- 2.1 3D Gaussian Splatting
- 2.2 Feed-forward reconstruction: VGGT and AnySplat
- 2.3 Optical flow (RAFT) and video segmentation (SAM 2) ← **new, needed by Ch. 4**
- 2.4 Novel-view evaluation: PSNR, SSIM, LPIPS
- ⛔ **Delete the VGGT-Ω section.** That arm was never built and was settled by
  the oracle-depth run. ⛔ Demote VGGT4D from a top-level section to a paragraph.

## 3 Verwandte Arbeiten  (~10 pp)
- 3.1 Per-scene optimized dynamic reconstruction (a different cost class)
- 3.2 Feed-forward dynamic reconstruction — the four peers
- 3.3 Pose-free feed-forward splatting (NoPoSplat, **YoNoSplat** — still static)
- 3.4 **Ground4D, the closest relative** ⭐ this is the one that justifies the work
- 3.5 Positioning: the per-scene-work axis + the stated selection rule
- ⛔ Delete the old §3.4 VGGT-Ω.

## 4 Methodik  (~14 pp) — ⚠️ REPLACE ENTIRELY
- 4.1 Overview and the backbone interface *(keep from the old §4.1)*
- 4.2 **The structural constraint: Gaussian positions are frozen** ⇒ dynamics
  needs a position mechanism, not an appearance correction
- 4.3 Dynamic detection: flow residual, thresholding, SAM 2 whole-sequence propagation
- 4.4 Scene flow by direct track correspondence (⭐ not a fitted motion model, and
  say why the fitted model failed: extrapolation, rigidity, frame-0 queries)
- 4.5 **Flow-gated compositing** — suppression, relocation, and the gate
- 4.6 **Eliminated alternatives** — old Track A and Track B land here, as the
  "why not just train it?" section, two to three pages
- 4.7 Controlled-comparison design *(keep from the old §4.4)*

## 5 Evaluation  (~8 pp) — setup only, no numbers
- 5.1 Datasets: Bonn RGB-D Dynamic + TUM RGB-D. ⛔⛔ **Delete "train/eval
  split"** — there is no training, so there is no train split. Replace with the
  automatic, stated-in-advance **sequence-selection criterion**.
- 5.2 The held-out-timestep protocol and how it differs from the field standard
- 5.3 Metrics, and the rule that dynamic/static are not comparable across mask sets
- 5.4 ⭐ Experimental rigour: noise floor 0.006 dB, single-variable A/Bs,
  render corroboration

## 6 Ergebnisse  (~16 pp)
- 6.1 ⭐ **The controlled ablation** — open here, +1.49 dB (7/8), +3.39 at 4.1 s
- 6.2 Validation against ground-truth masks (+4.50 vs +4.48)
- 6.3 Dose response on Dynamic Replica
- 6.4 Component decomposition
- 6.5 Comparison with the feed-forward peers — the matched table, opposite failure modes
- 6.6 Behaviour over the temporal baseline
- 6.7 Temporal drift — which frame each method actually drew
- 6.8 **The eliminated levels, measured**: VGGT4D vs VGGT; head fine-tuning
- 6.9 **The four oracles** *(measurements belong in Ergebnisse; the conclusion
  drawn from them belongs in Diskussion)*

## 7 Diskussion  (~9 pp)
- 7.1 ⭐ **Where dynamics should enter the pipeline** — the answer to §1.2
- 7.2 What the metrics do and do not measure (PSNR rewards absence)
- 7.3 **The ceiling**: the bounded-headroom argument + the ~15× error budget
- 7.4 Implications for feed-forward dynamic reconstruction *(keep old §7.2)*
- 7.5 Limitations and operating conditions
- ⚠️ Old §7.1 "Time axis problematic" is superseded — the time axis is now
  *characterized*, not problematic. Fold into 7.1 and 7.3.

## 8 Zusammenfassung und Ausblick  (~4 pp)
Future work follows from 7.3, so it is specific rather than generic.

## A Anhang
Acronyms *(keep)*, full per-sequence tables, the reproduction recipe,
and one paragraph recording that **VGGT-Ω was ruled out by the oracle-depth
measurement** rather than silently dropped.

## ⚠️ Chapter-level changes at a glance
| old | action |
|---|---|
| 2.4 / 3.4 / 6.4 VGGT-Ω | ⛔ **delete all three**; one appendix paragraph |
| 4.2 Track A, 4.3 Track B | ⇒ move to **4.6 eliminated alternatives** |
| 4.3.2 Temporal Gaussian Head, 4.3.3/4.3.4 objectives + stabilizing | ⇒ 4.6, condensed |
| 5.1 "train/eval split" | ⛔ **delete** — no training, no split |
| 6.1–6.5 (all five) | ⇒ become 6.8; the new 6.1–6.7 are the current results |
| 7.1 "Time axis problematic" | ⇒ superseded; becomes the characterization |
| — | ⭐ **add** 2.3 flow + segmentation; 4.3–4.5 the actual method; 6.1–6.7 |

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
