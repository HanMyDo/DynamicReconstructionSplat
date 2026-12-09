# Looking for more comparisons: what the literature actually offers

Searched Dec 3 2026, after deciding to broaden the peer set beyond NeoVerse and
MoVieS. The brief was "smaller venues, not only best-of-the-best SOTA".

## ⛔ Finding 1: the B-tier pool does not exist in this niche

Searches across BMVC / WACV / ACCV / 3DV 2026 for monocular dynamic novel-view
synthesis with Gaussians returned **nothing matching**. The work concentrates in
CVPR, NeurIPS, ICLR and TMLR. Selecting peers by venue tier is therefore not
available here, and that is fine — the criterion that survives examination is
**comparability**, not prestige: monocular input, feed-forward or training-free,
public code, runnable on Bonn/TUM. A method chosen because it is weak is the thing
a reader spots first.

## ⭐⭐⭐ Finding 2: nobody publishes novel-view numbers on our datasets

Everything that uses Bonn RGB-D Dynamic and TUM walking is a **SLAM system**
reporting trajectory error, not rendering quality:

- 4D Gaussian Splatting SLAM (arXiv 2503.16710) — evaluates TUM RGB-D + Bonn
  RGB-D Dynamic; rendering comparisons only on TUM.
- GARAD-SLAM (arXiv 2502.03228) — tracking on 8 TUM sequences and the harder Bonn
  set; map visualisations on `bonn_crowd`, `bonn_syn2`, `f3_walk_xyz`,
  `f3_walk_static` — our exact sequences, but ATE rather than PSNR.
- DynaGSLAM — online dynamic rendering with ego-motion, TUM figures only.

⇒ **There is no drop-in competitor pool on our data, and that is a point in our
favour, not a gap to apologise for.** Write it: the sequences are established for
dynamic SLAM, and this thesis measures held-out-frame rendering on them, which the
SLAM literature does not report.

## ⭐⭐⭐ Finding 3: the most valuable result is a citation, not a baseline

**"Monocular Dynamic Gaussian Splatting: Fast, Brittle, and Scene Complexity
Rules"** — Liang, Okunev, Uy, Li, Guibas, Tompkin, Harley. **TMLR, June 2025**;
arXiv 2412.04457v2. A benchmark paper that organises and re-runs many dynamic-GS
methods apples-to-apples, which they say prior work lacked.

Why it matters more than another competitor — it independently supports four
things this thesis argues:

1. **Comparability.** They state outright that published dynamic-view results are
   hard to compare across papers. That is our protocol chapter's premise, from a
   neutral source.
2. **Brittleness.** All Gaussian methods are brittle in optimization; on the
   strictly monocular iPhone data **every Gaussian method is substantially worse
   than TiNeuVox**. Our modest absolute PSNRs are the field's condition, not our
   defect.
3. **Monocular is the hard case.** Supports our density finding and our
   translucency diagnosis.
4. **Real data resists ranking.** Their rank order is well-defined on synthetic
   data and not on real footage — which is exactly why our *controlled ablation*
   is the lead result rather than a league table.

⚠️ Code location not confirmed from search snippets; check the arXiv project page.
⚠️ Verify every one of the four points against the PDF before citing.

## Candidate peers, ranked by comparability

| method | venue | input | type | code / weights | verdict |
|---|---|---|---|---|---|
| **4DGT** | NeurIPS 2025 Spotlight | monocular **posed** video, 64-frame rolling window | **feed-forward** | weights on HF `projectaria/4DGT` (14.5 GB full, 4.85 GB stage-1), cc-by-nc-sa-4.0, page 4dgt.github.io | ⭐ **the one to run** |
| StreamSplat | ICLR 2026 | uncalibrated monocular stream | feed-forward, pairwise | installed at `~/StreamSplat` | ⛔ discards Gaussians, 2 inputs vs our 32 — not cleanly matchable |
| BTimer / bullet-time | arXiv 2412.03526 | monocular video | feed-forward | unverified | ⏳ check code |
| SE3-BSplineGS | CVPR 2026 | monocular video | **per-scene optimized** | github.com/hhhddddddd/se3bsplinegs | cost-axis only, not a peer |
| ProDyGS | arXiv 2609.32711 | **single static camera** | — | unverified | ⛔ our cameras move |

### Why 4DGT despite being top-tier

Venue is the wrong filter; structure is the right one. 4DGT takes **posed monocular
video in a rolling window of 64 frames** and runs purely feed-forward — structurally
the closest thing found to our 32-frame window, closer than either current baseline.
And it fixes a named weakness in our canonical result line: that line currently says
"two trained feed-forward baselines" because n = 2. **A third makes the claim a
claim about a class rather than a pair.**

Cost: a runner in the shape of `tools/neoverse_bonn_loo.py` (~180 lines), their env,
and a 14.5 GB checkout. Their 64-frame window vs our 32 needs a matched-input
decision exactly as NeoVerse and MoVieS did.

## Recommendation

1. Cite the TMLR benchmark in the protocol and limitations chapters. Cheapest, and
   it is the strongest external support the thesis has found.
2. Write Finding 2 as a positive: the SLAM literature owns these sequences and does
   not report rendering.
3. If GPU time is free, add **4DGT** as the third feed-forward peer. Nothing else in
   the list is both comparable and runnable.
4. ⛔ Do not add SE3-BSplineGS or any per-scene method as a quality peer — cost axis
   only, per the positioning decision.

---

# Dec 9 2026: four methods checked on request

| method | feed-forward? | dynamic? | verdict |
|---|---|---|---|
| **StreamSplat** | yes | yes | ✅ **already one of our four peers** |
| **NoPoSplat** (ICLR 2025 oral, arXiv 2410.24207, code `cvg/NoPoSplat`) | yes | ⛔ **no — static scenes** | ⛔ not a competitor |
| **InstantSplat** (arXiv 2403.20309) | ⛔ **no — per-scene optimization** | ⛔ no — static | ⛔ excluded twice over |
| **NoPoSplat3D** | — | — | ⚠️ **no paper found under that name** |

## Why the two static methods must stay out

Both reconstruct **static** scenes. NoPoSplat is feed-forward and pose-free but
is built for as few as **two** unposed views and trained on static-scene data of
the RealEstate10K kind; follow-up work (e.g. WildRayZer, 2026) states plainly
that this family *"requires static inputs during both training and inference"*.
InstantSplat additionally **optimizes per scene** (7.5 s in 3 views, ~45 s at 12
views), which is the cost class we exclude by category alongside
Shape-of-Motion, MoSca and 4DGS.

⛔⛔ **The real reason is the selection rule, which is worth more than an extra
row.** We state: *"we compare against every feed-forward dynamic reconstruction
method with publicly released weights that can render a novel view."* That rule
is verifiable, it answers "why these baselines?" without an argument, and it
makes baseline-shopping impossible by construction. Adding a static method
breaks it, and the table then invites the question *"why this one and not the
other fifty static reconstructors?"* — which has no good answer.

⛔ And beating a static method on dynamic scenes **proves nothing**: it was never
designed for the task. That is the same domain-mismatch failure as adding the
driving-domain methods — an advisor spots it in one question, and it discredits
the rows that were earned honestly.

## ⭐ The one objection NoPoSplat could have answered, and why `vanilla` answers it better
*"Is your vanilla arm a strawman? Perhaps a stronger static feed-forward method
would handle dynamic scenes without any dynamics stage."* A second, independent
static method would address that. But `vanilla` answers it better: it is the
**same backbone with one variable changed**, so the comparison is clean, whereas
NoPoSplat would confound backbone, training data and a 2-view input regime
against our 32-view window. If it is ever wanted, it belongs as a **control in
the method or protocol chapter, never as a row in the results table.**

## NoPoSplat3D
No paper of that name found (searched Dec 9 2026). The nearest matches are
NoPoSplat itself and **SPFSplat / "No Pose at All"** (arXiv 2508.01171), which is
also pose-free, feed-forward and **static**, so it would be excluded on the same
grounds. If a specific arXiv ID is meant, it is worth a second look.
