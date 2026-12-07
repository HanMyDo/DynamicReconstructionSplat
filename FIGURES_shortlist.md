# Figure shortlist: the frames where ours looks best

Selected with `tools/rank_frames_by_advantage.py` (per-frame PSNR of ours minus
the peer, masked and overall, with dynfrac banded to 0.10–0.90), then **every
candidate was looked at**. The ranking alone picks wrong: its top hit is a frame
with no person in it.

⚠️ These are **best cases**, chosen as existence proofs. Any figure from this
list must be printed next to the mean from `RESULTS_baselines_8seq.md`, never
instead of it.

## Tier A — ours is visibly best against both NeoVerse and MoVieS

Use these as the headline. A person is genuinely present and we render them
better than either peer.

| frame | margin | what the panel shows |
|---|---|---|
| **crowd3 `000293`** | +2.86 overall, **+6.44 dynamic** vs MoVieS | Ours renders the grey-sweater man **solidly** — correct colour, pose, blue collar, arm and hand. NeoVerse shreds him into comb artifacts with a **duplicated head** and speckle across the room. MoVieS **deletes him entirely** — empty room. |
| crowd3 `000288` | +3.26 overall, +5.53 dynamic vs MoVieS | The same pattern one frame earlier, so it is not a fluke of a single frame. |

⭐ `crowd3` is the strongest sequence for us overall: it is also the best
ours-vs-vanilla figure (`RESULTS_ablation.md`, +4.51 static).

## Tier B — ours clearly best against one specific peer

| frame | peer | what the panel shows |
|---|---|---|
| crowd2 `000298` | MoVieS | MoVieS produces **large black holes** where the two people were. Ours keeps the red plaid shirt and pose. ⚠️ NeoVerse's person is *sharper* than ours here — crop to GT/ours/MoVieS or the figure backfires. |
| crowd `000279` | 4DGT | 4DGT renders the standing man as a **see-through ghost** — the desk is visible through his body. Ours is soft but solid and correctly placed. |
| crowd2 `000159` | 4DGT | 4DGT dissolves both people into translucent smears. ⚠️ StreamSplat at 0.27 s beats us in the same panel. |

## Tier C — large numbers that are NOT evidence of dynamics quality

⛔ Do not use these to argue we reconstruct motion. They are the empty-room trap.

| frame | number | why it is misleading |
|---|---|---|
| removing_non `000153` | **+8.95** overall, +7.42 dynamic vs NeoVerse | **GT contains no person** — she has walked out of frame. Ours matches the empty room almost exactly; NeoVerse **hallucinates a person who is not there**. Legitimate *only* as a figure captioned "NeoVerse hallucinates a subject after they leave the frame". |
| tum_halfsphere `000156` | +3.75, +5.34 dynamic vs SS 0.27 s | A static office desk with no mover in frame. A sharpness result, not a dynamics one. |

## Excluded sequences

- **`moving_obstructing_box`** — NeoVerse beats us outright (−1.63 overall) and the
  render agrees; its windows include dynfrac-1.00 close-ups of the box against the
  lens where every method fails.
- **`removing_obstructing_box`** — as a *dynamics* figure. Its mask is a ~40%
  false positive on a static box, so "dynamic" there scores static content. It is
  still fine as a 4DGT comparison (+6.21 on `000369`).

## ⛔⛔ What no frame shows

**I could not find a single frame with a person present where we beat StreamSplat
at 0.27 s.** Every win over StreamSplat is either at a long baseline or on a frame
with no mover. This is consistent across all eight sequences and is why the
StreamSplat claim has to stay **stability across the baseline range**, not quality.

Likewise, on `removing_non` NeoVerse and StreamSplat render the walking person
while we delete her. Sequence-level cherry-picking does not change that.

---

# Dec 7 2026: the five-way search, with vanilla in the row

Vanilla had never appeared beside a peer. It does now — `VAN_ONLY=1` in
`chain_nf32_ladder.sh` runs the control at the ladder's own phase.

## ⛔ Two sheets, never one

No single panel can hold all four peers. The cmp8 grid (vanilla, ours, **4DGT**,
**StreamSplat**) holds out frames …139, 144, 149; the phase-aligned ladder
(vanilla, ours, **NeoVerse**, **MoVieS**) holds out …168, 173, 178. Disjoint
residue classes, zero shared frames. `make_fiveway_panel.py` and
`make_ladder_panel.py` draw one sheet each and refuse to mix them.

Selection: `tools/rank_frames_all_methods.py` / `make_ladder_panel.py rank`,
ranking each frame by how far ours beats its **worst** comparator, dynfrac
banded to 0.10–0.90 — then every candidate was viewed.

## Sheet 1 — vs vanilla, 4DGT, StreamSplat (`figures/FIVEWAY_best_crowd2.png`)

136 of 390 shared frames beat vanilla **and** both peers. The three that survive
being looked at are all `crowd2`:

| frame | worst-case Δ | what the panel shows |
|---|---|---|
| **crowd2 `000234`** | +3.30 | **The best frame in the project.** Both people rendered — red plaid shirt and grey sweater, correct positions — on a crisp bench. Vanilla is unreadable soup, 4DGT gives dark smudges, StreamSplat drops the right-hand man. |
| crowd2 `000299` | +3.44 | The plaid man holding a laptop is legible. 4DGT renders a **floating shirt with no person in it**; StreamSplat renders no person. |
| crowd2 `000159` | +3.56 | Blue-jacket man solid, background clean; 4DGT dissolves him, StreamSplat shreds to speckle. |

⚠️ StreamSplat's `g<N>` is a gap in frames of a **60 fps** render: g16 = 0.27 s,
**g128 = 2.13 s**. The sheet uses g128, its longest rung and past the crossing.
**At g16 StreamSplat beats us** — say so in the caption.

⛔ `crowd 000279` ranks well and is a **trap**: StreamSplat at g128 renders that
person better than we do.

## Sheet 2 — vs vanilla, NeoVerse, MoVieS (`figures/LADDER_best_van_neoverse_movies.png`)

421 shared frames, 300 banded. `crowd2` takes 11 of the top 16; `crowd3` beats
all three on **27 of its 29** frames. NeoVerse is the binding comparator
everywhere — vanilla and MoVieS never set the margin.

| frame | worst-case Δ | verdict |
|---|---|---|
| **crowd2 `000173`** | +2.77 | **Best on this grid.** Both people rendered — plaid man walking, blue-jacket man with glasses — background clean. **MoVieS deletes both** (a floating red smear and a boot). NeoVerse has sharper faces but heavy speckle streaks. |
| **crowd2 `000163`** | +3.08 | Ours: complete man, clean room. NeoVerse: better face, but black-and-white speckle wrecks the whole left wall. MoVieS: a floating head fragment. |
| crowd3 `000283` | +1.40 | Ours clean and complete; NeoVerse's laptop region shreds into blue-black noise; **MoVieS renders an empty room**. |

⛔⛔ **Against NeoVerse this is a trade, not a win, and the caption must say so.**
NeoVerse reconstructs the *subject* with far more detail — face, beard, glasses,
the blue laptop screen — and pays for it with speckle along every edge and
visible background corruption. Our +1.4 to +3.1 dB is PSNR preferring our
smooth, complete background over their noise. Against **vanilla and MoVieS** the
win is unambiguous: MoVieS renders an empty room in most of these frames.

⛔⛔ **crowd2 `000198` is the sharpest PSNR-rewards-absence trap found yet**:
+2.44 worst-case, and **ours is the only method that fails to render the man** —
he is a faint smear at the frame edge while NeoVerse *and* MoVieS both render
him solidly. We score well purely because our background is clean. Do not use
it, and keep it as an example of why the ranking is never the last word.

## The one sequence that wins on both grids
`crowd2` tops sheet 1 and sheet 2, against four different peers on two disjoint
frame sets. That is the strongest available evidence that its advantage is the
scene, not the protocol — it is the sequence to lead the qualitative section
with. (`crowd3` remains the best ours-vs-vanilla figure.)


---

# Dec 7 2026: four peers in ONE row — `figures/SIXWAY_best_all_peers.png`

The two-sheet split above was never a fact about the methods, only about which
frames each had been **run on**. 4DGT takes its held-out stems from our own run
(`--match_images`), so `GRID=ladder ./chain_4dgt.sh` re-runs it on the
phase-aligned grid: `cmp_4dgt/<key>_lad8`, 8 sequences, ~3 min each. The cmp8
run is kept and untouched — both are valid, they simply hold out different
frames. **StreamSplat still needs its own sheet**: its 512x288 is the only 16:9
render, and `compare_masked.py` resizes DOWN to the smallest. NeoVerse and 4DGT
are both natively 448x336 and MoVieS 518x392, so adding 4DGT does not shrink the
size the group is scored at.

`tools/make_ladder_panel.py` is now six columns (GT | vanilla | ours | 4DGT |
NeoVerse | MoVieS) and ranks by masked-dynamic margin as well as full-frame.

## 4DGT CHANGES THE RANKING — it is the binding comparator on many frames
420 shared frames, 300 banded, **102/300 beat vanilla and all three peers**
(it was 300/421 against two peers). The previous pick `crowd2 000173` **fell
from #3 to #10**: 4DGT renders it at 14.75 against NeoVerse's 13.14.

| frame | dyn | worst-case | ours | van | 4DGT | NeoVerse | MoVieS |
|---|---|---|---|---|---|---|---|
| crowd2 `000163` | 0.31 | **+3.03** | 17.62 | 12.76 | 14.59 | 13.81 | 14.54 |
| moving_obs `000153` | 0.72 | **+2.87** | 16.45 | 11.33 | 12.92 | 13.43 | 13.58 |
| moving_obs `000158` | 0.81 | **+2.81** | 16.40 | 12.48 | 11.87 | 12.55 | 13.58 |
| crowd2 `000158` | 0.38 | +2.70 | 16.07 | 10.77 | 12.63 | 11.99 | 13.37 |
| moving_obs `000163` | 0.88 | +2.49 | 15.97 | 13.38 | 11.65 | 13.48 | 12.64 |

## ✅ THE FIGURE: `moving_obs` 153 / 158 / 163
Three **consecutive held-out frames** of the same man carrying a cardboard box,
the top-3 full-frame margins on this grid, and the only candidates whose renders
survive inspection. Per column, consistently across all three rows:

| | what it renders |
|---|---|
| vanilla | ghost soup — the man duplicated three or four times, semi-transparent |
| **ours** | **one man, body and hands solid, on a clean chair/desk/microscope**; head smeared in 153 and 163, best in **158** |
| 4DGT | the man dissolves into dark mush; the room survives, he does not |
| NeoVerse | torso as solid as ours, but a **doubled head** and heavy black speckle over wall, chair, floor and box |
| MoVieS | **the man is gone** in all three — only his hands and the box remain |

`moving_obs 000158` is the single best frame: our man is the only one that is
both present and undoubled while the background stays clean. It is also #2 on
the masked-dynamic ranking (+3.33), so it is not a background artefact.

## ⛔ THREE candidates REJECTED on the renders — the ranking is never the last word
- **`crowd2 000163`, the #1 margin (+3.03), is a background win.** NeoVerse
  renders that face sharply; **ours doubles and smears it** and adds floating
  dark blobs. We win on PSNR because NeoVerse speckles the whole room.
- **`crowd3 000208` (+1.14): the second person is OCCLUDED in GT**, not absent.
  NeoVerse is not hallucinating him, it places him wrong — and its white-sweater
  man is clearly sharper than ours. Another background win.
- ⛔⛔ **The masked-dynamic ranking is ALSO an absence ranking.** Its top is
  dominated by `tum_halfsphere` (163, 183, 193, 198...), and on those frames
  **our render shows an empty aisle while NeoVerse and MoVieS render the
  person**. halfsphere is the marginal-mask sequence (dyn area 0.354), so its
  "dynamic" bucket is largely scoring background. Masking the metric does not
  escape the trap; only looking does.


---

# Dec 7 2026: StreamSplat's own sheet — `tools/make_ss_panel.py`

## Why it keeps its own sheet, and why 4DGT may still join that sheet
StreamSplat is the only peer that does not render 4:3. But it **SQUASHES, it does
not crop**: 512x288 holds the full field of view, compressed vertically (verified
on balloon frame 0, `tools/streamsplat_bonn_loo.py`). So resizing every 4:3 render
DOWN to 512x288 applies exactly the transform StreamSplat already applied, and all
five images land in identical geometry — **4DGT belongs in this row**. The sheet is
GT | vanilla | ours | 4DGT | StreamSplat, all on the cmp8 grid.
⛔⛔ Never resize StreamSplat UP to 4:3: that undoes the squash by stretching and
cost it ~5 dB the one time it was done.

## ⭐⭐⭐ THE CROSSING, COUNTED FRAME BY FRAME
Same 8 sequences, same frames, only StreamSplat's anchor spacing changes:

| rung | baseline | banded frames where ours beats van AND 4DGT AND StreamSplat |
|---|---|---|
| g16 | 0.27 s **[MATCHED]** | **36 / 258  (14%)** |
| g32 | 0.53 s | 93 / 271  (34%) |
| g64 | 1.07 s | 128 / 277  (46%) |
| g128 | 2.13 s | **136 / 277  (49%)** |

Monotone, and it is the crossing as a per-frame count rather than a mean. ⚠️ Even
at 2.13 s it is only 49% — against **three** peers at once, which is the honest
framing: not "we win", but "the fraction of frames we lead on triples as their
baseline grows while ours is fixed".

## ⚠️⚠️ ONLY g16 IS A MATCHED CONTEST
Our held-out view is 8 frames from its nearest source; so is StreamSplat's at g16.
The later rungs thin out THEIR anchors and leave ours fixed. The ladder figure
shows how each method degrades **as its own baseline grows**, not four matched
contests, and the column headers now say so. At the matched rung we lead on 14%
of frames — consistent with [[result-streamsplat-baseline-crossing]]: the claim is
STABILITY, not quality.

## ✅ `figures/SS_horizon_ladder.png` — the best figure of the two
GT | ours (fixed) | StreamSplat at 0.27 / 0.53 / 1.07 / 2.13 s, two rows
(`crowd2 000234`, `moving_obs 000159`). Honest about the short rung:
- **0.27 s**: StreamSplat is excellent — on `moving_obs` **clearly better than
  ours**, man and box crisp. On `crowd2` it has both people but speckled.
- **0.53 s**: still good; the second person starts to blur.
- **1.07 s**: breaks down — on `moving_obs` into a brown ochre wash, on `crowd2`
  the people vanish and the floor corrupts orange.
- **2.13 s**: a clean room with no people.
Ours is one image across the row, because our span never changes.

## ⭐⭐⭐ WHAT THE LONG RUNGS ACTUALLY SHOW — `figures/SS_wrong_moment.png`
⛔ **My first reading of the 1.07/2.13 s panels as "collapse" was WRONG.** At
long baselines StreamSplat renders a **clean, coherent image of a DIFFERENT
MOMENT**:

| frame | drew | MAE there | MAE at the frame asked for |
|---|---|---|---|
| crowd2 `000234` | raw **253** | **14.2** | 49.7 |
| moving_obs `000159` | raw **129** | **15.3** | 59.1 |

`moving_obs 129` is the empty room **before the man walks in** — the "empty room"
is not a deletion, it is an earlier timestep rendered almost exactly. Between
distant anchors its reconstruction **slips along the trajectory**. That is a far
more precise failure mode than "collapse", and a better thing to write.

### ⚠️ IT IS NOT A PAIRING BUG, AND NO PUBLISHED NUMBER IS AFFECTED — 3 checks
1. every `cmp_ss/<key>_g<G>/gt/<i>.png` is byte-equal to raw frame `i`;
2. the render videos are 1:1 with source frames — length `floor((N-1)/G)*G+1`,
   truncated at the last anchor, never resampled;
3. ⭐⭐ **the anchors, which were INPUTS, reconstruct at MAE 2.4–3.3 and match
   their OWN index at every gap** ⇒ the video is aligned; the slip is
   StreamSplat's, not our indexing.

### ⭐ The drift is diagnostic of each method, `ss.py drift <gap> <seq:frame>`
**ours draws its own frame at every site** (MAE@drew == MAE@asked); vanilla
drifts 5–40 frames (that IS the ghosting — it composites other timesteps); 4DGT
is *degenerate* rather than mistimed (high MAE everywhere); StreamSplat is the
only arm that is both clean and in the wrong place.

## ✅ `figures/SS_best_all_peers_g128.png` — the five-way at 2.13 s
`crowd2 000234` (+4.14, the top margin at every rung above g16), `moving_obs
000159` (+3.66, dyn 0.82), `crowd2 000164` (+3.34). Ours is the only method
rendering the movers in the right place; 4DGT dissolves them (and on `000164`
hallucinates a seated blonde figure); StreamSplat renders an empty room.

## ⛔ REJECTED: `crowd 000279` (+3.41, ranked 5th)
Confirms the standing trap — **StreamSplat renders two solid people there and we
render a transparent ghost**. Our margin is background only. Already flagged on
sheet 1; it survives into the 4DGT-aware ranking, so it must stay flagged.

## ⭐ `moving_obs` now tops BOTH sheets
`moving_obs 000158` leads the ladder-grid six-way and `000159` — the adjacent
held-out frame on the disjoint cmp8 grid — is #2 here. The same scene, scored
against five different peers on two disjoint frame sets.
