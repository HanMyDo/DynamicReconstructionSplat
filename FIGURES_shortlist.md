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
