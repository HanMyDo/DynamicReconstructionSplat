# Figure pack

Rendered from the committed comparison directories on the cluster. Every panel
is a real held-out frame — no frame here was reconstructed from an input view.

Each `panel_*` filename ends in `_dynNN`, the masked dynamic area of that frame
in per cent. A panel with a low number has little mover in it and is a
background result, not a dynamics one.

## Use with the caveats

The `panel_*` figures were chosen as **best cases** (`FIGURES_shortlist.md`,
`tools/rank_frames_by_advantage.py`). Print any of them next to the means in
`RESULTS_baselines_8seq.md`, never instead of them.

| file | what it shows | safe caption |
|---|---|---|
| `panel_A_headline_crowd3_000293` | GT │ ours │ NeoVerse │ MoVieS. Ours renders the grey-sweater man solidly — colour, pose, blue collar, arm, hand. NeoVerse shreds him into comb artifacts with a duplicated head. MoVieS deletes him: empty room. | the headline qualitative figure |
| `panel_A_headline_crowd3_000288` | the same pattern one frame earlier | shows 000293 is not a fluke |
| `panel_B_crowd2_vs_movies_000298` | MoVieS leaves large black holes where the two people were | ⚠️ MoVieS only — NeoVerse's person is *sharper* than ours in this frame |
| `panel_B_crowd_vs_4dgt_000279` | 4DGT renders a see-through ghost, the desk visible through his body | 4DGT only |
| `panel_B_crowd2_vs_4dgt_000159` | both dissolve the two people into smears, ours less so | ⚠️ StreamSplat at 0.27 s beats us in this frame |
| `panel_C_trap_removing_non_000153` | **the GT contains no person** — she has left the frame. Ours matches the empty room; NeoVerse hallucinates her. | ⛔ only as "NeoVerse hallucinates a subject after they leave the frame" — never as a dynamics result |

## Not best cases — these two are evidence

| file | what it shows |
|---|---|
| `LIMITATION_mask_inversion.png` | Two DyCheck scenes, our mask overlaid in red, recipe verbatim with no retuning. **teddy**: the mask tracks the bear precisely and leaves the jacket, trousers and shoes alone — the detector transfers to a completely different capture style. **space-out**: the mask inverts — the whole wall, the chairs and the floor are flagged, with a rim around the seated man *excluded*. He is sitting still while the camera orbits, so parallax dominates the flow residual. This is the same failure as the ten rejected Bonn sequences, in one legible frame. See `RESULTS_masks.md`. |
| `VALIDATION_gtmask_equivalence.png` | Dynamic Replica 0cde48, two frames. Columns: GT, ours under **our** masks, ours under **ground-truth** masks, then the two masks. The two renders are indistinguishable; the ablation moves 0.02 dB. See `RESULTS_gtmask_replication.md`. |

| `components_crowd3_w0155.png` | The five-arm decomposition on Bonn crowd3, window 155. GT │ van │ pfd │ trk │ gate │ ours. `van` is a wall of overlapping translucent ghosts; **`pfd` is a spotless empty room with every mover deleted** and still scores +0.21 overall; `gate` clears the room but leaves the man a faint wash; **`ours` is the only arm that renders him solidly**. Print this beside the component table. See `RESULTS_ablation_components.md`. |

## Regenerating

```
cd ~/DynamicReconstructionSplat
PY=/data/hanmydo/conda/envs/dynrec/bin/python
$PY tools/make_peer_panel.py --out-dir figures --title A_headline_crowd3 \
  --frames 000293.png 000288.png \
  --cmp NeoVerse=cmp_lad8/crowd3_neoverse_s8 MoVieS=cmp_lad8/crowd3_movies_s8
```

⚠️ NeoVerse/MoVieS live under `cmp_lad8`, 4DGT and StreamSplat under `cmp_4dgt`
/ `cmp_ss`. The two groups hold out **disjoint** frames and cannot share a row;
`make_peer_panel.py` refuses rather than pairing the wrong frames.

## `SIXWAY_best_all_peers.png` (Dec 7 2026)
GT | vanilla | ours | 4DGT | NeoVerse | MoVieS on `moving_obs` 153/158/163,
three consecutive held-out frames. Built after re-running 4DGT on the ladder
grid, so four peers finally share a row. Caption honestly: ours is the only
method rendering one undoubled man on a clean room; **NeoVerse's torso is as
good as ours** and it pays in speckle; 4DGT and MoVieS lose the man.

```
GRID=ladder ./chain_4dgt.sh          # once, puts 4DGT on the ladder grid
$PY tools/make_ladder_panel.py rank  # 4DGT now enters the worst-case margin
$PY tools/make_ladder_panel.py panel figures/SIXWAY_best_all_peers.png \
  moving_obs:153 moving_obs:158 moving_obs:163
```

⛔ StreamSplat still cannot join: 512x288 is the only 16:9 render, and
`compare_masked.py` resizes down to the smallest, which would cost it ~5 dB.

## `SS_horizon_ladder.png` / `SS_best_all_peers_g128.png` (Dec 7 2026)
StreamSplat's own sheet, at 512x288. It squashes 4:3 into 16:9 rather than
cropping, so resizing the other renders down to its size puts everyone in the
same geometry and 4DGT can share the row.

```
$PY tools/make_ss_panel.py rank 128          # or 16 / 32 / 64
$PY tools/make_ss_panel.py ladder figures/SS_horizon_ladder.png \
  crowd2:234 moving_obs:159
$PY tools/make_ss_panel.py panel figures/SS_best_all_peers_g128.png 128 \
  crowd2:234 moving_obs:159 crowd2:164
```

⚠️⚠️ Caption the ladder carefully: **only the 0.27 s column is matched** to our
arm (both 8 frames from the held-out view). The later rungs thin StreamSplat's
anchors while ours stays fixed. At the matched rung we lead on 14% of frames —
the claim is stability, not quality. ⛔ `crowd 000279` is a rejected frame:
StreamSplat renders the people there better than we do.

## `SS_wrong_moment.png` (Dec 7 2026)
Why StreamSplat's long rungs look "empty": it renders a clean image of a
different moment. `moving_obs 159` -> raw 129, the room before the man enters.
Not a pairing bug (anchors verified aligned at every gap).

```
$PY tools/make_ss_panel.py drift 128 crowd2:234 moving_obs:159
$PY tools/make_ss_panel.py drawn figures/SS_wrong_moment.png 128 \
  crowd2:234 moving_obs:159
```
