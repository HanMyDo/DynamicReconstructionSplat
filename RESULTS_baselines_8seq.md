# NeoVerse and MoVieS over eight sequences, at the 8.3 s rung

Both peers at nf32 / stride 8, the rung the 4DGT and StreamSplat tables also use.
Deltas are **ours minus baseline**; for LPIPS, negative favours us. Both arms are
scored under *our* masks, so `dynamic` and `static` are not comparable to any
table built on a different mask set.

## Provenance — two tags, one rung

The rows come from two scoring passes at the same rung and the same config:

| half | tag | rendered | n | why separate |
|---|---|---|---|---|
| crowd, removing, tum_xyz, tum_halfsphere | `fx8` | Nov 29 | 59 | the pairing-fix re-render |
| crowd2, crowd3, moving_obs, removing_non | `lad8` | Dec 5 | 41–48 | added with the Bonn expansion |

They are comparable: nothing under `src/` that renders or scores changed between
them (the only `src/` commits in the window touch `sam_video_complete.py`, mask
generation, and the depth veto they add was measured and **not adopted**). The
new four's masks use the adopted Oct 15 recipe verbatim. `n` differs because
`removing_non` has only 494 frames, which forces `NWIN=240` at stride 8.

⚠️ The original four's `lad8` renders are from **Nov 27 and pair 0 frames** — they
predate the `--batch_phase` fix. `nf32_table_lad8.md` therefore holds only the new
four, and `fx8` is the correct source for the others. Do not read `lad8` as the
eight-sequence table.

## The table

| sequence | n | vs MoVieS overall | dyn | static | vs NeoVerse overall | dyn | static |
|---|---|---|---|---|---|---|---|
| crowd | 59 | +0.89 | +1.74 | −0.58 | +1.42 | −0.83 | +3.98 |
| removing | 59 | −0.04 | −1.46 | +1.40 | +1.69 | −2.13 | +3.87 |
| tum_halfsphere | 59 | −0.60 | +1.22 | −1.46 | +2.45 | +1.58 | +2.68 |
| tum_xyz | 59 | −0.19 | +1.65 | −0.44 | +3.83 | +0.38 | +4.23 |
| crowd2 | 48 | +1.53 | **+2.91** | −1.10 | +0.25 | −2.24 | +2.61 |
| crowd3 | 41 | +1.28 | **+2.44** | −1.38 | +0.07 | −2.65 | +2.77 |
| moving_obs | 48 | +0.21 | +0.97 | −0.63 | **−1.63** | −2.11 | −0.96 |
| removing_non | 48 | −0.06 | −1.22 | +1.66 | +2.41 | **−2.99** | **+6.56** |

| | overall | dynamic | static | SSIM | LPIPS |
|---|---|---|---|---|---|
| **vs MoVieS** | +0.38 (4/8) | **+1.03 (6/8)** | −0.32 (2/8) | +0.019 (8/8) | +0.003 (4/8) |
| **vs NeoVerse** | **+1.31 (7/8)** | −1.37 (2/8) | **+3.22 (7/8)** | +0.173 (8/8) | −0.080 (7/8) |

## ⭐⭐⭐ The finding: the two peers fail in opposite ways

This is the most useful thing in the table, and it is not "we win".

- **MoVieS loses on moving content and wins on background.** We take dynamic
  **6/8 (+1.03)** but static only **2/8 (−0.32)**, so overall is a coin flip
  (4/8, +0.38).
- **NeoVerse is the exact mirror.** We take static **7/8 (+3.22)** and overall
  **7/8 (+1.31)**, and lose dynamic **6/8 (−1.37)**.

A claim of the form "we beat the feed-forward peers" is false for both. The
defensible statement is that each peer is strong on exactly the half of the frame
the other is weak on, and we are the only one of the three that is not bottom on
either half. SSIM is the one metric we take **8/8 against both**.

⚠️ **The NeoVerse static margin is a failure-mode measurement, not a quality
one.** `renders-say-no-superiority-claim`: on crowd our +4 dB static is NeoVerse
hallucinating a crowd while we render an empty room. The same caution applies to
the +6.56 on `removing_non`, where our own ablation renders show **both our arms
delete the walking person**. Report these as different ways of being wrong.

⛔ **`moving_obs` is the only sequence where NeoVerse beats us outright** (−1.63
overall, and the only negative static). It is also the sequence whose windows
include dynfrac-1.00 close-ups of the box pressed against the lens, where every
method fails. It is the honest worst case and should appear in the table.

## ⭐⭐⭐ The renders, all four new sequences — read before quoting any row

`tools/make_peer_panel.py`, frames ranked by masked-dynamic area. Two panels per
sequence, because the lad8 and cmp8 protocols hold out different phases and share
no frame: `GT | ours | NeoVerse | MoVieS` and `GT | ours | 4DGT | SS 0.27 s | SS 2.13 s`.

**The table's story is confirmed, and it is not flattering on moving content.**

| | renders the mover? | background |
|---|---|---|
| ours | partly (crowd2/crowd3 blobs), **not at all on removing_non** | **sharpest in the set** |
| NeoVerse | **yes, best of all peers** | speckle and banding artifacts |
| StreamSplat 0.27 s | **yes, near-photographic** | good |
| MoVieS | **no — empty room** | clean |
| 4DGT | **no — empty room** | clean but soft |
| StreamSplat 2.13 s | no, hex-mesh collapse | collapsed |

- ⭐ **crowd2 / crowd3 confirm the opposite-failure-modes finding directly.**
  MoVieS renders a completely empty room; NeoVerse renders the people with far
  more detail than we do but sprays dark speckle across wall and floor. We sit
  between: background clean, one person solid, the other a blob.
- ⛔⛔ **`removing_non` is the case that must be stated, not buried.** We score
  **+2.41 overall and +6.56 static** there — and the renders show **we delete the
  walking person outright, leaving flat wall, while NeoVerse renders her clearly**
  (maroon sweater, jeans, visible leg) and StreamSplat at 0.27 s does too. 4DGT
  deletes her like us. Our margin on that row is background cleanliness, full
  stop. It is the sharpest "failure mode, not quality" case in the thesis.
- ⛔ **`moving_obs`: the metric and the render agree that NeoVerse is better.**
  Their man in blue overalls is sharp and the box keeps its edge line and printed
  text; we smear the man and wash the box out; MoVieS tears the body into
  fragments. The −1.63 is real, not an artifact of the mask.
- ⭐ **The StreamSplat ladder is visible in one panel.** On crowd2 at 0.27 s their
  render is the best in the row after GT; at 2.13 s it is hex-mesh rubble while
  ours is unchanged. That panel is the stability claim and the quality caveat in
  a single figure.
- ⚠️ Our own new failure: on crowd2 the red-plaid man **loses his colour entirely**
  and renders as a pale blob. Not a mask problem — the geometry is there, the
  appearance is not.

### What this licenses

We are the **best background reconstructor** in the feed-forward set and
competitive overall. We do **not** lead on moving content, and two peers
(NeoVerse, StreamSplat at short baseline) visibly beat us there. Write that.

## Relation to the earlier MoVieS claim

`baseline-movies-bonn-poses` recorded the MoVieS result as **dynamic-only**, with
the overall crossing seen on synchronous2 alone. Eight sequences at this rung
support that exactly: dynamic 6/8, overall 4/8. The two strongest dynamic margins
are the new sequences (crowd2 +2.91, crowd3 +2.44), so the dynamic claim is now
carried by more than one scene — but the overall claim still is not there.

## Reproducing

```
# the four new sequences (our arm + both peers + scoring), one GPU at a time
source /opt/miniforge3/etc/profile.d/conda.sh && conda activate dynrec
RUNGS=8 NWIN=240 ONLY="crowd2 crowd3 moving_obs removing_non" ./chain_nf32_ladder.sh
```

⚠️ `conda activate dynrec` is required **in the submitting shell**: `assoc_phase.py`
runs there, and without it every row reports `⛔ assoc_phase.py FAILED (exit 127)`.
The chain prints ⛔ rather than SKIP for this precise reason — an environment error
must not look like a data conclusion.

⚠️ Adding a sequence needs it in **both** `chain_nf32_ladder.sh` and
`chain_score_nf32.sh`; they keep separate `ROWS` lists, and the ladder alone will
render both peers and then score nothing.
