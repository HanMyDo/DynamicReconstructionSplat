#!/bin/bash
# =============================================================================
# THE CONTROLLED ABLATION AT A CHOSEN SPAN: our dynamics handling, on vs off.
#
# WHY A SECOND RUN OF AN ABLATION WE ALREADY HAVE. `rb2` measured ours-vs-van at
# stride 4 (a 4.1 s window) and is a strong table -- +3.39 dB, 7/7 sequences,
# 92.5% of 10016 paired samples. But the BASELINE claim lives at 8-16 s, and at
# 4.1 s we are only at parity with NeoVerse. So the lead ablation currently sits
# next to the headline instead of supporting it, and a reader is entitled to ask
# whether the mechanism still pays where we claim to win. This answers that.
#
# ⚠️ WINDOW COUNT IS THE WHOLE BALLGAME. windows = NWIN / batch_stride, so the
# default NWIN=250 at batch_stride 5 gives 50 windows x 32 views = 1600 paired
# samples per sequence, matching rb2. The FIRST attempt at this ablation (`rb`,
# NWIN=20 -> FOUR windows) read crowd +0.03 dB and looked like a null; the same
# two arms at 50 windows read +1.61. Do not lower NWIN to save time -- a sparse
# ablation is a different number, not a faster one.
#
# ⚠️ SEQUENCE LENGTH CAPS THE RUNG: a row needs 31*S + NWIN + 10 frames. At
# S=8 with the default NWIN that is 508, so only crowd(928), removing(963),
# tum_xyz(859) and halfsphere(1067) qualify -- which is exactly the four-sequence
# set the baseline table uses. balloon(439), sync2(358) and both Dynamic Replica
# scenes(300) are too short and are SKIPPED, not silently run on a few windows.
# They remain covered by the s4 table; say so rather than implying 7 sequences.
#
# ⛔ NO --batch_phase HERE, and that is not an oversight. The phase exists to
# align OUR window index with an EXTERNAL baseline's frame index. Both arms of an
# ablation are our own code scoring the identical (window, view) grid, so the
# join is exact by construction. Adding a phase would shift both arms equally and
# change nothing except the frames covered.
#
# ⭐ BOTH ARMS RUN IN ONE JOB. slurm_probe_hex.sh takes any number of `name=flags`
# specs after its seven positional arguments and runs them in sequence, so the two
# arms share one allocation, one card and one model load. That halves the job count
# and removes "it ran on a different GPU" as an explanation for any difference.
#
# ⚠️ ONE CARD, ONE JOB AT A TIME. --gres=gpu:1 and --dependency=singleton on the
# shared `lad` name. We were asked to stop holding GPUs we do not compute on; see
# the header of slurm_gpu_env.sh before widening either.
#
# USAGE:  ./chain_ablation.sh              # stride 8
#         DRY=1 ./chain_ablation.sh        # print the plan only
#         RUNGS="8 16" ./chain_ablation.sh
#         ONLY=crowd ./chain_ablation.sh
#         COMPONENTS=1 TAGP=cmp ./chain_ablation.sh   # five arms, the decomposition
#         SPLIT=1 TAGP=cmp ./chain_ablation.sh       # the `fix` arm, same tag
#         SAMP=1 TAGP=cmp ./chain_ablation.sh        # the `samp` arm, same tag
#         KSWEEP=1 TAGP=sw ./chain_ablation.sh        # src_window_dyn 4/6/8/12
#         COMPONENTS=1 TAGP=cmp ARMS="pfd trk gate" ./chain_ablation.sh
#                                           # only the arms that are still missing
# =============================================================================
set -uo pipefail
DRY="${DRY:-0}"
RUNGS="${RUNGS:-8}"
ONLY="${ONLY:-}"             # EXACT key(s), space-separated list ok (see below)
TAGP="${TAGP:-ab}"           # EVAL_DATE prefix -> tag `ab8`, dirs *_ab8
START="${START:-10}"         # matches rb2, so the two spans cover the same region
NWIN="${NWIN:-250}"          # ⛔ 250/5 = 50 windows. See the warning above.
REPO="${REPO:-${HOME}/DynamicReconstructionSplat}"
MO="${HOME}/data/mask_out"
BONN="${HOME}/data/bonn/rgbd_bonn_dataset"
TUM="${HOME}/data/tum"
A256="output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16"
A128="output_dyn_masks_precomputed_cs128_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16"

# Dynamic Replica is the ONLY dataset with per-frame GT foreground masks, so it
# is the only place the "both arms scored under OUR masks" caveat can be
# answered. GTMASK=1 swaps the dynrep rows onto the ground-truth set; one
# variable changes, everything else is identical.
# ⚠️ Use a DIFFERENT TAGP for the two runs or the output dirs collide.
# ⚠️ These scenes are 300 frames: stride 8 does not fit. Use RUNGS=4 NWIN=150.
if [ "${GTMASK:-0}" = "1" ]; then DREP_MASK="gtmask"; else DREP_MASK="${A256}"; fi
cd "${REPO}"; mkdir -p slurm_logs

# SHARED: evaluation flags only, no dynamics. Every arm starts from exactly this,
# so any difference between arms is the dynamics flags and nothing else. Recovered
# from output_probe_frozen_van_crowd_rb2's own eval_config.json rather than written
# from memory, so this table and the rb2 one compare the same control.
SHARED="--eval_loo --bg_color 1 1 1 --render_max_scale_frac 0.011 \
--image_size 392 518 --batch_stride 5 --image_views 16"

# The relocation group: find each dynamic gaussian's match in the neighbouring
# frames with RAFT and move it there. On its own it has no displacement limit.
TRK="--track_dynamic --dyn_motion_knn 8 --dyn_motion_strict \
--dyn_motion_pred_bandwidth 1.5 --dyn_motion_tracker raft"

VAN="${SHARED}"
# TREATMENT: the adopted config, byte-identical to the ladder's F.
OURS="--per_frame_dynamic --dyn_conf_opacity 4.0 --track_dynamic --dyn_motion_knn 8 \
--dyn_motion_strict --dyn_motion_pred_bandwidth 1.5 --dyn_motion_tracker raft \
--dyn_motion_max_disp_mult 3.0 --dyn_opacity_comp 1.0 --bg_color 1 1 1 \
--eval_loo --dyn_unsupported static --dyn_opacity_gain 4 --dyn_unsup_gain 0.25 \
--render_max_scale_frac 0.011 --image_size 392 518 --batch_stride 5 \
--dyn_nearest_source 4 --image_views 16 --src_window_dyn 8"

# --- COMPONENTS=1: five arms instead of two -------------------------------------
# `ours vs van` proves the mechanism works and says nothing about which part earns
# it. This decomposes it. The arms are NOT a naive nesting, because the two halves
# of the mechanism are alternatives rather than a stack:
#
#   van   the control: movers reconstructed as ordinary static geometry.
#   pfd   DELETE: --per_frame_dynamic zeroes the opacity of every gaussian the flow
#         says moved. Expected to give a clean background and a missing/transparent
#         person -- the documented "malformed, transparent" failure.
#   trk   RELOCATE: move them instead, with NO displacement limit. Expected to be
#         BAD: the displacement tail is what produced the brown wash. This arm is in
#         the table to show why the clamp exists, not because it is a candidate.
#   gate  THE MECHANISM: pfd + trk + --dyn_motion_max_disp_mult 3.0. Relocate where
#         the tracks support it, drop where they do not.
#         ⚠️ WITHOUT the clamp, pfd+trk is BIT-IDENTICAL to pfd alone -- pfd deletes
#         exactly the gaussians flow moves. The clamp is what makes this arm a third
#         thing rather than a duplicate of `pfd`, so it is the one flag that must
#         never be dropped from it, and `pfd` vs `gate` is the contrast that pays.
#   ours  the adopted config: gate + the opacity/source refinements that were each
#         adopted on their own evidence (conf_opacity, opacity_comp, unsupported
#         static, opacity_gain, unsup_gain, nearest_source 4, src_window_dyn 8).
#
# So: van->pfd and van->trk are the two alternatives, pfd->gate is the clamp plus
# relocation, gate->ours is the refinement group. Four readable steps.
COMPONENTS="${COMPONENTS:-0}"
PFD_ARM="${SHARED} --per_frame_dynamic"
TRK_ARM="${SHARED} ${TRK}"
GATE_ARM="${SHARED} --per_frame_dynamic ${TRK} --dyn_motion_max_disp_mult 3.0"

# --- SPLIT=1: the one arm that splits `gate -> ours` --------------------------
# The Dec 3 run measured gate->ours at +0.79 overall and +2.23 dynamic, the single
# largest contribution in the table -- but that step bundles two kinds of flag that
# the project has deliberately kept apart (see the standing note on judging by
# renders): the SAMPLING/POLICY changes, each of which removes a cause, and the
# three OPACITY knobs, which only change how bright a misplaced gaussian is and
# were all adopted on PSNR deltas alone.
#
#   fix   gate + --dyn_nearest_source 4 + --src_window_dyn 8 + --dyn_unsupported
#         static + --dyn_unsup_gain 0.25.  OPACITY KNOBS OFF.
#
# Then `fix - gate` is what the real fixes earn and `ours - fix` is what the
# bandaids earn, and the thesis can say which. Run it under the SAME TAG as the
# five-arm job (TAGP=cmp -> ...._cmp8): the grid flags are identical, so the new
# directory joins straight against the existing gate/ours without re-running them.
# One arm, ~18 min per sequence.
FIX_ARM="${GATE_ARM} --dyn_nearest_source 4 --src_window_dyn 8 \
--dyn_unsupported static --dyn_unsup_gain 0.25"

# --- SAMP=1: the only VALID finer cut inside gate -> ours ----------------------
# `fix` above did NOT cleanly separate fixes from bandaids, because it split a
# matched pair: --dyn_unsup_gain 0.25 cuts unrelocatable dynamic gaussians to a
# quarter weight and --dyn_opacity_gain 4 multiplies dynamic opacity back up by
# four. Applying the cut without its counterweight made every mover faint -- the
# arm deleted one of crowd w225's two people and rendered none at all on xyz w35,
# which is where its -1.41 dynamic came from. So that contrast measures the pair
# being broken, not the value of the sampling flags.
#
#   samp  gate + --dyn_nearest_source 4 + --src_window_dyn 8, and NOTHING else:
#         the unsupported policy stays `drop` and the opacity gain stays 1.0, so
#         the pair is left intact at its default rather than half-applied.
#
# `samp - gate` is then the honest contribution of the two sampling flags: one
# relocated copy from the nearest source instead of all of them, and a clipped
# source window for movers. Same tag as the rest, so it joins without re-running.
SAMP_ARM="${GATE_ARM} --dyn_nearest_source 4 --src_window_dyn 8"

# --- KSWEEP=1: tune --src_window_dyn AT nf32, where it was never measured -----
# `--src_window_dyn` clips how many source frames contribute composited copies of
# a MOVER (static gaussians are untouched). K=4 was adopted on a sweep run at
# nf16; the nf32 ladder commit 84f74cd silently rescaled it to 8 and does not
# mention the change. 8 is the same FRACTION of a 32-frame window, which is a
# reasonable analogy and is why it went unnoticed -- but the quantity being
# clipped is a COUNT of splatted copies, and whether the invariant is the count
# or the fraction is exactly what was never tested. The nf16 sweep found a sharp
# optimum that trades the two buckets against each other (dyn 4 beat dyn 8 by
# +0.11 psnr / +0.025 ssim / -0.030 lpips / +1.06 static, while dyn 8 won dynamic
# by +0.81), and the component ablation makes the sampling pair the biggest lever
# in the refinement group. So this is the one value in `F` with documented
# headroom that has never been tuned in the regime we publish in.
#
# ONE VARIABLE. Each arm is `F` with K substituted and nothing else touched.
# K=4 and 6 test the count hypothesis (the nf16 optimum carried over literally),
# K=12 tests the other direction, and K=8 IS `F` -- it reruns the adopted config
# in the same allocation, so it doubles as a replication check against the cmp8
# `ours` arm (expect agreement inside the 0.006 dB noise floor).
OURS_BASE="${OURS% --src_window_dyn 8}"
if [ "${OURS_BASE}" = "${OURS}" ]; then
  echo "ERROR: --src_window_dyn 8 is no longer the last token of OURS;" >&2
  echo "       the KSWEEP arms would not be single-variable. Fix OURS_BASE." >&2
  exit 1
fi
KS="${KS:-4 6 8 12}"

if [ "${KSWEEP:-0}" = "1" ]; then
  SPECS=()
  for _k in ${KS}; do SPECS+=("k${_k}=${OURS_BASE} --src_window_dyn ${_k}"); done
elif [ "${SAMP:-0}" = "1" ]; then
  SPECS=("samp=${SAMP_ARM}")
elif [ "${SPLIT:-0}" = "1" ]; then
  SPECS=("fix=${FIX_ARM}")
elif [ "${COMPONENTS}" = "1" ]; then
  SPECS=("van=${VAN}" "pfd=${PFD_ARM}" "trk=${TRK_ARM}" "gate=${GATE_ARM}" "ours=${OURS}")
else
  SPECS=("ours=${OURS}" "van=${VAN}")
fi

# --- ARMS="pfd trk gate": run only SOME of the arms the mode defines ----------
# A component table is built up over weeks, not in one shot. At tag `cmp8`,
# `ours` and `van` already exist for all eight sequences -- they ARE the lead
# table -- while `pfd`, `trk` and `gate` exist for only the original four. Re-
# running the two arms that are already there would burn a card to rewrite
# byte-identical output, and on a shared machine that is the whole cost of the
# job for none of the benefit.
#
# ⭐ ARMS FILTERS, IT NEVER REDEFINES. The arm strings above are untouched, so an
# arm run tonight is flag-for-flag the arm run in December and joins the existing
# ones without re-running them. A name that matches nothing is an error rather
# than an empty job, because a typo here would otherwise look like a clean run
# that produced no directories.
ARMS="${ARMS:-}"
if [ -n "${ARMS}" ]; then
  SEL=()
  for SPEC in "${SPECS[@]}"; do
    case " ${ARMS} " in *" ${SPEC%%=*} "*) SEL+=("${SPEC}") ;; esac
  done
  if [ "${#SEL[@]}" -eq 0 ]; then
    echo "ERROR: ARMS='${ARMS}' matched none of: ${SPECS[*]%%=*}" >&2
    exit 1
  fi
  SPECS=("${SEL[@]}")
fi

# seq | key | root | intrinsics | mask
ROWS=(
"rgbd_bonn_crowd|crowd|${BONN}|bonn|${A256}"
# --- Dynamic Replica, converted into the Bonn layout by tools/dynrep_to_bonn.py.
# `bonn` intrinsics is what the earlier dynrep runs used: only bonn/tum_fr* exist
# as presets, and it does not matter for us because VGGT predicts its own
# geometry. It is what blocked MoVieS on this dataset, not us.
"dynrep_06dcf6|dr_06dcf6|${BONN}|bonn|${DREP_MASK}"
"dynrep_0cde48|dr_0cde48|${BONN}|bonn|${DREP_MASK}"
"dynrep_151c87|dr_151c87|${BONN}|bonn|${DREP_MASK}"
"dynrep_216ba3|dr_216ba3|${BONN}|bonn|${DREP_MASK}"
"rgbd_bonn_removing_obstructing_box|removing|${BONN}|bonn|${A256}"
"rgbd_dataset_freiburg3_walking_xyz|tum_xyz|${TUM}|tum_fr3|${A256}"
"rgbd_dataset_freiburg3_walking_halfsphere|tum_halfsphere|${TUM}|tum_fr3|${A128}"
# --- the 14 Bonn sequences added Dec 4 2026; masks via chain_bonn_masks.sh ---
"rgbd_bonn_crowd2|crowd2|${BONN}|bonn|${A256}"
"rgbd_bonn_crowd3|crowd3|${BONN}|bonn|${A256}"
"rgbd_bonn_kidnapping_box|kidnapping|${BONN}|bonn|${A256}"
"rgbd_bonn_kidnapping_box2|kidnapping2|${BONN}|bonn|${A256}"
"rgbd_bonn_moving_nonobstructing_box|moving_non|${BONN}|bonn|${A256}"
"rgbd_bonn_moving_nonobstructing_box2|moving_non2|${BONN}|bonn|${A256}"
"rgbd_bonn_moving_obstructing_box|moving_obs|${BONN}|bonn|${A256}"
"rgbd_bonn_moving_obstructing_box2|moving_obs2|${BONN}|bonn|${A256}"
"rgbd_bonn_placing_nonobstructing_box|placing_non|${BONN}|bonn|${A256}"
"rgbd_bonn_placing_nonobstructing_box2|placing_non2|${BONN}|bonn|${A256}"
"rgbd_bonn_placing_nonobstructing_box3|placing_non3|${BONN}|bonn|${A256}"
"rgbd_bonn_placing_obstructing_box|placing_obs|${BONN}|bonn|${A256}"
"rgbd_bonn_removing_nonobstructing_box|removing_non|${BONN}|bonn|${A256}"
"rgbd_bonn_removing_nonobstructing_box2|removing_non2|${BONN}|bonn|${A256}"
)

sub () { [ "${DRY}" = "1" ] && { echo "    DRY: $*" >&2; echo "0"; return; }; sbatch --parsable "$@"; }

for S in ${RUNGS}; do
  n=0
  echo "=== ablation stride ${S}  (span $(awk -v s=${S} 'BEGIN{printf "%.1f", 31*s/30}') s, $(( NWIN / 5 )) windows)"
  for ROW in "${ROWS[@]}"; do
    IFS='|' read -r SEQ KEY ROOT INTR MASK <<< "${ROW}"
    # EXACT, not substring. This was `case "${KEY}" in *${ONLY}*)`, which meant
    # ONLY=removing_non also selected removing_non2 and ONLY=moving_obs also
    # selected moving_obs2 -- two sequences whose masks are broken (dynfrac 0.712
    # and 0.587, the whole frame masked). They ran, produced plausible-looking
    # output, and make_ablation_table.py globs output_probe_frozen_ours_*_<tag>,
    # so they would have been folded into the mean silently. Exact match also
    # makes this chain agree with chain_4dgt.sh and chain_streamsplat.sh.
    # ONLY may be a space-separated list; the padding keeps each entry exact,
    # so "removing_non" still never selects "removing_non2".
    if [ -n "${ONLY}" ]; then
      case " ${ONLY} " in *" ${KEY} "*) ;; *) continue ;; esac
    fi
    NF_SEQ=$(ls "${ROOT}/${SEQ}/rgb"/*.png "${ROOT}/${SEQ}/rgb"/*.jpg 2>/dev/null | wc -l)
    NMASK=$(ls "${MO}/${MASK}/${SEQ}/masks"/*.png 2>/dev/null | wc -l)
    if [ "${NF_SEQ}" -eq 0 ] || [ "${NMASK}" -lt "${NF_SEQ}" ]; then
      echo "  SKIP ${KEY}: frames=${NF_SEQ} masks=${NMASK}"; continue; fi
    NEED=$(( 31 * S + NWIN + START ))
    if [ "${NEED}" -gt "${NF_SEQ}" ]; then
      echo "  SKIP ${KEY} s${S}: needs ${NEED} frames, has ${NF_SEQ}"; continue; fi
    echo "  ${KEY} s${S}  frames=${NF_SEQ}  -> ${#SPECS[@]} arms in one job"
    n=$((n + 1))
    EVAL_DATE="${TAGP}${S}" sub --job-name=lad --dependency=singleton --time=08:00:00 \
      --gres=gpu:1 --export=ALL,DATA_ROOT="${ROOT}",INTRINSICS="${INTR}" \
      slurm_probe_hex.sh baseline "${MO}/${MASK}" "${SEQ}" 32 "${S}" "${START}" "${NWIN}" \
      "${SPECS[@]}" >/dev/null
  done
  echo "  -> ${n} sequence(s) queued for tag ${TAGP}${S}"
done

echo "----"
[ "${DRY}" = "1" ] && echo "DRY RUN -- nothing submitted." && exit 0
cat <<MSG
When the jobs finish, build the table (no GPU, instant):

  python3 tools/make_ablation_table.py --tag ${TAGP}${RUNGS// /} --out RESULTS_ablation_${TAGP}${RUNGS// /}.md

It refuses any row whose two arms disagree about the window grid, and prints the
recovered definition of \`van\` above the table.
MSG
