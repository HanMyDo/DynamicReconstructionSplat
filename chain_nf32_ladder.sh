#!/bin/bash
# =============================================================================
# THE HORIZON LADDER AT nf32, MATCHED INPUTS.
#
# WHY. The only baseline claim the thesis has is horizon-dependent: we lose at
# short spans and cross beyond ~6 s. The Nov 27 matched-input table measured a
# single rung -- nf32 stride 4, a 4.1 s span -- and we lost to NeoVerse 1/7.
# That is the rung where we were ALREADY KNOWN to lose, so it tests nothing.
# This walks the rungs that actually bracket the crossing.
#
# ⚠️ AT nf32 A WINDOW SPANS 31*S FRAMES, i.e. ~S seconds at 30 Hz -- NOT S/2 as
# in the old 16-frame ladder. Every "seconds" figure in the older notes has to
# be re-derived before it is compared with anything here.
#
# ⚠️ SEQUENCE LENGTH CAPS THE RUNG (counts from sequence-lengths memo):
#   sync2 358 -> 8 | balloon 439 -> 12 | crowd 928, removing 963, TUM -> 16+
# A row whose sequence is too short for a rung is skipped, not silently run on
# two windows.
#
# ⚠️ BASELINES ARE CAPPED AT --max_windows 60. We need ~50 paired frames per
# row, not the whole sequence; uncapped runs cost hours and change no number.
#
# ⛔ MoVieS gets no Dynamic Replica arm (no correct intrinsics preset) and its
# runner MUST have --poses vggt (the gt default is the 13.4 -> 23.4 dB trap)
# and MUST run from ~/MoVieS (its sys.path.append(".")).
#
# ⚠️⚠️ --batch_phase IS NOT OPTIONAL AND IS COMPUTED HERE, PER SEQUENCE AND RUNG.
# Our window index counts POSE-ASSOCIATED frames (VideoFrameDataset drops frames
# with no GT pose within max_dt) while the baselines count raw ones, so our
# held-out frames are the baselines' grid shifted by the drop count. Both sides
# then subsample by 5, so WITHOUT the phase the two sets are DISJOINT: measured
# 0 of 60 at every phase but one, and 59 of 60 at the right one. The published
# Nov 28 ladder had no phase and no stems, so it paired on the raw index and
# scored every one of our renders against a GT 1-3 frames behind -- worth
# 0.6-2.3 dB AGAINST us. tools/assoc_phase.py derives it; nothing is hardcoded,
# because the value depends on where in the sequence the dropped frames sit.
#
# USAGE:  ./chain_nf32_ladder.sh          # submit
#         DRY=1 ./chain_nf32_ladder.sh    # print the plan only
#         RUNGS="8 12" ./chain_nf32_ladder.sh
#         OURS_ONLY=1 TAGP=fx ./chain_nf32_ladder.sh   # re-render OUR arm only
# =============================================================================
set -uo pipefail
DRY="${DRY:-0}"
RUNGS="${RUNGS:-8 12 16}"
# OURS_ONLY: the baselines' renders are frame-named and were never affected by the
# pairing bug, so a re-render of our arm alone is a complete fix and costs 1/3.
OURS_ONLY="${OURS_ONLY:-0}"
ONLY="${ONLY:-}"             # EXACT key(s), space-separated list ok, e.g. ONLY=tum_xyz
MAXW="${MAXW:-60}"           # baseline --max_windows. Lower it for a quick look;
                             # ⛔ a row below ~50 paired frames is not quotable.
TAGP="${TAGP:-lad}"          # EVAL_DATE prefix; change it to keep old renders
START="${START:-0}"          # window range; 0 + 300 covers all 60 baseline windows
NWIN="${NWIN:-300}"
REPO="${REPO:-${HOME}/DynamicReconstructionSplat}"
MO="${HOME}/data/mask_out"
BONN="${HOME}/data/bonn/rgbd_bonn_dataset"
TUM="${HOME}/data/tum"
A512="output_dyn_masks_precomputed_cs512_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid"
A256="output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16"
A128="output_dyn_masks_precomputed_cs128_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16"
cd "${REPO}"; mkdir -p slurm_logs

# The adopted config minus the two flags that scale with window size.
F="--per_frame_dynamic --dyn_conf_opacity 4.0 --track_dynamic --dyn_motion_knn 8 \
--dyn_motion_strict --dyn_motion_pred_bandwidth 1.5 --dyn_motion_tracker raft \
--dyn_motion_max_disp_mult 3.0 --dyn_opacity_comp 1.0 --bg_color 1 1 1 \
--eval_loo --dyn_unsupported static --dyn_opacity_gain 4 --dyn_unsup_gain 0.25 \
--render_max_scale_frac 0.011 --image_size 392 518 --batch_stride 5 \
--dyn_nearest_source 4 --image_views 16 --src_window_dyn 8"

# ⭐ VAN_ONLY=1: the CONTROL arm on the BASELINE's frame grid.
# The lead/component ablation runs `van` at tag cmp8, whose held-out frames are a
# different residue class from the ladder's: cmp8 holds out ...139,144,149 while
# the ladder, phase-aligned to NeoVerse/MoVieS, holds out ...168,173,178. The two
# share ZERO frames, so vanilla cannot appear in a panel beside NeoVerse or
# MoVieS -- there is no frame both of them rendered. This runs `van` at the
# ladder's own phase so that panel becomes possible.
# Flags are the SHARED evaluation set from chain_ablation.sh verbatim: the
# dynamics group off, everything else identical to `ours`.
VAN_ONLY="${VAN_ONLY:-0}"
VAN="--eval_loo --bg_color 1 1 1 --render_max_scale_frac 0.011 \
--image_size 392 518 --batch_stride 5 --image_views 16"

# seq | key | root | intrinsics | mask | max rung
ROWS=(
"rgbd_bonn_crowd|crowd|${BONN}|bonn|${A256}|16"
"rgbd_bonn_removing_obstructing_box|removing|${BONN}|bonn|${A256}|16"
"rgbd_dataset_freiburg3_walking_xyz|tum_xyz|${TUM}|tum_fr3|${A256}|16"
"rgbd_dataset_freiburg3_walking_halfsphere|tum_halfsphere|${TUM}|tum_fr3|${A128}|16"
"rgbd_bonn_balloon|balloon|${BONN}|bonn|${A512}|12"
"rgbd_bonn_synchronous2|sync2|${BONN}|bonn|${A512}|8"
# The four Bonn sequences added Dec 5 2026 -- the only ones of the fourteen
# unused scenes whose masks are usable (the other ten mask most of the frame,
# see RESULTS_bonn_masks.md). Max rung is set by length: the chain needs
# 31*S + NWIN frames, so at the default NWIN=300 removing_non (494 frames)
# only fits stride 8 if NWIN is dropped to <=246. Use NWIN=240 for it.
"rgbd_bonn_crowd2|crowd2|${BONN}|bonn|${A256}|16"
"rgbd_bonn_crowd3|crowd3|${BONN}|bonn|${A256}|16"
"rgbd_bonn_moving_obstructing_box|moving_obs|${BONN}|bonn|${A256}|8"
"rgbd_bonn_removing_nonobstructing_box|removing_non|${BONN}|bonn|${A256}|8"
)

sub () { [ "${DRY}" = "1" ] && { echo "    DRY: $*" >&2; echo "0"; return; }; sbatch --parsable "$@"; }

for S in ${RUNGS}; do
  IDS=""; n=0
  echo "=== rung stride ${S}  (span $(awk -v s=${S} 'BEGIN{printf "%.1f", 31*s/30}') s)"
  for ROW in "${ROWS[@]}"; do
    IFS='|' read -r SEQ KEY ROOT INTR MASK MAXS <<< "${ROW}"
    # EXACT per key, and ONLY may be a space-separated list. This was
    # `case "${KEY}" in *${ONLY}*)`, a substring test: with crowd2 and crowd3
    # in the table, ONLY=crowd would silently run all three.
    if [ -n "${ONLY}" ]; then
      case " ${ONLY} " in *" ${KEY} "*) ;; *) continue ;; esac
    fi
    [ "${S}" -gt "${MAXS}" ] && { echo "  skip ${KEY}: rung ${S} > max ${MAXS}"; continue; }
    NF_SEQ=$(ls "${ROOT}/${SEQ}/rgb"/*.png "${ROOT}/${SEQ}/rgb"/*.jpg 2>/dev/null | wc -l)
    NMASK=$(ls "${MO}/${MASK}/${SEQ}/masks"/*.png 2>/dev/null | wc -l)
    if [ "${NF_SEQ}" -eq 0 ] || [ "${NMASK}" -lt "${NF_SEQ}" ]; then
      echo "  SKIP ${KEY}: frames=${NF_SEQ} masks=${NMASK}"; continue; fi
    # Need the window span plus room for the whole window range.
    if [ "$(( 31 * S + NWIN ))" -gt "${NF_SEQ}" ]; then
      echo "  SKIP ${KEY} s${S}: needs $(( 31 * S + NWIN )) frames, has ${NF_SEQ}"; continue; fi
    # THE PHASE. Derived from the association and from the frames the baseline
    # ACTUALLY rendered, so a baseline re-run at a different window_step cannot
    # leave this stale. No phase => no pairable frames => do not burn the GPU.
    # ⚠️ KEEP STDERR. This line used to end in `2>/dev/null`, so when the submitting
    # shell had the base conda env and assoc_phase.py died importing jaxtyping, all
    # TWELVE rows printed "found NO pairable phase" and nothing was submitted -- an
    # environment error wearing a data conclusion's clothes. assoc_phase.py now needs
    # numpy and nothing else, and exit 2 is its ONLY way of saying "no phase works".
    # Score against the baseline's ACTUALLY rendered frames when they exist. On a BRAND
    # NEW rung they do not yet, and assoc_phase then falls back to the assumed grid
    # `half + window_step*k` -- which is exactly what the baseline arms submitted below
    # will render (--window_step 5, held-out = w + 16*stride). Passing a non-existent
    # directory instead would find zero frames and report "no phase lands on the grid".
    NVD="${HOME}/NeoVerse/out/nf32_${KEY}_s${S}"
    [ -d "${NVD}" ] && MD="--movies_dir ${NVD}" || MD=""
    PH_OUT=$(python tools/assoc_phase.py --root "${ROOT}/${SEQ}" --num_frames 32 \
               --frame_stride "${S}" ${MD} 2>&1)
    PH_RC=$?
    PH=$(printf '%s\n' "${PH_OUT}" | awk '/^ *--batch_phase/{print $2" "$4}')
    if [ -z "${PH}" ]; then
      if [ "${PH_RC}" -eq 2 ]; then
        echo "  SKIP ${KEY} s${S}: no phase lands on the baseline's grid -- see its table"
      else
        echo "  ⛔ ${KEY} s${S}: assoc_phase.py FAILED (exit ${PH_RC}). This says NOTHING"
        echo "     about the data. Last lines of its output:"
        printf '%s\n' "${PH_OUT}" | tail -4 | sed 's/^/       /'
      fi
      continue
    fi
    PHASE="${PH%% *}"; NPAIR="${PH##* }"   # not `set --`: that clobbers $1..
    echo "  ${KEY} s${S}  frames=${NF_SEQ}  --batch_phase ${PHASE} (${NPAIR} pairable)"
    n=$((n + 1))

    if [ "${VAN_ONLY}" = "1" ]; then
      ARM_SPEC="van=${VAN} --batch_phase ${PHASE}"
    else
      ARM_SPEC="ours=${F} --batch_phase ${PHASE}"
    fi

    J=$(EVAL_DATE="${TAGP}${S}" sub --job-name=lad --dependency=singleton --time=08:00:00 \
        --gres=gpu:1 --export=ALL,DATA_ROOT="${ROOT}",INTRINSICS="${INTR}" \
        slurm_probe_hex.sh baseline "${MO}/${MASK}" "${SEQ}" 32 "${S}" "${START}" "${NWIN}" \
        "${ARM_SPEC}")
    IDS="${IDS}:${J}"
    # VAN_ONLY adds the control to an EXISTING ladder tag: its peers are already
    # rendered and re-running them would overwrite them with the same thing.
    if [ "${OURS_ONLY}" = "1" ] || [ "${VAN_ONLY}" = "1" ]; then continue; fi

    J=$(sub --job-name=lad --dependency=singleton --partition=gpu --gres=gpu:1 \
        --cpus-per-task=8 --time=04:00:00 \
        --output="slurm_logs/nv_${KEY}_s${S}_%j.out" --error="slurm_logs/nv_${KEY}_s${S}_%j.out" \
        --wrap ". /opt/miniforge3/etc/profile.d/conda.sh; conda activate neoverse; \
cd ${REPO}; . ./slurm_gpu_env.sh; python tools/neoverse_bonn_loo.py \
--seq_dir ${ROOT}/${SEQ} --out \${HOME}/NeoVerse/out/nf32_${KEY}_s${S} \
--frames 32 --stride ${S} --window_step 5 --max_windows ${MAXW}")
    IDS="${IDS}:${J}"

    case "${SEQ}" in dynrep_*) ;; *)
      J=$(sub --job-name=lad --dependency=singleton --partition=gpu --gres=gpu:1 \
          --cpus-per-task=8 --time=04:00:00 \
          --output="slurm_logs/mv_${KEY}_s${S}_%j.out" --error="slurm_logs/mv_${KEY}_s${S}_%j.out" \
          --wrap ". /opt/miniforge3/etc/profile.d/conda.sh; conda activate movies; \
. ${REPO}/slurm_gpu_env.sh; cd \${HOME}/MoVieS; python ${REPO}/tools/movies_bonn_loo.py \
--seq_dir ${ROOT}/${SEQ} --out \${HOME}/MoVieS/out/nf32_${KEY}_s${S} \
--frames 32 --stride ${S} --window_step 5 --max_windows ${MAXW} --poses vggt --intrinsics ${INTR}")
      IDS="${IDS}:${J}" ;;
    esac
  done

  if [ "${DRY}" != "1" ] && [ -n "${IDS}" ]; then
    # afterany, not afterok: one dead sequence should not cost the whole rung.
    sub --job-name=ladscore --dependency="afterany${IDS}" --partition=gpu --gres=gpu:1 \
      --cpus-per-task=8 --time=03:00:00 \
      --output="slurm_logs/score_lad${S}_%j.out" --error="slurm_logs/score_lad${S}_%j.out" \
      --wrap ". /opt/miniforge3/etc/profile.d/conda.sh; conda activate dynrec; \
cd ${REPO}; . ./slurm_gpu_env.sh; TAG=${TAGP}${S} S=${S} ./chain_score_nf32.sh" >/dev/null
    echo "  -> ${n} sequence(s), scoring queued -> nf32_table_${TAGP}${S}.md"
  fi
done

echo "----"
[ "${DRY}" = "1" ] && { echo "DRY RUN -- nothing submitted."; exit 0; }
echo "in the morning:  cat ${REPO}/nf32_table_${TAGP}*.md"
echo "⚠️ check each score log for 'paired NN frames BY STEM' -- a count near 59 means"
echo "   the phase landed; 'paired 0' or a missing BY STEM means it did not."
