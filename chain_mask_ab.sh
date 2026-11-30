#!/bin/bash
# =============================================================================
# MASK A/B: the adopted render config `F`, unchanged, against two mask sets.
#
# ONE VARIABLE. Both arms of every pair share F byte-for-byte, the same chunk
# size, the same window set and the same sequence; only --dyn_mask_dir differs.
# That is the whole point -- Oct 15 produced four other changes (the moved%
# diagnostic, per_window.json, --global_flow_thresh, a directory rename) and
# none of them may enter this comparison. Three are inert by construction and
# --global_flow_thresh was measured and REJECTED, so it is not passed.
#
# CHUNK IS MATCHED PER PAIR, not fixed globally: the flow detector host-OOMs
# (`Killed`) at chunk 512 past ~950 frames, so long sequences must run at 256
# (128 for TUM halfsphere, whose cs256 attempt was killed). Pairing a 512 arm
# against a 256 arm would make chunk size a second variable.
#
# WHY A PNG GUARD. Nine zero-count mask directories exist under ~/data/mask_out
# from failed runs, and the eval only checks that a directory EXISTS -- on
# Oct 15 two box-sequence evals died in one second against Sep 25 stubs. A short
# directory here aborts its own pair and leaves the rest of the chain alone,
# rather than being discovered in the morning.
#
# USAGE:  EVAL_DATE=mab ./chain_mask_ab.sh            # submit
#         DRY=1 ./chain_mask_ab.sh                     # print and check only
# =============================================================================
set -uo pipefail

TAG="${EVAL_DATE:-mab}"
DRY="${DRY:-0}"
# Refuse a new-mask set whose mean dynamic fraction is implausible. crowd 0.183
# and TUM xyz 0.192 pass; removing 0.836 and halfsphere 0.436 do not.
MAX_AREA="${MAX_AREA:-0.35}"
REPO="${REPO:-${HOME}/DynamicReconstructionSplat}"
MO="${HOME}/data/mask_out"   # --dyn_mask_dir takes the TOP-LEVEL dir;
                              # eval appends /<sequence>/masks itself.
BONN="${HOME}/data/bonn/rgbd_bonn_dataset"
TUM="${HOME}/data/tum"
cd "${REPO}"

# The adopted config, copied verbatim from REPRODUCE_FIGURES.md "THE CURRENT
# RECIPE". Do NOT rebuild it from memory: a from-memory version once dropped
# --dyn_conf_opacity 4.0, which is worth +0.52 psnr.
#
# ⚠️ This was STALE until Nov 28 2026: it held the Oct 14 config and so missed
# --image_size 392 518 (adopted Oct 18 as a CORRECTNESS fix -- the 448 square
# squashes a 4:3 scene by 25% and sits off VGGT's training distribution) and
# --src_window_dyn 4. The Oct 16 four-sequence mask table was produced with the
# older F and cannot be reproduced from this script as it now stands.
F="--per_frame_dynamic --dyn_conf_opacity 4.0 --track_dynamic --dyn_motion_knn 8 \
--dyn_motion_strict --dyn_motion_pred_bandwidth 1.5 --dyn_motion_tracker raft \
--dyn_motion_max_disp_mult 3.0 --dyn_opacity_comp 1.0 --bg_color 1 1 1 \
--eval_loo --image_views 8 --dyn_unsupported static --dyn_opacity_gain 4 \
--dyn_unsup_gain 0.25 --render_max_scale_frac 0.011 --image_size 392 518 \
--src_window_dyn 4 --dyn_nearest_source 4"

# F with the four opacity flags REMOVED. They multiply opacity INSIDE the mask,
# so two mask sets of different area differ in global brightness and density
# whichever one is correct -- Trap 2 of the Oct 15 crowd validation. Any arm that
# changes mask AREA (the depth veto changes it by ~12%) must be judged here too,
# not on the tuned config alone. Use with NEUTRAL=1.
FN="--per_frame_dynamic --track_dynamic --dyn_motion_knn 8 \
--dyn_motion_strict --dyn_motion_pred_bandwidth 1.5 --dyn_motion_tracker raft \
--dyn_motion_max_disp_mult 3.0 --bg_color 1 1 1 \
--eval_loo --image_views 8 --dyn_unsupported static \
--render_max_scale_frac 0.011 --image_size 392 518 \
--src_window_dyn 4 --dyn_nearest_source 4"
# An if-block, not `[ ... ] && ...`: the latter returns 1 when NEUTRAL is unset,
# which is fine today but becomes a silent early exit the moment anyone adds
# `set -e` to line 26. That exact pattern just killed both veto arms of this A/B.
if [ "${NEUTRAL:-0}" = "1" ]; then
  F="${FN}"
  TAG="${TAG}n"
fi

# Window SAMPLING, not render config: starts 0,5,10..., which is exactly the set
# MoVieS/NeoVerse slide through, and ~5x cheaper than step 1. Identical in both
# arms, so it cannot shift the comparison.
SAMPLE="--batch_stride 5"

NF=16          # 16-frame window, as every published ladder rung
STRIDE=8       # the 4 s rung (baseline seconds = STRIDE / 2)

# ONLY / OLD_DIR / NEW_DIR: compare an ARBITRARY pair of mask sets on ONE sequence,
# instead of the hardcoded Oct-15 old-vs-new rows. Everything else -- the neutral
# config, the PNG guard, the area guard, both arms in one allocation -- is unchanged,
# which is the point: a new mask question gets the protocol that is already trusted
# rather than a fresh one-off sbatch with its own mistakes.
#   ONLY=halfsphere OLD_DIR=..._an16_ctl NEW_DIR=..._an16_veto0p08w10 \
#     NEUTRAL=1 EVAL_DATE=veto ./chain_mask_ab.sh
# ⚠️ MAX_AREA still applies to NEW_DIR. Raise it deliberately (MAX_AREA=0.5) if the
# pair you are comparing is legitimately above it -- the adopted removing_obstructing_box
# set is 0.466 -- but never silently: that guard caught a 2.5x runaway on crowd.
ONLY="${ONLY:-}"

# seq | chunk | old mask set | new mask set | data root | intrinsics
ROWS=(
"rgbd_bonn_balloon|512|output_dyn_masks_precomputed_cs512_r518_st3_fs1_m6_otsu2_glob|output_dyn_masks_precomputed_cs512_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid|${BONN}|bonn"
"rgbd_bonn_synchronous2|512|output_dyn_masks_precomputed_cs512_r518_st3_fs1_m6_otsu2_glob|output_dyn_masks_precomputed_cs512_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid|${BONN}|bonn"
"rgbd_bonn_crowd|256|output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_otsu2_glob|output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16|${BONN}|bonn"
"rgbd_bonn_removing_obstructing_box|256|output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_otsu2_glob|output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16|${BONN}|bonn"
"rgbd_dataset_freiburg3_walking_xyz|256|output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_otsu2_glob|output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16|${TUM}|tum_fr3"
"rgbd_dataset_freiburg3_walking_halfsphere|128|output_dyn_masks_precomputed_cs128_r518_st3_fs1_m6_otsu2_glob|output_dyn_masks_precomputed_cs128_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16|${TUM}|tum_fr3"
)

n_ok=0; n_skip=0; SKIPPED=""
for ROW in "${ROWS[@]}"; do
  IFS='|' read -r SEQ CHUNK OLDM NEWM ROOT INTR <<< "${ROW}"
  case "${SEQ}" in *${ONLY}*) ;; *) continue ;; esac
  OLDM="${OLD_DIR:-${OLDM}}"; NEWM="${NEW_DIR:-${NEWM}}"
  NFRAMES=$(ls "${ROOT}/${SEQ}/rgb"/*.png "${ROOT}/${SEQ}/rgb"/*.jpg 2>/dev/null | wc -l)
  N_OLD=$(ls "${MO}/${OLDM}/${SEQ}/masks"/*.png 2>/dev/null | wc -l)
  N_NEW=$(ls "${MO}/${NEWM}/${SEQ}/masks"/*.png 2>/dev/null | wc -l)

  # Both arms must cover the sequence. Unequal counts are as bad as missing
  # ones: the two arms would then be scored over different frames.
  if [ "${NFRAMES}" -eq 0 ] || [ "${N_OLD}" -lt "${NFRAMES}" ] || [ "${N_NEW}" -lt "${NFRAMES}" ]; then
    echo "SKIP ${SEQ}: frames=${NFRAMES} old=${N_OLD} new=${N_NEW}  (need both >= frames)"
    SKIPPED="${SKIPPED} ${SEQ}"; n_skip=$((n_skip + 1)); continue
  fi
  # AREA GUARD. A mask set can have every frame present and still be unusable:
  # SAM video propagation with no growth rail took removing_obstructing_box to 0.836
  # mean dynamic fraction (84% of the image) and TUM halfsphere to 0.436, against
  # crowd 0.183 and balloon 0.109. Nothing downstream notices -- the arm just scores
  # a different scene. Read it from the precompute's own meta.json.
  AREA=$(python3 -c "import json,sys;print('%.4f'%json.load(open(sys.argv[1]))['dyn_fraction_mean'])" \
           "${MO}/${NEWM}/${SEQ}/meta.json" 2>/dev/null || echo "nan")
  if python3 -c "import sys;a=sys.argv[1];sys.exit(0 if a!='nan' and float(a)<=${MAX_AREA} else 1)" "${AREA}"; then
    :
  else
    echo "SKIP ${SEQ}: new-mask dyn_fraction_mean=${AREA} > ${MAX_AREA} (propagation ran away)"
    SKIPPED="${SKIPPED} ${SEQ}"; n_skip=$((n_skip + 1)); continue
  fi
  echo "OK   ${SEQ}: frames=${NFRAMES} old=${N_OLD} new=${N_NEW} chunk=${CHUNK} intr=${INTR} area=${AREA}"
  n_ok=$((n_ok + 1))
  [ "${DRY}" = "1" ] && continue

  # Both arms in ONE allocation so they share the model load and cannot drift
  # apart through a cluster change between two separate jobs.
  # JOBNAME/NGPU: join an existing singleton group instead of forming a second one.
  # Slurm hands out cards a running job already occupies and a gpu:1 job cannot route
  # around it (cgroup-isolated) -- that cost 6 OOM'd jobs once. JOBNAME=lad NGPU=2 queues
  # this behind whatever `lad` work is already running rather than beside it.
  EVAL_DATE="${TAG}" sbatch --job-name="${JOBNAME:-mab}" --dependency=singleton \
    --time=08:00:00 --gres=gpu:"${NGPU:-1}" \
    --export=ALL,DATA_ROOT="${ROOT}",INTRINSICS="${INTR}" \
    slurm_probe_hex.sh baseline "${MO}/${OLDM}" "${SEQ}" "${NF}" "${STRIDE}" 0 99999 \
      "old=${F} ${SAMPLE} --dyn_mask_dir ${MO}/${OLDM}" \
      "new=${F} ${SAMPLE} --dyn_mask_dir ${MO}/${NEWM}"
done

echo "----"
if [ "${DRY}" = "1" ]; then
  echo "DRY RUN -- nothing submitted. ${n_ok} pair(s) would run, ${n_skip} skipped:${SKIPPED:-none}"
else
  echo "submitted ${n_ok} pair(s), skipped ${n_skip}:${SKIPPED:-none}"
fi
echo "tag=${TAG}  ->  output_probe_frozen_{old,new}_<seq>_${TAG}/"
echo "metrics.json for the aggregate, per_window.json to re-slice to busy windows."
