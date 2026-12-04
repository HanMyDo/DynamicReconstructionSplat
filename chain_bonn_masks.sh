#!/bin/bash
# =============================================================================
# Dynamic masks for the Bonn sequences we have not used yet.
#
# Masks are the gate on everything else: our ours/van arms, 4DGT and StreamSplat
# all score against them, and psnr_dynamic/psnr_static are NOT comparable across
# different mask sets. So this runs the ADOPTED Oct 15 recipe verbatim --
# flow detector + SAM 2 whole-sequence propagation -- and nothing else.
#
#   args: 10=flow 11=otsu2 16=global_post 18=sam(2=video) 20=sam_video_global 21=anchors
#   -> output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16
#
# ⛔ Do NOT pass arg 22 (--global_flow_thresh). Measured and rejected: a global
# Otsu lands on the residual tail, seeds collapse 4.39% -> 0.48%.
#
# CHUNK 256 FOR EVERYTHING. 512 host-OOMs ("Killed") at 963 frames; 256 fits and
# takes ~28 min for 928 frames.
#
# ANCHORS 16 FOR EVERYTHING, deliberately. The recipe says --sam_anchors scales
# with length (8 at ~440, 16 at ~930), and denser is the safe direction: denser
# detection measurably cut mask false positives (dyn-frac 0.299 -> 0.219). Fixing
# it at 16 also keeps ONE output directory name, which is what every downstream
# chain hardcodes as A256 -- a per-sequence anchor count would mean a per-sequence
# mask path and a whole class of silent mismatch.
# ⚠️ kidnapping_box (1091) and kidnapping_box2 (1294) are the two sequences where
# 16 anchors is sparser than the recipe's ratio (one per 68 and 81 frames against
# crowd's one per 58). CHECK THOSE TWO MASKS VISUALLY before trusting their numbers.
#
# Usage:  ./chain_bonn_masks.sh                 # submit all 14
#         ONLY=crowd2 ./chain_bonn_masks.sh
#         DRY=1 ./chain_bonn_masks.sh
# =============================================================================
set -uo pipefail

REPO="${REPO:-${HOME}/DynamicReconstructionSplat}"
BONN="${HOME}/data/bonn/rgbd_bonn_dataset"
MO="${HOME}/data/mask_out"
SET="output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16"
cd "${REPO}"
mkdir -p slurm_logs

# key | sequence directory name            (frame counts in comments)
ROWS=(
"crowd2|rgbd_bonn_crowd2"                                   #  895
"crowd3|rgbd_bonn_crowd3"                                   #  854
"kidnapping|rgbd_bonn_kidnapping_box"                       # 1091
"kidnapping2|rgbd_bonn_kidnapping_box2"                     # 1294
"moving_non|rgbd_bonn_moving_nonobstructing_box"            #  778
"moving_non2|rgbd_bonn_moving_nonobstructing_box2"          #  937
"moving_obs|rgbd_bonn_moving_obstructing_box"               #  590
"moving_obs2|rgbd_bonn_moving_obstructing_box2"             #  783
"placing_non|rgbd_bonn_placing_nonobstructing_box"          #  721
"placing_non2|rgbd_bonn_placing_nonobstructing_box2"        #  677
"placing_non3|rgbd_bonn_placing_nonobstructing_box3"        #  662
"placing_obs|rgbd_bonn_placing_obstructing_box"             #  998
"removing_non|rgbd_bonn_removing_nonobstructing_box"        #  494
"removing_non2|rgbd_bonn_removing_nonobstructing_box2"      #  903
)

for ROW in "${ROWS[@]}"; do
  IFS='|' read -r KEY SEQ <<< "${ROW}"
  [ -n "${ONLY:-}" ] && [ "${ONLY}" != "${KEY}" ] && continue
  if [ ! -d "${BONN}/${SEQ}/rgb" ]; then echo "MISSING ${BONN}/${SEQ}/rgb"; continue; fi

  OUT="${MO}/${SET}/${SEQ}/masks"
  N=$(ls "${BONN}/${SEQ}/rgb" | wc -l)
  if [ -d "${OUT}" ]; then
    H=$(ls "${OUT}" | wc -l)
    if [ "${H}" -ge "${N}" ]; then echo "SKIP ${KEY}: ${H}/${N} masks already there"; continue; fi
    echo "    ${KEY}: partial (${H}/${N}), redoing"
  fi

  echo "=== ${KEY}  ${SEQ}  (${N} frames)"
  [ "${DRY:-0}" = "1" ] && continue
  JID=$(sbatch --parsable --job-name=lad --dependency=singleton \
    --export=ALL,DATA_ROOT="${BONN}" --gres=gpu:1 \
    slurm_precompute_masks_hex.sh "${SEQ}" 256 518 3 1 6 per_frame mean 64 flow 2 \
      0 0 0 0 1 0 2 0 1 16)
  echo "    submitted ${JID}"
done

echo "=== masks land in ${MO}/${SET}/<seq>/masks"
