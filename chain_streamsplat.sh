#!/bin/bash
# =============================================================================
# StreamSplat as a fourth peer: the temporal-baseline ladder, per sequence.
#
# SUBMITS one batch job per sequence (shared `lad` name + --dependency=singleton,
# same as chain_ablation.sh and chain_4dgt.sh), so one card at a time and losing
# the SSH session cannot kill a run. Each job does depths once, then every gap,
# then extraction, pairing and scoring.
#
# ⛔⛔ --resume IS MANDATORY AND FAILS SILENTLY. `resume` defaults to None, extra
# args go to tyro.cli, and load_model_weights ends in load_state_dict(strict=False)
# -- so without it the model runs RANDOMLY INITIALISED and emits smooth pastel
# noise with no error at all. Cost a full diagnosis round on 4 Dec 2026.
#
# ⛔ splat_inference.py does NOT overwrite: a second run into the same output dir
# writes render_video_1.mp4 and leaves _0. We rm -rf each dir first so there is
# exactly one video and the runner's stale-video guard never has to fire.
#
# ⚠️ THE TEMPORAL BASELINE IS G/2, not G: a held-out frame is at most G/2 from an
# anchor. G=16 is the rung matched to our --frame_stride 8.
#
# Usage:  ./chain_streamsplat.sh                 # submit all four sequences
#         ONLY=removing ./chain_streamsplat.sh
#         GAPS="16 32" ONLY=crowd ./chain_streamsplat.sh
#         DRY=1 ./chain_streamsplat.sh           # print the plan, submit nothing
# =============================================================================
set -uo pipefail

REPO="${REPO:-${HOME}/DynamicReconstructionSplat}"
SS="${SS:-${HOME}/StreamSplat}"
SSD="${SSD:-${HOME}/data/streamsplat}"
BONN="${HOME}/data/bonn/rgbd_bonn_dataset"
TUM="${HOME}/data/tum"
MO="${HOME}/data/mask_out"
TAG="${TAG:-cmp8}"
GAPS="${GAPS:-16 32 64 128}"
A256="output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16"
A128="output_dyn_masks_precomputed_cs128_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16"

cd "${REPO}"
mkdir -p cmp_ss slurm_logs "${SSD}"

# key | our output_probe suffix | sequence dir | mask set
ROWS=(
"crowd|crowd|${BONN}/rgbd_bonn_crowd|${A256}"
"removing|removing_obstructing_box|${BONN}/rgbd_bonn_removing_obstructing_box|${A256}"
"tum_xyz|rgbd_dataset_freiburg3_walking_xyz|${TUM}/rgbd_dataset_freiburg3_walking_xyz|${A256}"
"tum_halfsphere|rgbd_dataset_freiburg3_walking_halfsphere|${TUM}/rgbd_dataset_freiburg3_walking_halfsphere|${A128}"
# --- the 14 Bonn sequences added Dec 4 2026; masks via chain_bonn_masks.sh ---
"crowd2|crowd2|${BONN}/rgbd_bonn_crowd2|${A256}"
"crowd3|crowd3|${BONN}/rgbd_bonn_crowd3|${A256}"
"kidnapping|kidnapping_box|${BONN}/rgbd_bonn_kidnapping_box|${A256}"
"kidnapping2|kidnapping_box2|${BONN}/rgbd_bonn_kidnapping_box2|${A256}"
"moving_non|moving_nonobstructing_box|${BONN}/rgbd_bonn_moving_nonobstructing_box|${A256}"
"moving_non2|moving_nonobstructing_box2|${BONN}/rgbd_bonn_moving_nonobstructing_box2|${A256}"
"moving_obs|moving_obstructing_box|${BONN}/rgbd_bonn_moving_obstructing_box|${A256}"
"moving_obs2|moving_obstructing_box2|${BONN}/rgbd_bonn_moving_obstructing_box2|${A256}"
"placing_non|placing_nonobstructing_box|${BONN}/rgbd_bonn_placing_nonobstructing_box|${A256}"
"placing_non2|placing_nonobstructing_box2|${BONN}/rgbd_bonn_placing_nonobstructing_box2|${A256}"
"placing_non3|placing_nonobstructing_box3|${BONN}/rgbd_bonn_placing_nonobstructing_box3|${A256}"
"placing_obs|placing_obstructing_box|${BONN}/rgbd_bonn_placing_obstructing_box|${A256}"
"removing_non|removing_nonobstructing_box|${BONN}/rgbd_bonn_removing_nonobstructing_box|${A256}"
"removing_non2|removing_nonobstructing_box2|${BONN}/rgbd_bonn_removing_nonobstructing_box2|${A256}"
)

source /opt/miniforge3/etc/profile.d/conda.sh

for ROW in "${ROWS[@]}"; do
  IFS='|' read -r KEY SUF SEQ MASK <<< "${ROW}"
  # space-padded word match: ONLY may be a list, and "removing_non" still
  # never matches "removing_non2" the way a substring test did.
  if [ -n "${ONLY:-}" ]; then
    case " ${ONLY} " in *" ${KEY} "*) ;; *) continue ;; esac
  fi
  [ -n "${INJOB:-}" ] && [ "${INJOB}" != "${KEY}" ] && continue

  OURS="output_probe_frozen_ours_${SUF}_${TAG}/images"
  if [ ! -d "${OURS}" ];     then echo "MISSING ours: ${OURS}"; continue; fi
  if [ ! -d "${SEQ}/rgb" ];  then echo "MISSING seq: ${SEQ}/rgb"; continue; fi

  if [ -z "${INJOB:-}" ]; then
    echo "=== ${KEY}  gaps='${GAPS}'  -> cmp_ss/${KEY}_g*"
    if [ "${DRY:-0}" = "1" ]; then continue; fi
    JID=$(sbatch --parsable --job-name=lad --dependency=singleton \
      --gres=gpu:1 --cpus-per-task=8 --time=04:00:00 \
      --output="${REPO}/slurm_logs/ss_${KEY}_%j.out" \
      --error="${REPO}/slurm_logs/ss_${KEY}_%j.err" \
      --wrap "INJOB=${KEY} GAPS='${GAPS}' bash ${REPO}/chain_streamsplat.sh")
    echo "    submitted ${JID}"
    continue
  fi

  # ---- depths, once per sequence -------------------------------------------
  DEPTH="${SSD}/${KEY}_depth"
  NEED=$(ls "${SEQ}/rgb" | wc -l)
  HAVE=$(ls "${DEPTH}" 2>/dev/null | wc -l)
  conda activate StreamSplat
  if [ "${HAVE}" != "${NEED}" ]; then
    echo "=== depths ${KEY}: have ${HAVE}, need ${NEED}"
    rm -rf "${DEPTH}"
    # The script runs from inside the StreamSplat checkout (it imports
    # model.depth_wrapper), so the repo copy is the source of truth and is
    # pushed over every time -- otherwise a fix here never reaches the run.
    cp -f "${REPO}/streamsplat_depth_flat.py" "${SS}/streamsplat_depth_flat.py"
    # WORKERS=0 when /dev/shm is full: the worker queue's semaphore lives there
    # and a full /dev/shm fails it with Errno 28, which used to be swallowed.
    if ! ( cd "${SS}" && python streamsplat_depth_flat.py \
        --input_dir "${SEQ}/rgb" --output_dir "${DEPTH}" \
        --num_workers "${WORKERS:-8}" ); then
      echo "FAILED depths ${KEY} -- nothing downstream can run"
      BAD=1; continue
    fi
  else
    echo "=== depths ${KEY}: reusing ${HAVE}"
  fi

  for G in ${GAPS}; do
    OUT="${SSD}/${KEY}_out_gap${G}"
    echo "=== ${KEY} gap ${G} (baseline $(awk -v g=${G} 'BEGIN{printf "%.2f", g/60}') s)"
    rm -rf "${OUT}"
    ( cd "${SS}" && python splat_inference.py \
        --input_frames_path "${SEQ}/rgb" --input_depths_path "${DEPTH}" \
        --output_dir "${OUT}" --frame_gap "${G}" --batch_size 1 \
        --resume checkpoints/streamsplat.safetensors ) \
      || { echo "FAILED inference ${KEY} gap ${G}"; BAD=1; continue; }
  done

  # ---- extract held-out frames, pair by stem, score -------------------------
  conda activate dynrec
  cd "${REPO}"
  for G in ${GAPS}; do
    OUT="${SSD}/${KEY}_out_gap${G}"
    LOO="${SSD}/loo_${KEY}_g${G}"
    CMP="cmp_ss/${KEY}_g${G}"
    [ -f "${OUT}/render_video_0.mp4" ] || { echo "MISSING video ${OUT}"; BAD=1; continue; }
    rm -rf "${LOO}" "${CMP}"
    python tools/streamsplat_bonn_loo.py \
      --video "${OUT}/render_video_0.mp4" --seq_dir "${SEQ}" --frame_gap "${G}" \
      --out "${LOO}" --match_images "${OURS}" \
      || { echo "FAILED loo ${KEY} gap ${G}"; BAD=1; continue; }
    python tools/build_movies_comparison.py \
      --movies_dir "${LOO}" --ours_images "${OURS}" --bonn_rgb "${SEQ}/rgb" \
      --mask_dir "${MO}/${MASK}/$(basename "${SEQ}")/masks" \
      --out "${CMP}" 2>&1 | grep -E "paired|SKIPPED" || true
    python tools/compare_masked.py \
      --gt_dir "${CMP}/gt" --a "${CMP}/ours" --a_panels 2 --a_label ours \
      --b "${CMP}/movies" --b_label StreamSplat --mask_dir "${CMP}/mask" --lpips \
      2>&1 | tee "slurm_logs/ss_${KEY}_g${G}.txt"
  done
done

if [ -z "${INJOB:-}" ]; then
  echo "=== submitted; watch with: squeue -u \$USER   then  slurm_logs/ss_*.out"
else
  if [ "${BAD:-0}" = "1" ]; then
    echo "=== FAILED ${INJOB}: a step above did not run; the tables are stale or absent"
    exit 1
  fi
  echo "=== done ${INJOB}; tables in slurm_logs/ss_${INJOB}_g*.txt"
fi
