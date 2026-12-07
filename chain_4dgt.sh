#!/bin/bash
# =============================================================================
# 4DGT as a third feed-forward peer, scored against our cmp8 arms.
#
# Two passes per sequence, deliberately in different conda envs: VGGT predicts
# the cameras in `movies` (which bundles it), 4DGT consumes them in `4dgt`. The
# full checkpoint is 14.5 GB and runs here WITHOUT flash attention, so putting
# both models on one card is asking for an OOM that looks like a 4DGT failure.
#
# ⚠️ HELD-OUT FRAMES COME FROM OUR RUN (--match_images). A regular grid shares
# ZERO stems with our cmp8 crowd arm: our eval indexes a pose-filtered frame
# list, so the two land in different residue classes mod 5. Measured, not feared.
#
# ⚠️ --intrinsics MUST match the sequence. The wrong preset is a ~1.4% focal
# error and a ~10 px principal-point shift handed to the baseline as input.
#
# SUBMITS one batch job per sequence; it does not compute anything itself, so
# losing the SSH session cannot kill a run. Each job does all four steps (poses,
# 4DGT, pair, score) in one allocation, because the pose cache is written and read
# inside it and a split would have to hand a file between two queue slots.
#
# ⚠️ ONE CARD, ONE JOB AT A TIME: --gres=gpu:1 and --dependency=singleton on the
# shared `lad` name, same as chain_ablation.sh, so these queue behind any ablation
# that is already running rather than competing with it for the four hex cards.
#
# Usage:  ./chain_4dgt.sh              # submit all four sequences
#         ONLY=tum_xyz ./chain_4dgt.sh
#         DRY=1 ./chain_4dgt.sh        # print the plan, submit nothing
#         INJOB=crowd bash chain_4dgt.sh   # the body, as the job runs it
#         GRID=ladder ./chain_4dgt.sh  # score on the NeoVerse/MoVieS grid instead
# =============================================================================
set -uo pipefail

REPO="${REPO:-${HOME}/DynamicReconstructionSplat}"
FDGT="${FDGT:-${HOME}/4DGT}"
BONN="${HOME}/data/bonn/rgbd_bonn_dataset"
TUM="${HOME}/data/tum"
MO="${HOME}/data/mask_out"
TAG="${TAG:-cmp8}"
STRIDE="${STRIDE:-8}"
# GRID=ladder puts 4DGT on the PHASE-ALIGNED grid instead -- the residue class
# NeoVerse and MoVieS hold out. The two grids are DISJOINT (cmp8 holds out frames
# = 4 mod 5, the ladder = 3 mod 5), so any one frame can carry 4DGT or those two
# but never both, and a figure with all four peers in one row is impossible until
# 4DGT is re-run here. Nothing is shared between the two: the pose cache, the
# render dir and cmp_4dgt/ all carry the grid in their name, so the cmp8 numbers
# published in RESULTS_4dgt.md cannot be overwritten by a ladder run.
# @@ The ladder's `ours` lives under TWO tags: fx8 for the original four and lad8
# for the four added in December (the first four also HAVE lad8 dirs, but those are
# the PRE---batch_phase ones and pair zero frames). Same rule as ourstag() in
# tools/make_ladder_panel.py; getting it wrong yields an empty intersection, not
# an error.
GRID="${GRID:-cmp}"
FX8=" crowd removing tum_xyz tum_halfsphere "
A256="output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16"
A128="output_dyn_masks_precomputed_cs128_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16"

cd "${REPO}"
mkdir -p "cmp_4dgt" slurm_logs

# key | our output_probe suffix | sequence dir | intrinsics preset | mask set
ROWS=(
"crowd|crowd|${BONN}/rgbd_bonn_crowd|bonn|${A256}"
"removing|removing_obstructing_box|${BONN}/rgbd_bonn_removing_obstructing_box|bonn|${A256}"
"tum_xyz|rgbd_dataset_freiburg3_walking_xyz|${TUM}/rgbd_dataset_freiburg3_walking_xyz|tum_fr3|${A256}"
"tum_halfsphere|rgbd_dataset_freiburg3_walking_halfsphere|${TUM}/rgbd_dataset_freiburg3_walking_halfsphere|tum_fr3|${A128}"
# --- the 14 Bonn sequences added Dec 4 2026; masks via chain_bonn_masks.sh ---
"crowd2|crowd2|${BONN}/rgbd_bonn_crowd2|bonn|${A256}"
"crowd3|crowd3|${BONN}/rgbd_bonn_crowd3|bonn|${A256}"
"kidnapping|kidnapping_box|${BONN}/rgbd_bonn_kidnapping_box|bonn|${A256}"
"kidnapping2|kidnapping_box2|${BONN}/rgbd_bonn_kidnapping_box2|bonn|${A256}"
"moving_non|moving_nonobstructing_box|${BONN}/rgbd_bonn_moving_nonobstructing_box|bonn|${A256}"
"moving_non2|moving_nonobstructing_box2|${BONN}/rgbd_bonn_moving_nonobstructing_box2|bonn|${A256}"
"moving_obs|moving_obstructing_box|${BONN}/rgbd_bonn_moving_obstructing_box|bonn|${A256}"
"moving_obs2|moving_obstructing_box2|${BONN}/rgbd_bonn_moving_obstructing_box2|bonn|${A256}"
"placing_non|placing_nonobstructing_box|${BONN}/rgbd_bonn_placing_nonobstructing_box|bonn|${A256}"
"placing_non2|placing_nonobstructing_box2|${BONN}/rgbd_bonn_placing_nonobstructing_box2|bonn|${A256}"
"placing_non3|placing_nonobstructing_box3|${BONN}/rgbd_bonn_placing_nonobstructing_box3|bonn|${A256}"
"placing_obs|placing_obstructing_box|${BONN}/rgbd_bonn_placing_obstructing_box|bonn|${A256}"
"removing_non|removing_nonobstructing_box|${BONN}/rgbd_bonn_removing_nonobstructing_box|bonn|${A256}"
"removing_non2|removing_nonobstructing_box2|${BONN}/rgbd_bonn_removing_nonobstructing_box2|bonn|${A256}"
)

source /opt/miniforge3/etc/profile.d/conda.sh

for ROW in "${ROWS[@]}"; do
  IFS='|' read -r KEY SUF SEQ INTR MASK <<< "${ROW}"
  # space-padded word match: ONLY may be a list, and "removing_non" still
  # never matches "removing_non2" the way a substring test did.
  if [ -n "${ONLY:-}" ]; then
    case " ${ONLY} " in *" ${KEY} "*) ;; *) continue ;; esac
  fi
  [ -n "${INJOB:-}" ] && [ "${INJOB}" != "${KEY}" ] && continue

  if [ "${GRID}" = "ladder" ]; then
    case "${FX8}" in *" ${KEY} "*) OTAG="fx8" ;; *) OTAG="lad8" ;; esac
    SLOT="lad${STRIDE}"; GSUF="_${SLOT}"
  else
    OTAG="${TAG}"
    SLOT="m${STRIDE}"; GSUF=""
  fi

  OURS="output_probe_frozen_ours_${SUF}_${OTAG}/images"
  if [ ! -d "${OURS}" ]; then echo "MISSING ours: ${OURS}"; continue; fi
  if [ ! -d "${SEQ}/rgb" ]; then echo "MISSING seq: ${SEQ}/rgb"; continue; fi

  OUT="${FDGT}/out/loo_${KEY}_${SLOT}"
  NPZ="${FDGT}/poses_${KEY}_${SLOT}.npz"

  # Not inside a job yet: submit one and move on.
  if [ -z "${INJOB:-}" ]; then
    echo "=== ${KEY}  intrinsics=${INTR}  -> ${OUT}"
    if [ "${DRY:-0}" = "1" ]; then continue; fi
    JID=$(sbatch --parsable --job-name=lad --dependency=singleton \
      --gres=gpu:1 --cpus-per-task=8 --time=03:00:00 \
      --output="${REPO}/slurm_logs/4dgt_${KEY}${GSUF}_%j.out" \
      --error="${REPO}/slurm_logs/4dgt_${KEY}${GSUF}_%j.err" \
      --wrap "INJOB=${KEY} GRID=${GRID} TAG=${TAG} STRIDE=${STRIDE} bash ${REPO}/chain_4dgt.sh")
    echo "    submitted ${JID}"
    continue
  fi

  echo "=== ${KEY}  intrinsics=${INTR}  -> ${OUT}"
  conda activate movies
  python tools/fourdgt_bonn_loo.py \
    --seq_dir "${SEQ}" --out "${OUT}" --poses_npz "${NPZ}" --poses_only \
    --stride "${STRIDE}" --intrinsics "${INTR}" --match_images "${OURS}" || continue

  conda activate 4dgt
  python tools/fourdgt_bonn_loo.py \
    --seq_dir "${SEQ}" --out "${OUT}" --poses_npz "${NPZ}" \
    --config configs/models/tlod-l3-noflash.py \
    --stride "${STRIDE}" --intrinsics "${INTR}" --match_images "${OURS}" || continue

  # Pair by stem, then score both sides with OUR metric code under OUR masks.
  conda activate dynrec
  CMP="cmp_4dgt/${KEY}${GSUF}"
  rm -rf "${CMP}"          # a half-paired run leaves files behind
  python tools/build_movies_comparison.py \
    --movies_dir "${OUT}" --ours_images "${OURS}" --bonn_rgb "${SEQ}/rgb" \
    --mask_dir "${MO}/${MASK}/$(basename "${SEQ}")/masks" \
    --out "${CMP}" 2>&1 | grep -E "paired|SKIPPED|indexed" || true

  python tools/compare_masked.py \
    --gt_dir "${CMP}/gt" --a "${CMP}/ours" --a_panels 2 --a_label ours \
    --b "${CMP}/movies" --b_label 4DGT --mask_dir "${CMP}/mask" --lpips \
    2>&1 | tee "slurm_logs/4dgt_${KEY}${GSUF}.txt"
done

if [ -z "${INJOB:-}" ]; then
  echo "=== submitted; watch with: squeue -u \$USER   then  slurm_logs/4dgt_*.out"
else
  echo "=== done ${INJOB}; table in slurm_logs/4dgt_${INJOB}${GSUF}.txt"
fi
