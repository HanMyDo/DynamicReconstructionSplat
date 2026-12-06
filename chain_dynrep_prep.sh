#!/bin/bash
# =============================================================================
# PREP for the Dynamic Replica expansion. Run this before chain_ablation.sh.
#
# Three jobs, in order:
#   1. convert 151c87 into the Bonn layout (06dcf6 was already converted)
#   2. register each scene's GT foreground masks as a mask SET, so the ablation
#      can be re-run against ground truth instead of our own detector
#   3. precompute the PREDICTED masks with the adopted Oct 15 recipe, so the
#      two mask sets differ in exactly one thing: truth vs our detector
#
# ⭐ WHY THIS MATTERS MORE THAN ANOTHER SEQUENCE. Every table we have carries
# "both arms scored under OUR masks". Dynamic Replica is the only dataset that
# can answer it: it ships per-frame GT foreground masks. If ours-minus-van
# survives under GT masks, the whole evaluation stops depending on our detector.
#
# ⚠️ THE EXISTING dynrep ARMS USED A DIFFERENT MASK SET (cs512, the pre-Oct-15
# recipe). They are NOT comparable to the 8-sequence table and are not reused;
# this recomputes all four scenes under the adopted recipe.
#
# ⚠️ STRIDE 4, NOT 8. These scenes are 300 frames and stride 8 needs
# 31*8 + NWIN + START. Use RUNGS=4 for the arms.
#
# Usage:  ./chain_dynrep_prep.sh          # convert + register + submit masks
#         DRY=1 ./chain_dynrep_prep.sh
# =============================================================================
set -uo pipefail

REPO="${REPO:-${HOME}/DynamicReconstructionSplat}"
BONN="${HOME}/data/bonn/rgbd_bonn_dataset"
DREP="${HOME}/data/dynrep"
MO="${HOME}/data/mask_out"
SET="output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16"
cd "${REPO}"; mkdir -p slurm_logs

PY="${PY:-}"
if [ -z "${PY}" ]; then
  if command -v python >/dev/null 2>&1; then PY=python
  elif [ -x /data/hanmydo/conda/envs/dynrec/bin/python ]; then PY=/data/hanmydo/conda/envs/dynrec/bin/python
  else PY=python3; fi
fi

SCENES="dynrep_06dcf6 dynrep_0cde48 dynrep_151c87 dynrep_216ba3"

# ---- 1. convert the one scene that is not laid out yet ----------------------
if [ ! -d "${BONN}/dynrep_151c87/rgb" ]; then
  echo "=== converting 151c87 (left side) ==="
  if [ "${DRY:-0}" != "1" ]; then
    "${PY}" tools/dynrep_to_bonn.py --src "${DREP}/valid" \
      --scene 151c87-3_obj_source_left --name dynrep_151c87 || exit 1
  fi
else
  echo "=== 151c87 already converted ($(ls "${BONN}/dynrep_151c87/rgb" | wc -l) frames)"
fi

# ---- 2. register GT masks as a mask set -------------------------------------
# The converter drops GT masks in <seq>/gt_masks. The pipeline reads mask sets
# from <mask_out>/<SET>/<seq>/masks, so link them into that shape. Symlinks, not
# copies: these are ground truth and must never diverge from the source.
echo
echo "=== registering GT masks under ${MO}/gtmask"
for S in ${SCENES}; do
  SRC="${BONN}/${S}/gt_masks"
  DST="${MO}/gtmask/${S}/masks"
  NR=$(ls "${BONN}/${S}/rgb" 2>/dev/null | wc -l)
  NG=$(ls "${SRC}" 2>/dev/null | wc -l)
  if [ "${NG}" -eq 0 ]; then echo "  ${S}: no gt_masks, skipping"; continue; fi
  ND=$(ls "${DST}" 2>/dev/null | wc -l)
  if [ "${ND}" -ge "${NR}" ]; then echo "  ${S}: ${ND}/${NR} already registered"; continue; fi
  # ⚠️ A mask set SHORT of the frame count makes eval fall back to LIVE
  # detection for the rest -- a silently different protocol, not an error.
  if [ "${NG}" -lt "${NR}" ]; then
    echo "  ⚠️ ${S}: only ${NG} GT masks for ${NR} frames -- eval would fall back to"
    echo "     live detection on the remainder. NOT registering."
    continue
  fi
  echo "  ${S}: linking ${NG} GT masks"
  [ "${DRY:-0}" = "1" ] && continue
  mkdir -p "${DST}"
  for f in "${SRC}"/*.png; do ln -sf "${f}" "${DST}/$(basename "${f}")"; done
done

# ---- 3. predicted masks, adopted recipe -------------------------------------
echo
echo "=== predicted masks (adopted Oct 15 recipe)"
for S in ${SCENES}; do
  NR=$(ls "${BONN}/${S}/rgb" 2>/dev/null | wc -l)
  [ "${NR}" -eq 0 ] && { echo "  ${S}: no rgb/, skipping"; continue; }
  OUT="${MO}/${SET}/${S}/masks"
  if [ -d "${OUT}" ]; then
    H=$(ls "${OUT}" | wc -l)
    if [ "${H}" -ge "${NR}" ]; then echo "  SKIP ${S}: ${H}/${NR} already there"; continue; fi
  fi
  echo "  === ${S} (${NR} frames)"
  [ "${DRY:-0}" = "1" ] && continue
  JID=$(sbatch --parsable --job-name=lad --dependency=singleton \
    --export=ALL,DATA_ROOT="${BONN}" --gres=gpu:1 \
    slurm_precompute_masks_hex.sh "${S}" 256 518 3 1 6 per_frame mean 64 flow 2 \
      0 0 0 0 1 0 2 0 1 16)
  echo "      submitted ${JID}"
done

echo
echo "----"
echo "when the mask jobs finish, run the two arms at stride 4:"
echo "  RUNGS=4 NWIN=150 TAGP=dr  ONLY=\"dr_06dcf6 dr_0cde48 dr_151c87 dr_216ba3\" ./chain_ablation.sh"
echo "  RUNGS=4 NWIN=150 TAGP=drgt GTMASK=1 ONLY=\"dr_06dcf6 dr_0cde48 dr_151c87 dr_216ba3\" ./chain_ablation.sh"
