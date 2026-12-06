#!/bin/bash
# =============================================================================
# THE DYCHECK SCREEN. Masks only -- no arms, no peers.
#
# WHY A SCREEN AND NOT A RUN. Adding a dataset means re-running all four peers
# on it, which is days. The cheap gate first: 10 of the 14 new Bonn sequences
# turned out to have UNUSABLE masks (dyn_fraction_mean up to 0.878, the whole
# frame red), and the cause was camera motion >> object motion breaking the
# flow detector. DyCheck is hand-held, so that risk is real and this is the
# measurement that settles it before any GPU goes into peers.
#
# THE CRITERION, from RESULTS_bonn_masks.md, already validated on 16 sequences:
#   dyn_fraction_mean <= ~0.30  -> usable
#   0.30 .. 0.47                -> marginal (removing_obstructing_box is 0.466
#                                  and it is the one sequence our ablation goes
#                                  NEGATIVE on)
#   > 0.47                      -> broken, the mask is eating the room
#
# ⚠️ A PASS HERE IS NOT A RESULT. It only says the masks describe where the
# subject is. Whether we reconstruct it well is a separate run.
#
# Same recipe as chain_bonn_masks.sh, verbatim, so the masks are comparable:
#   args: 10=flow 11=otsu2 16=global_post 18=sam(2=video) 20=sam_video_global 21=anchors
# Chunk 256 and anchors 16 for everything, for the reasons chain_bonn_masks.sh
# gives -- one output directory name is what every downstream chain hardcodes.
#
# Usage:  ./chain_dycheck_masks.sh                  # all scenes listed below
#         ONLY=teddy ./chain_dycheck_masks.sh
#         DRY=1 ./chain_dycheck_masks.sh
#         SCREEN=1 ./chain_dycheck_masks.sh   # read the verdict once they land
# =============================================================================
set -uo pipefail

REPO="${REPO:-${HOME}/DynamicReconstructionSplat}"
DC="${DC:-${HOME}/data/dycheck}"
MO="${HOME}/data/mask_out"
SET="output_dyn_masks_precomputed_cs256_r518_st3_fs1_m6_flow_otsu2_glob_samvid_gvid_an16"
cd "${REPO}"
mkdir -p slurm_logs

# A bare `python` is not on PATH in a login shell without conda activated, and
# SCREEN=1 is exactly the thing you run from a plain shell. Resolve it instead
# of assuming it -- chain_nf32_ladder.sh fails this way with exit 127.
PY="${PY:-}"
if [ -z "${PY}" ]; then
  if command -v python >/dev/null 2>&1; then PY=python
  elif [ -x /data/hanmydo/conda/envs/dynrec/bin/python ]; then PY=/data/hanmydo/conda/envs/dynrec/bin/python
  else PY=python3; fi
fi

# The hand-held camera-0 stream only. Frame counts are that stream, not the
# three-camera total: the multi-camera scenes ship 0_/1_/2_ and only 0_ moves.
# Anything under ~350 cannot reach stride 8 at all (31*8 = 248 plus a window
# range), which rules out the single-camera half of the dataset.
ROWS=(
"teddy|teddy"            # 472 frames
"spin|spin"              # 426
"space-out|space-out"    # 429
)

# ---- SCREEN=1: read meta.json and apply the Bonn criterion ------------------
if [ "${SCREEN:-0}" = "1" ]; then
  printf '%-14s %10s  %s\n' scene dynfrac verdict
  for ROW in "${ROWS[@]}"; do
    IFS='|' read -r KEY SEQ <<< "${ROW}"
    M="${MO}/${SET}/${SEQ}/meta.json"
    if [ ! -f "${M}" ]; then printf '%-14s %10s  %s\n' "${KEY}" "-" "no meta.json yet"; continue; fi
    "${PY}" - "${KEY}" "${M}" <<'PY'
import json, sys
key, path = sys.argv[1], sys.argv[2]
f = json.load(open(path)).get("dyn_fraction_mean")
v = ("USABLE" if f <= 0.30 else
     "MARGINAL -- removing_obstructing_box is 0.466 and our ablation goes NEGATIVE on it"
     if f <= 0.47 else "BROKEN -- the mask is eating the room, do not run peers on it")
print("%-14s %10.3f  %s" % (key, f, v))
PY
  done
  echo
  echo "⚠️ the number is a gate, not a result. LOOK at ${MO}/${SET}/<scene>/overlays"
  echo "   before trusting a pass -- that is how the 10 broken Bonn masks were caught."
  exit 0
fi

for ROW in "${ROWS[@]}"; do
  IFS='|' read -r KEY SEQ <<< "${ROW}"
  if [ -n "${ONLY:-}" ]; then
    case " ${ONLY} " in *" ${KEY} "*) ;; *) continue ;; esac
  fi
  if [ ! -d "${DC}/${SEQ}/rgb" ]; then echo "MISSING ${DC}/${SEQ}/rgb -- run tools/fetch_dycheck.py"; continue; fi

  N=$(ls "${DC}/${SEQ}/rgb" | wc -l)
  if [ "${N}" -lt 350 ]; then
    echo "SKIP ${KEY}: ${N} frames, under the 350 that stride 8 needs"; continue; fi

  OUT="${MO}/${SET}/${SEQ}/masks"
  if [ -d "${OUT}" ]; then
    H=$(ls "${OUT}" | wc -l)
    if [ "${H}" -ge "${N}" ]; then echo "SKIP ${KEY}: ${H}/${N} masks already there"; continue; fi
    echo "    ${KEY}: partial (${H}/${N}), redoing"
  fi

  echo "=== ${KEY}  ${SEQ}  (${N} frames)"
  [ "${DRY:-0}" = "1" ] && continue
  JID=$(sbatch --parsable --job-name=lad --dependency=singleton \
    --export=ALL,DATA_ROOT="${DC}" --gres=gpu:1 \
    slurm_precompute_masks_hex.sh "${SEQ}" 256 518 3 1 6 per_frame mean 64 flow 2 \
      0 0 0 0 1 0 2 0 1 16)
  echo "    submitted ${JID}"
done

echo "=== masks land in ${MO}/${SET}/<scene>/masks"
echo "=== then:  SCREEN=1 ./chain_dycheck_masks.sh"
