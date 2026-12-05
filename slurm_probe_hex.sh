#!/bin/bash
#SBATCH --job-name=probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/probe_%j.out
#SBATCH --error=slurm_logs/probe_%j.err
# =============================================================================
# CHEAP LOOK before spending an hour per config. A full-sequence eval is ~1h;
# --images_only skips every window outside the range BEFORE the forward pass, so
# a 30-window probe is minutes. Runs the no-motion control, scene flow, and
# clamped scene flow over the SAME window range in ONE job, so the three are
# directly comparable and cost one GPU allocation instead of three.
#
# The [DynFlow] diagnostic prints on the first window, so `moved %` and the
# displacement `max` are known long before the job finishes.
#
# USAGE: sbatch slurm_probe_hex.sh CKPT MASKDIR [SEQ] [NUM_FRAMES] [STRIDE] [START] [NWIN]
#   sbatch slurm_probe_hex.sh "$CK" "$M2" rgbd_bonn_balloon 6 8 0 30
#
# TIER-1 RENDER SWEEP (one allocation, each spec is NAME=FLAGS):
#   F="--per_frame_dynamic --track_dynamic --dyn_motion_knn 8 --dyn_motion_strict \
#      --dyn_motion_pred_bandwidth 1.5 --dyn_motion_tracker raft --dyn_motion_max_disp_mult 3.0"
#   sbatch slurm_probe_hex.sh baseline "$M2" rgbd_bonn_balloon 16 4 0 30 \
#     "ctl=$F" "bgw=$F --bg_color 1 1 1" "bgw_oc50=$F --bg_color 1 1 1 --dyn_opacity_comp 0.5" \
#     "bgw_oc100=$F --bg_color 1 1 1 --dyn_opacity_comp 1.0"
# Read alpha_dynamic vs alpha_static in each metrics.json FIRST: if the gap is
# already ~0 the moving objects are not under-covered and --dyn_opacity_comp has
# nothing to fix, whatever PSNR does. Change ONE of the two knobs at a time --
# they both move brightness inside the mask and will not be separable otherwise.
#
# Metrics here cover ONLY the probed range and are not comparable to a full run.
# =============================================================================
set -uo pipefail
CKPT=${1:?usage: sbatch slurm_probe_hex.sh CKPT MASKDIR [SEQ] [NF] [STRIDE] [START] [NWIN]}
MASKS=${2:?missing MASKDIR}
SEQ=${3:-rgbd_bonn_balloon}; NF=${4:-6}; STRIDE=${5:-8}; START=${6:-0}; NWIN=${7:-30}
while [ "$#" -lt 7 ]; do set -- "$@" ""; done   # pad so `shift 7` is always valid
TAG=${EVAL_DATE:-probe}

REPO="${REPO:-${HOME}/DynamicReconstructionSplat}"; cd ${REPO}; mkdir -p slurm_logs
# Overridable so the same script serves TUM (and anything else in the same
# layout: <root>/<sequence>/rgb/*.png). The old slurm_eval_tum.sh is enroot-
# based and predates this cluster; do not use it.
DATA_ROOT="${DATA_ROOT:-${HOME}/data/bonn/rgbd_bonn_dataset}"
INTRINSICS="${INTRINSICS:-bonn}"
VGGT4D_CKPT="${REPO}/ckpts/vggt4d_model_tracker_fixed_e20.pt"
# "baseline" = frozen pretrained head, same spelling slurm_eval_hex.sh accepts.
# Useful for asking whether a defect is in the CHECKPOINT or in the pipeline.
if [ "${CKPT}" = "baseline" ]; then CKPT_FLAG=""; MODE=frozen
else
  [ -f "${CKPT}" ] || { echo "ERROR: no checkpoint ${CKPT}"; exit 1; }
  CKPT_FLAG="--checkpoint ${CKPT}"; MODE=ft
fi
N=$(ls "${MASKS}/${SEQ}/masks"/*.png 2>/dev/null | wc -l)
[ "${N}" -eq 0 ] && { echo "ERROR: no masks for ${SEQ} under ${MASKS}"; exit 1; }
echo "masks: ${N}"

source /opt/miniforge3/etc/profile.d/conda.sh; conda activate dynrec
export PATH=/usr/local/cuda-12.9/bin:${PATH} CUDA_HOME=/usr/local/cuda-12.9
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
. "${REPO}/slurm_gpu_env.sh"   # sets CUDA_VISIBLE_DEVICES, PICK, FREE
echo "GPU ${PICK}: ${FREE} MiB free | ${SEQ} nf${NF} s${STRIDE} windows ${START}..$((START+NWIN))"
[ "${FREE}" -lt 12000 ] && { echo "ERROR: only ${FREE} MiB free on the ALLOCATED card"; \
  echo "       another process is resident on it; requeue rather than retargeting"; nvidia-smi; exit 1; }

WIN="--images_only --image_batch_start ${START} --max_image_batches ${NWIN} --image_views 0"
BASE="--frame_stride ${STRIDE} --dyn_mask_dir ${MASKS}"
FLOW="--track_dynamic --dyn_motion_knn 8 --dyn_motion_strict --dyn_motion_pred_bandwidth 1.5 --dyn_motion_tracker raft"
SEQ_TAG=$(echo ${SEQ} | sed 's/rgbd_bonn_//')

# OPT-IN DATALOADER WORKER OVERRIDE. `WORKERS=0` makes the DataLoader run in the
# main process, so it never creates a multiprocessing Queue. That matters when
# /dev/shm is full: the queue's semaphore is 32 bytes, but a full tmpfs refuses
# even that and the run dies with "OSError: [Errno 28] No space left on device"
# 30 s in, which reads like a disk problem and is not one. Measured 5 Dec 2026
# with a colleague's job holding all 189 GB of /dev/shm on hex-4gpu.
# ⚠️ Deliberately NOT part of `F`: it is an environment workaround, so it must not
# change the flag string recorded in eval_config.json unless someone asks for it.
WORKERS_FLAG=""
[ -n "${WORKERS:-}" ] && WORKERS_FLAG="--num_workers ${WORKERS}"

run () {   # name, extra flags
  local name=$1; shift
  local out="output_probe_${MODE}_${name}_${SEQ_TAG}_${TAG}"
  echo "===================================================================="
  echo "PROBE ${name} -> ${out}   $(date +%H:%M:%S)"
  echo "===================================================================="
  python eval_gaussian_head.py --data_dir "${DATA_ROOT}" --dataset_name "${SEQ}" \
    --intrinsics ${INTRINSICS} --num_frames ${NF} --split all \
    --vggt4d_weights_path "${VGGT4D_CKPT}" ${CKPT_FLAG} \
    --output_dir "${out}" ${BASE} ${WIN} ${WORKERS_FLAG} "$@" || echo "FAILED: ${name}"
}

# Beyond the 7 positional args, each remaining arg is a config spec "NAME=FLAGS"
# and REPLACES the default trio -- so one allocation can sweep a knob instead of
# one job per value. With none given, the default control/flow/clamped-flow runs.
shift 7 2>/dev/null || shift $#
if [ "$#" -gt 0 ]; then
  for spec in "$@"; do
    run "${spec%%=*}" ${spec#*=}
  done
else
  run ctl
  run flow  ${FLOW}
  run clamp ${FLOW} --dyn_motion_max_disp_mult 3.0
fi

echo "done $(date)"
echo "--- read the diagnostics with:"
echo "    grep -E 'PROBE|DynFlow|alpha' slurm_logs/probe_${SLURM_JOB_ID}.out"
echo "--- compare coverage across the probed configs with:"
echo "    for d in output_probe_${MODE}_*_${SEQ_TAG}_${TAG}; do printf '%-46s' \$d; \\"
echo "      python -c \"import json,sys;m=json.load(open(sys.argv[1]));\\"
echo "      print(' psnr %.2f dyn %.2f a_dyn %.4f a_stat %.4f gap %+.4f'%(m['psnr'],\\"
echo "      m['psnr_dynamic'] or 0,m['alpha_dynamic'] or 0,m['alpha_static'] or 0,\\"
echo "      (m['alpha_dynamic'] or 0)-(m['alpha_static'] or 0)))\" \$d/metrics.json; done"
ls -d output_probe_${MODE}_*_${SEQ_TAG}_${TAG}
