# =============================================================================
# Which GPU this job runs on. Sourced by every slurm_*_hex.sh launcher.
#
# ⭐ UNDER SLURM WE NOW TAKE WHAT WE ARE GIVEN AND NOTHING ELSE. This file used
# to implement two extra defences; both are gone as of 2 Dec 2026. Read the
# history below before reintroducing either -- the reasoning that produced them
# was sound, and it was still the wrong trade.
#
# WHAT THIS NODE ACTUALLY DOES (measured 26 Nov 2026, job 5114):
#   CVD=[0]  JOB_GPUS=[1]  device_count()==1
# hex-4gpu cgroup-isolates GPUs per job. A gpu:1 job sees exactly ONE card,
# renumbered to 0 whatever its physical index. So picking a card inside the job
# was always a no-op: it enumerated the single visible card and "chose" it.
#
# AND A CARD CAN STILL BE SHARED. Slurm gave job 5114 physical GPU 1 while
# another user's job 5104 was already resident on it (41782 MiB, 95% util).
# Slurm's gres accounting and the devices the cgroup exposes do not agree on
# this node, so "allocated to us" does not mean "ours alone". That is what
# killed the ns5b run: at 02:06 the co-resident process held 29.79 GiB, the
# 12 GiB floor passed on the ~17 GiB left, the other process grew to 41 GiB,
# and all 6 arms died at anysplat.py:1456 pad_tensor_list.
#
# ⛔ WHAT WE TRIED, AND WHY IT IS GONE:
#   A. --gres=gpu:2, compute on the emptier of our own two cards. It worked.
#      It also parked a card nobody else on hex-4gpu could use, for hours at a
#      stretch, and a colleague was blocked by it and asked us to stop. That
#      settles it: reserving a GPU we never open is not ours to do, however
#      good the reason. Every launcher takes --gres=gpu:1.
#   B. Wait for the card to read ~free before starting, on the theory that an
#      exclusively-held card reads ~100% free. Written and reverted the same
#      hour, unused: it makes our job sit on an allocation doing nothing, which
#      is a smaller version of exactly the problem in A.
#
# ⚠️ SO THE ns5b FAILURE MODE IS UNMITIGATED AND WILL RECUR. That is accepted,
# not overlooked. It is a node-level bug (gres accounting vs cgroup devices);
# the fix belongs with whoever administers hex-4gpu, and it has been reported.
# Our side of it is to resubmit the arm. The chains score with `afterany`, so a
# card we lose costs that one arm and not the rung.
#
# Sets for the caller:
#   CUDA_VISIBLE_DEVICES  untouched under Slurm; the emptiest card otherwise
#   PICK                  a label for the caller's log line
#   FREE                  MiB free on the card torch will actually open
#
# Requires the conda env to be active -- true in all six launchers, which
# activate before sourcing this.
# =============================================================================
if [ -n "${SLURM_JOB_ID:-}" ]; then
  # Deliberately a no-op on the allocation. Slurm's cgroup has already made the
  # right card -- and only that card -- visible; re-exporting CUDA_VISIBLE_DEVICES
  # here could only ever narrow or misname it.
  PICK="slurm ${CUDA_VISIBLE_DEVICES:-${SLURM_JOB_GPUS:-default}}"
  echo "[gpu] slurm allocation: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} (SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset})"
else
  # No scheduler: nothing is reserving cards, so choosing one is ours to do.
  PICK=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
         | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
  export CUDA_VISIBLE_DEVICES=${PICK}
  PICK="manual ${PICK}"
  echo "[gpu] no scheduler: picked emptiest card ${CUDA_VISIBLE_DEVICES}"
fi

# FREE is reported for the log line and for the launchers' own floor checks.
# torch.cuda.mem_get_info reads THROUGH CUDA_VISIBLE_DEVICES, so it is right
# under the cgroup's renumbering; nvidia-smi's physical indices are not.
# ⚠️ NOT `set -- ${_SEL}`: this file is sourced at top level and the launchers
# rely on their own positional parameters (slurm_probe_hex.sh does `shift 7`
# and then iterates "$@"), so clobbering $@ here would silently drop every arm.
FREE=$(python -c "import torch;print(int(torch.cuda.mem_get_info(0)[0])//1048576 if torch.cuda.device_count() else 0)" 2>/dev/null)
case "${FREE}" in ''|*[!0-9]*) FREE="" ;; esac
if [ -z "${FREE}" ]; then
  # No torch / no driver: fall back to the SMALLEST free figure among visible
  # cards. Conservative on purpose -- it may refuse a run that would have fit,
  # which is cheaper than an OOM three hours in.
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits \
         | sort -n | head -1 | tr -d ' ')
  case "${FREE}" in ''|*[!0-9]*) FREE=0 ;; esac
  echo "[gpu] torch unavailable; nvidia-smi floor across visible cards: ${FREE} MiB"
fi
