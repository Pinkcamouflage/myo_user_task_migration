#!/bin/bash
# Capella (ZIH Dresden): one H100, everything inside the workspace.
#   sbatch cluster/capella_job.sh <module> [args...]
#   sbatch cluster/capella_job.sh myo_core.supermimic.hl_rl --init logs/supermimic/hl_launch_v2/ckpt_700.pt --run cluster_test --iters 20
#SBATCH --job-name=filmcondition
#SBATCH --account=p_scads_hci
#SBATCH --partition=capella
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/data/horse/ws/arst649i-filmcondition/slurm/%x-%j.out
set -euo pipefail
source /data/horse/ws/arst649i-filmcondition/env.sh
cd $WS/code
nvidia-smi -L
# compile caches per job (still in the workspace): two jobs compiling into the shared $WS/cache at the same time
# died with SIGBUS at start-up, no traceback (hl_shift_v6 4652812, hl_rl_v10 4654617). Warp seeded from the shared
# cache (120 MB, the slow MuJoCo Warp kernels); inductor / triton start empty (copying triton's many files takes minutes)
JC=$WS/cache/job_${SLURM_JOB_ID:-$$}
mkdir -p $JC
[ -d $WS/cache/warp ] && cp -r $WS/cache/warp $JC/ 2>/dev/null || true
export WARP_CACHE_PATH=$JC/warp TORCHINDUCTOR_CACHE_DIR=$JC/inductor TRITON_CACHE_DIR=$JC/triton
mod=$1; shift
rc=0
$WS/venv/bin/python -u -m "$mod" "$@" || rc=$?
rm -rf $JC
exit $rc
