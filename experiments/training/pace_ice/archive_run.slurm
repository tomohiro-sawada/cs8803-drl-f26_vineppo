#!/bin/bash
#SBATCH --partition=ice-cpu
#SBATCH --account=math
#SBATCH --qos=coc-ice
#SBATCH --cpus-per-task=3
#SBATCH --mem=16G
#SBATCH --time=08:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the pinned worktree}"
export TMPDIR=/tmp
python=${PYTHON:?Set the absolute learner Python}
run=$1
receipt=$2
[[ -f $run/COMPLETE ]]
verified=$receipt.verified.json
exec 9>"$receipt.lock"
flock -x 9
if [[ ! -e $verified ]]; then
    [[ ! -e $receipt && ! -e $receipt.intent.json ]]
    "$python" -um scripts.remote_sync.hf_bucket_sync push "$run"
    "$python" -um scripts.remote_sync.hf_bucket_sync verify --manifest "$verified" "$run"
fi
"$python" -m scripts.remote_sync.prune_verified "$run" "$verified" "$receipt"
