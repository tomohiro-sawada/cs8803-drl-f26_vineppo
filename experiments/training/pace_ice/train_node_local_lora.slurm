#!/bin/bash
#SBATCH --partition=ice-gpu
#SBATCH --account=math
#SBATCH --qos=coc-ice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --time=08:00:00
#
# Single allocation for compact LoRA runs whose checkpoints exceed scratch quota.
# Usage: sbatch --constraint=... train_node_local_lora.slurm SCRATCH_RUN [runner options]
# Publish the validated evaluation records separately from the weight archive.
# Set ARCHIVE_STAGE_ROOT to shared storage with room for the entire retained run.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the pinned worktree}"
: "${PYTHON:?Set PYTHON to the cluster training environment}"
: "${ARCHIVE_STAGE_ROOT:?Set a shared archive staging directory}"
[[ $ARCHIVE_STAGE_ROOT == /* && -d $ARCHIVE_STAGE_ROOT ]]
result=$1
shift
[[ $result == /*/training/pace_ice/* && ! -e $result ]]
export PYTHONPATH=src:.
base=$("$PYTHON" -c 'from scripts.remote_sync.hf_bucket_sync import node_local_tmpdir; print(node_local_tmpdir())')
local=$(mktemp -d "$base/vineppo-lora-${SLURM_JOB_ID:?}-XXXXXX")
run=$local/training/pace_ice/${result##*/}
mkdir -p "$run"

bash experiments/training/launch.sh pace_ice train "$@" --output "$run/attempt-0000"
bash experiments/training/launch.sh pace_ice evaluate "$@" --output "$run" \
    --resume-selection "$run/attempt-0000/selection-frozen.json"

"$PYTHON" -m scripts.remote_sync.node_local_archive "$result" "$ARCHIVE_STAGE_ROOT" --source "$run"
