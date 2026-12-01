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
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the pinned worktree}"
: "${PYTHON:?Set PYTHON to the cluster training environment}"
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

stage=$(mktemp -d "${result%/*}/.${result##*/}-XXXXXX")
rsync -a --exclude='*.pt' "$run/" "$stage/"
"$PYTHON" - "$run" "$stage" "$result" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

source, stage, target = map(Path, sys.argv[1:])
record = stage / "test-complete.json"
pointer = json.loads(record.read_text())
assert pointer["protocol"]["rounds"] == 16
for key in ("selection", "result"):
    relative = Path(pointer[key]).relative_to(source)
    assert hashlib.sha256((stage / relative).read_bytes()).hexdigest() == pointer[f"{key}_sha256"]
    pointer[key] = str(target / relative)
record.write_text(json.dumps(pointer, indent=2) + "\n")
(stage / "COMPLETE").touch(exist_ok=False)
PY
mv -T "$stage" "$result"

export HF_HUB_OFFLINE=0
for action in push verify; do
    "$PYTHON" scripts/remote_sync/hf_bucket_sync.py "$action" --root "$local" "$run"
done
touch "$result/ARCHIVE_VERIFIED"
