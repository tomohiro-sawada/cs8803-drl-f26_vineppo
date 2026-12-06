#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export TMPDIR=/tmp
summary=$1
python="$PWD/.venv/bin/python"
scratch=/storage/ice1/2/9/tsawada7/cs8803-drl-f26_vineppo
mirror() {
    local root=$1 run=$2
    "$python" -um scripts.remote_sync.hf_bucket_sync push --root "$root" "$run"
    "$python" -um scripts.remote_sync.hf_bucket_sync verify --root "$root" \
        --manifest "$summary/${run##*/}.archive-verified.json" "$run"
}
diagnostic="$PWD/tmp/rhomath-equal-h100/vineppo-s44-test"
[[ -f "$diagnostic/cutoff-test-complete.json" ]]
mirror "$PWD/tmp/rhomath-equal-h100" "$diagnostic"
for name in handoff-rho-{ppo-lora-critic-rank16-650-s42-30,vineppo-650-s42-03,vineppo-650-s42-11,vineppo-650-s43-30,vineppo-650-s44-30}; do
    run="$scratch/training/pace_ice/$name"
    [[ -f "$run/COMPLETE" || -f "$run/ROLLOVER" ]]
    mirror "$scratch" "$run"
done
