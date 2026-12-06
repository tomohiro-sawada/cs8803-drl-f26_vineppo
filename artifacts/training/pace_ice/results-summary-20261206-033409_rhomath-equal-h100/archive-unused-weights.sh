#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export TMPDIR=/tmp
root=/storage/ice1/2/9/tsawada7/cs8803-drl-f26_vineppo
summary=$1
name=$2
case "$name" in
    handoff-olmo3-gsm8k-ppo-rank256-smoke-s42-30|handoff-rho-ppo-lora-critic-rank256-200-s42-30) ;;
    *) exit 2 ;;
esac
run="$root/training/pace_ice/$name"
[[ -f "$run/COMPLETE" ]]
python="$PWD/.venv/bin/python"
"$python" -um scripts.remote_sync.hf_bucket_sync push --root "$root" "$run"
"$python" -um scripts.remote_sync.hf_bucket_sync verify --root "$root" \
    --manifest "$summary/$name.archive-verified.json" "$run"
