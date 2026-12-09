#!/bin/bash
set -euo pipefail
project=$(git rev-parse --show-toplevel)
summary=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=/storage/ice1/2/9/tsawada7/cs8803-drl-f26_vineppo
export PYTHON="$project/.venv/bin/python"
export VLLM_PYTHON="$project/.venv-inference-glibc2.34/bin/python"
export TRAINING_CACHE="$S/cache" PACE_CHAIN_LOG_DIR="$S/logs"
export WANDB_BASE_URL=https://api.forge.coreweave.com
runs="$project/tmp/rhomath-equal-h100"
mkdir -p "$runs"
cd "$S/worktrees/595a382"
[[ $(git rev-parse HEAD) == 595a382bfb13016b5aa245e1390ac5fdef1e0960 ]]
[[ -z $(git status --porcelain) ]]
seed=${1:?Pass seed 43 or 44}
[[ "$seed" == 43 || "$seed" == 44 ]]
name="rho-ppo-lora-critic-rank16-650-s${seed}-equal-h100"
[[ ! -e "$runs/$name" && ! -e "$S/training/pace_ice/$name" ]]
[[ ! -e "$summary/$name.job" ]]
[[ -z $(squeue -u "$USER" -h -n "$name") ]]
accounting=$(sacct -S 2026-12-05 -X -u "$USER" -n -P -o JobID,JobName%100,State)
[[ "$accounting" != *"|$name|"* ]]
job=$(sbatch --parsable --time=16:00:00 --constraint=gpu-h100 --job-name="$name" \
  --output="$PACE_CHAIN_LOG_DIR/%x-%j.out" --error="$PACE_CHAIN_LOG_DIR/%x-%j.err" \
  experiments/training/pace_ice/train_resumable.slurm "$runs/$name" \
  --algorithm ppo --task gsm8k --model-protocol rhomath --expected-gpu H100 \
  --model-path "$S/cache/models/rho-1b-sft-GSM8K" --dataset-path "$S/cache/datasets/gsm8k" \
  --dtype bfloat16 --finetuning lora --lora-rank 16 --lora-alpha 32 --learning-rate 0.00001 \
  --critic-lora-rank 16 --critic-learning-rate 0.00001 --kl-coef 0.0001 --lr-schedule polynomial \
  --backend vllm --num-workers 1 --worker-placement colocated \
  --seed "$seed" --num-iterations 650 --prompts-per-iteration 64 --num-samples 8 \
  --minibatch-size 64 --microbatch-size 4 --update-epochs 2 --mc-num-samples 9 \
  --checkpoint-every 25 --resume-checkpoint-every 5 --keep-checkpoints 26 --checkpoint-format compact-lora \
  --evaluation validation-test --validation-rounds 4 --eval-seed 42 --eval-batch-size 256 \
  --archive-checkpoints no --math-grader-workers 1 \
  --wandb-mode online --wandb-entity tsawada --wandb-group rhomath-equal-h100 --wandb-name "$name")
set -C
printf '%s\n' "$job" | tee "$summary/$name.job"
