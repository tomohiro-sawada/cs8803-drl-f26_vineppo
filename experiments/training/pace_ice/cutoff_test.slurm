#!/bin/bash
#SBATCH --job-name=rhomath-cutoff-test
#SBATCH --partition=ice-gpu
#SBATCH --account=math
#SBATCH --qos=coc-ice
#SBATCH --constraint=gpu-h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --time=02:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
manifest=${1:?Pass frozen cutoff manifest}
output=${2:?Pass a new diagnostic output directory}
source=$("$PYTHON" -c '
import sys
from pathlib import Path

from experiments.training.equal_h100_cutoff import verify_winner

selection, winner = verify_winner(Path(sys.argv[1]))
print(selection["training_output"])
print(selection["plan"]["model"]["path"])
print(selection["plan"]["test_dataset"]["path"])
' "$manifest")
mapfile -t inputs <<< "$source"
[[ ${#inputs[@]} == 3 ]]
bash experiments/training/launch.sh pace_ice cutoff-test \
    --task gsm8k --model-path "${inputs[1]}" --dataset-path "${inputs[2]}" \
    --expected-gpu H100 --backend vllm --num-workers 1 --worker-placement colocated \
    --training-output "${inputs[0]}" --cutoff-selection "$manifest" --output "$output"
"$PYTHON" -m scripts.figures.verify_equal_h100_test \
    "$manifest" "$output/result.json" "$output/cutoff-test-complete.json"
