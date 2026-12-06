# Handoff: Replicate the RhoMath rank-1 learning-rate result

Prepared `20261206-031748` EST at checkout HEAD `6e25067`. This is **experiment 2 only** from the [follow-up plan](20261206-030043_followup-experiments.md). No jobs were submitted while preparing this handoff.

## Decision and scope

On RhoMath 1.1B–GSM8K at **200 iterations × 128 primary rollouts**, test whether increasing the **rank-1 actor** LR from `1e-5` to `3e-5` helps VinePPO more than rank-16 LoRA-critic PPO. Train only four missing cells from the same staged SFT model: PPO and VinePPO at actor rank 1, LR `3e-5`, seeds **43 and 44**. Do not resume a low-LR run. Reuse seed 42 at both LRs, seeds 43–44 at low LR, and all six short-budget rank-16 references at `1e-5`. Keep PPO's **critic rank 16 and critic LR `1e-5`** at both actor LRs. Keep VinePPO's fixed `K=9`; it has no learned critic. No new rank-16 run, no broader sweep, no experiments 1/3/4, and no manuscript edits.

## Existing cells to reuse

The [final A2 JSON](../../../../artifacts/training/pace_ice/results-summary-20261204-103559_experiment-b/a2-actor-rank-interaction.json) and [CSV](../../../../artifacts/training/pace_ice/results-summary-20261204-103559_experiment-b/a2-actor-rank-interaction.csv) contain all 14 reference cells (plus unrelated ranks), exact scores, selected iterations, commits, digest fields, W&B URLs and archive receipts. The [A2 closeout note](../../../agent-reports/20261204-103559_experiment-b-closeout.md#a2-prerequisite) records the historical result. Display values below are strict Pass@1 in percent, with selected iteration in parentheses; use unrounded per-question results for analysis.

| Method / actor recipe | Seed 42 | Seed 43 | Seed 44 | Run-directory pattern (`{s}` is training seed) |
|---|---:|---:|---:|---|
| PPO r1, `1e-5` | 44.89 (200) | 45.20 (200) | 44.15 (175) | `vp38-rho-ppo-actor-r1-critic-r16-s{s}` |
| PPO r1, `3e-5` | 45.81 (175) | **Run** | **Run** | `vp38-rho-ppo-actor-r1-lr3e5-critic-r16-s{s}` |
| PPO r16, `1e-5` | 48.85 (175) | 46.82 (200) | 48.06 (175) | `handoff-rho-ppo-lora-critic-rank16-200-s{s}-30` |
| VinePPO r1, `1e-5` | 45.89 (200) | 46.59 (200) | 46.67 (200) | `vp38-rho-vineppo-actor-r1-s{s}` |
| VinePPO r1, `3e-5` | 51.51 (200) | **Run** | **Run** | `vp38-rho-vineppo-actor-r1-lr3e5-s{s}` |
| VinePPO r16, `1e-5` | 51.11 (200) | 51.40 (200) | 52.67 (200) | `handoff-rho-vineppo-200-s{s}-03` |

Seed 42 sanity check from unrounded values: PPO gained **+0.92 pp**, VinePPO **+5.62 pp**, so the difference in gains was **+4.70 pp**. At high LR the gaps to the respective rank-16 low-LR references were **−3.04 pp** for PPO and **+0.39 pp** for VinePPO. Seed 42 was the original, outcome-triggered LR check; seeds 43 and 44 are the independent replication seeds. Do not carry over A2's test-score trigger: launch both missing methods on both seeds regardless of the historical score gaps.

## Preflight and launch

1. **Check for duplicates and capacity on PACE.** Inspect `squeue -u tsawada7`, `sacct`, the four target paths, pending archive staging, the bucket, and W&B for existing or live matching cells. Adopt any valid result or resume monitoring/archive work; do not submit duplicates or cancel another experiment. The preparation-time local run-name glob showed only the seed-42 high-LR pair and the queue/accounting name check found no target jobs. Remote bucket/W&B state was not rechecked. `pace-quota` reported **287.9/300 GB used**; recheck and stage **one run at a time** unless quota clearly accommodates concurrency. Seed-42 high-LR archives were ~5.74 GB PPO and ~4.46 GB VinePPO; leave headroom for peak node-local checkpoints, the full staged copy, the published metadata/results and other jobs. Expect ~**4.8–5 H100 training hours** total plus testing and archiving (seed-42 high-LR allocations were `01:18:06` PPO and `01:34:30` VinePPO). GPU training hours are not queue-to-completion time.
2. **Pin the original training code and inputs.** Use the clean detached `$S/worktrees/vp38-5498ed2` at `5498ed295cdf1fafaf25f8ee028f78d098560797`; it was present and clean at preparation. The authoritative recipe is in [the vp38 submission ledger](../../../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/vp38-submissions.json) under seed-42 jobs `7475922` (PPO) and `7475923` (VinePPO). Clone their runner flags, changing seed/output/tracking names only. The ledger omits `--critic-learning-rate` because the pinned PPO default is `1e-5`; the command below makes it explicit. Do not clone a long-budget job or switch to the current branch. Historical rank-1 preflight `7475750` and the completed controls establish native vLLM capacity 1; no launcher change or additional production smoke is needed on the same stack. If the stack changed, verify actual r1 adapter load/sync, training and frozen-test reload before committing production time.
3. **Verify environment and inputs.** Use the established learner and vLLM Python environments, the shared staged SFT (`realtreetune/rho-1b-sft-GSM8K`, revision `b28fda3216f8178c1f37c3c764196e3ca2439a30`) and the same staged GSM8K snapshot. Check executable interpreters, model weights/tokenizer, data, logs, staging, bucket capacity and HF/W&B credentials without printing secrets. Check against the original metadata/provenance, not just directory names. See [reproduction setup](../../../../README.md#reproduce-the-experiments). Use `ice-gpu` / `math` / `coc-ice`, one H100, 12 CPUs, 96 GiB, historical four-hour limit. Use the existing [node-local LoRA launcher](../../../../experiments/training/pace_ice/train_node_local_lora.slurm), which trains, runs the frozen test, publishes records and byte-verifies the nondeleting bucket archive in one allocation.
4. **Submit one checked cell at a time.** Source/run the setup and define the function on PACE; then call it for each verified missing cell. Record the exact command, Slurm ID and log paths on submission. Wait until the previous job's archive verification is done and staging has cleared before submitting the next with tight quota. Do not copy old `--dependency` flags.

```bash
set -euo pipefail
S=/storage/ice1/2/9/tsawada7/cs8803-drl-f26_vineppo
T="$S/training/pace_ice"
PROJECT=/home/hice1/tsawada7/Files/projects/cs8803-drl-f26_vineppo
export PYTHON="$PROJECT/.venv/bin/python" VLLM_PYTHON="$PROJECT/.venv-inference-glibc2.34/bin/python"
export TRAINING_CACHE="$S/cache" PACE_CHAIN_LOG_DIR="$S/logs" ARCHIVE_STAGE_ROOT="$S/archive-stage-vp38"
export WANDB_BASE_URL=https://api.forge.coreweave.com
cd "$S/worktrees/vp38-5498ed2"
[[ $(git rev-parse HEAD) == 5498ed295cdf1fafaf25f8ee028f78d098560797 ]]
[[ -z $(git --no-optional-locks status --porcelain) ]]
[[ -x $PYTHON && -x $VLLM_PYTHON && -w $PACE_CHAIN_LOG_DIR && -w $ARCHIVE_STAGE_ROOT ]]

submit_rank1_lr() {
    local algorithm=$1 seed=$2 suffix keep name
    local -a critic=()
    [[ $seed == 43 || $seed == 44 ]] || return 2
    case "$algorithm" in
        ppo) suffix=-critic-r16; keep=8; critic=(--critic-lora-rank 16 --critic-learning-rate 0.00001) ;;
        vineppo) suffix=; keep=2 ;;
        *) return 2 ;;
    esac
    name="vp38-rho-$algorithm-actor-r1-lr3e5$suffix-s$seed"
    [[ ! -e $T/$name && ! -e $ARCHIVE_STAGE_ROOT/training/pace_ice/$name ]] || return 2
    sbatch --parsable --time=04:00:00 --constraint=gpu-h100 --job-name="$name" \
        --output="$PACE_CHAIN_LOG_DIR/%x-%j.out" --error="$PACE_CHAIN_LOG_DIR/%x-%j.err" \
        experiments/training/pace_ice/train_node_local_lora.slurm "$T/$name" \
        --algorithm "$algorithm" --task gsm8k --model-protocol rhomath --expected-gpu H100 \
        --model-path "$S/cache/models/rho-1b-sft-GSM8K" --dataset-path "$S/cache/datasets/gsm8k" \
        --seed "$seed" --dtype bfloat16 --finetuning lora --lora-rank 1 --lora-alpha 2 \
        --learning-rate 0.00003 "${critic[@]}" --lr-schedule constant --kl-coef 0.0001 \
        --num-iterations 200 --prompts-per-iteration 16 --num-samples 8 --update-epochs 2 \
        --minibatch-size 32 --microbatch-size 4 --mc-num-samples 9 \
        --backend vllm --num-workers 1 --worker-placement colocated --math-grader-workers 1 \
        --checkpoint-every 25 --resume-checkpoint-every 5 --checkpoint-format compact-lora \
        --keep-checkpoints "$keep" --archive-checkpoints no \
        --evaluation validation-test --validation-rounds 4 --eval-seed 42 --eval-batch-size 256 \
        --wandb-mode online --wandb-entity tsawada --wandb-group rhomath-rank1-lr-replication --wandb-name "$name"
}

# Invoke individually after preflight and quota checks, not as a batch:
# submit_rank1_lr ppo 43
# submit_rank1_lr vineppo 43
# submit_rank1_lr ppo 44
# submit_rank1_lr vineppo 44
```

## Completion and acceptance

- Monitor stdout/stderr, Slurm and W&B. Check effective config, model/data provenance, GPU and real adapter rank, finite metrics and validation at the first scheduled save. Require iterations 1–200 (25,600 primary rollouts), all eight scheduled checkpoints' validation records (25 through 200, four rounds each) and the normal frozen selection: highest **unrounded** validation Pass@1, earliest iteration on an exact tie. The iteration-0 baseline is not a candidate. The launcher evaluates the winner with the existing [frozen-test protocol](../../../../experiments/training/EVALUATION.md#frozen-selection-and-final-test). Use 16 vLLM rounds on all 1,319 questions, eval seed 42 (round seeds 42–57), RhoMath strict grader; one answer per question per round, not pass@16. Do not choose checkpoints or change the recipe using held-out results. VinePPO keeps latest two checkpoints plus the winner; older losing checkpoints' validation and hashes still belong in the manifest.
- Require `COMPLETE`, `test-complete.json`, `selection-frozen.json`, consistent selection/result/checkpoint digests and an `ARCHIVE_VERIFIED` record plus the byte-verification stdout receipt. Read-only result roots are under `$T`; node-local jobs publish records without `.pt` weights. The weights are in `hf://buckets/tsawada/cs8803-drl-f26_vineppo/training/pace_ice/<run>`. Do not download multi-GB weights just to analyze these records. Use the [archive retry entry point](../../../../scripts/remote_sync/node_local_archive.py) on an appropriate compute allocation if a complete pending stage survives: from the pinned tree run `PYTHONPATH=src:. "$PYTHON" -m scripts.remote_sync.node_local_archive "$T/$name" "$ARCHIVE_STAGE_ROOT"` with the actual failed run name, **without** `--source`. Never relaunch into or delete a published/pending run, and do not use `archive_run.slurm` (which prunes local weights). For a failure before publication, diagnose the exact phase and confirm no usable pending or node-local evidence before submitting any fresh attempt under a distinct name. Log any name override explicitly in the ledger.

## Analysis and deliverables

1. Produce a new dated JSON/CSV snapshot under `artifacts/training/pace_ice/results-summary-<timestamp>_rhomath-rank1-lr` and a report-ready note under `prose/agent-reports/`. The expected matrix has **18 cells** (2 methods × 3 seeds × 3 recipes). Reuse the validation/hash/receipt logic from [the A2 collector](../../../../scripts/figures/collect_actor_rank_interaction.py) and the `extract`/`ci` helpers exposed by [the results collector](../../../../scripts/figures/collect_results_summary.py) in a focused analysis entry point or opt-in mode. A2 currently hardcodes high-LR rank 1 to **seed 42** and its existing `interaction_by_seed` measures **rank**, not LR; a plain rerun is not this analysis. Preserve old snapshots and default collector behavior. On PACE, resolve the canonical run root and use the historical ledger plus a separate new submission ledger (do not edit the old one). Recheck the 14 source records and their archived provenance. If records must be restored, use a separate analysis directory with verified digests and explicit source-path mapping rather than mutating originals or estimating intervals from the CSV.
2. For each seed, align strict binary test results by `example_id` across all arms and assert exactly one record per question per round, the same 1,319 IDs, and equal test dataset and protocol (including grader and eval seeds). Let each arm's per-question score be its mean over the 16 rounds. The primary contrast is `D_s = (Vine_r1_high − Vine_r1_low) − (PPO_r1_high − PPO_r1_low)`. Compute it **on each question** and then average, in pp, with the established 95% question-clustered interval `100 × (mean ± 1.96 × sample_SD / sqrt(1319))`. Use the same paired calculation for both individual LR gains and each method's `r1_high − r16_low` and `r1_low − r16_low` gaps. Do not subtract marginal CI endpoints or treat 21,104 responses as independent. Unit/sanity check the signs by reproducing seed 42's **+4.70 pp** from full-precision records.
3. Show `D_43` and `D_44` individually and their replication-only mean; also show all three `D_s`, equal-weight mean, and the descriptive three-seed 95% `t` interval (`df=2`, `t=4.30265`, sample SD divided by `sqrt(3)`). Question intervals are conditional on each seed and do not quantify training-seed variation. If a seed lacks a verified cell, leave its contrast missing, show the verified subset and the exact blocker, and do not report a three-seed interval. Distinguish a larger LR gain from closing the gap to rank 16. Rank-16 comparators are historical (PPO `95de38c`, VinePPO `1c7ea5d`) and only at `1e-5`; high-LR versus rank-16 changes both rank and LR, so do not claim a pure rank effect, optimality or a causal mechanism.
4. Deliver one row per cell with effective actor/critic LR and ranks, selected iteration/validation score, strict test score, total `iteration_seconds` in H100-hours for the new runs, separate Slurm elapsed/time for test and archive where available, and provenance (training commit, Slurm IDs, W&B links, selection/checkpoint/test hashes, archive URI and receipt). Include a seed-level table of gains, interactions and rank-16 gaps. Record `source ./bash.sh; timestamp` and `git rev-parse --short HEAD` for new prose/logs. Validate the focused analysis against the seed-42 reference and assert all complete rows use matching recipes and protocols. Do not overwrite prior artifacts, commit, or edit the manuscript.

## Copyable goal

```text
/goal Execute only experiment 2 in prose/workflow/tasks/agent-tasks/20261206-031748_rhomath-rank1-lr-replication-handoff.md. On PACE, check duplicates, provenance, credentials and quota; use detached training pin 5498ed2 and train_node_local_lora.slurm to run only the four missing fresh RhoMath GSM8K 200×128 cells: rank-1 VinePPO (K=9) and rank-1 PPO (critic rank 16, critic LR 1e-5), actor LR 3e-5, seeds 43 and 44. Preserve the original validation and strict frozen 16-round H100 test, use W&B online, and byte-verify each bucket archive. Reuse the 14 historical reference cells. Report per-seed question-paired VinePPO-minus-PPO differences in LR gains, both methods' gaps to their rank-16 baselines, the replication-only mean and the descriptive three-seed summary. Deliver a dated JSON/CSV ledger and prose/agent-reports note with provenance or the verified subset and exact blockers. Do not run experiments 1/3/4, other LR/rank cells, or edit the manuscript.
```
