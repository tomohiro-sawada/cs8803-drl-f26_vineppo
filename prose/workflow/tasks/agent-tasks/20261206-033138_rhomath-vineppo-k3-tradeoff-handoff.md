# Handoff: VinePPO K=3 vs. K=9 at a fixed primary-rollout budget

Prepared `20261206-033138` EST at checkout HEAD `6e25067`. This is **experiment 3 only** from the [follow-up plan](20261206-030043_followup-experiments.md). No jobs were submitted and no training code was changed while preparing this handoff.

## Question and fixed design

Does using **three** instead of **nine** MC continuations per distinct nonterminal reasoning prefix save H100 time without giving up much strict held-out accuracy? Run **three fresh RhoMath 1.1B–GSM8K VinePPO jobs** at `K=3`, actor LoRA rank 16, training seeds **42, 43, 44**. Reuse the same-seed `K=9` and rank-16 LoRA-critic PPO runs. All arms consume **200 × (16 prompts × 8 primary continuations) = 25,600 primary rollouts**; the primary budget is not an MC-token or equal-time budget. The sole learning-recipe change from `K=9` is `--mc-num-samples 3`; keep `--num-samples 8`, the deduplicated prefix policy, training reward, step splitting, optimizer and evaluator unchanged. Start from the same SFT model, not a `K=9` checkpoint.

The [December 4 results snapshot](../../../../artifacts/training/pace_ice/results-summary-20261204-162307_ppo-actor-closeout/results.json), `value_replay.rank16-s42-i200` and `rank16-s43-i200`, shows replayed prefix-value MAE decreasing from about `0.083 → 0.051` and `0.091 → 0.055`, respectively, from `K=3` to `K=9`. Those are results on frozen PPO prefixes using disjoint continuation references, not evidence about trained VinePPO policy accuracy. This is a **fixed-K online** study, not the [closed depth-schedule experiment](../../../agent-reports/20261204-103559_experiment-b-closeout.md). Do not rerun replay, tune another K, implement a schedule, run experiments 1/2/4, or edit the manuscript.

## Baselines to reuse, not retrain

Canonical run root `T=/storage/ice1/2/9/tsawada7/cs8803-drl-f26_vineppo/training/pace_ice`. `K=9`: `handoff-rho-vineppo-200-s{seed}-03`, clean training commit `1c7ea5d8f758fdfd4fd6210fcd5914c56d4b871f`. PPO: `handoff-rho-ppo-lora-critic-rank16-200-s{seed}-30`, training commit `95de38c`; this is **rank-16 actor and rank-16 critic**, not the full-critic PPO or any 650-iteration arm. Baseline expected values below come from the snapshot's `rhomath-gsm8k` entries `VinePPO 200` and `PPO rank-16 200`; the [A2 snapshot](../../../../artifacts/training/pace_ice/results-summary-20261204-103559_experiment-b/a2-actor-rank-interaction.json) provides full commit, W&B, selection/test hashes and archive receipt paths for these six rank-16 actor rows.

| Seed | K=9 strict Pass@1 / selected iter / H100 h | PPO strict Pass@1 / selected iter / H100 h | K=9 / PPO training jobs | K=9 / PPO archive jobs |
|---|---|---|---|---|
| 42 | 51.11% / 200 / 1.379 | 48.85% / 175 / 1.128 | `7226480` / `7293227` | `7230112` / `7293228` |
| 43 | 51.40% / 200 / 1.420 | 46.82% / 200 / 1.128 | `7226481` / `7298729` | `7230164` / `7298730` |
| 44 | 52.67% / 200 / 1.373 | 48.06% / 175 / 1.125 | `7226482` / `7298731` | `7230236` / `7298732` |

Training time in the table is through **iteration 200**, not just through the selected checkpoint. All six allocations were H100 per `sacct`. On PACE, the three `K=9` plans matched each other except for seed and tracking name. Their metrics each contained 200 rows and 25,600 primary continuations; recorded MC counts were 617,526 / 617,949 / 605,421, with 52.12M / 56.02M / 48.96M generated MC tokens. Use the raw rows and held-out records for exact results; the already reported same-seed `K=9 − PPO` strict gaps of **+2.26 / +4.58 / +4.61 pp** are an analysis sanity check, not a result for `K=3`.

## PACE preflight and launch

1. **Check for duplicate work and space.** Recheck `squeue -u tsawada7`, `sacct`, scratch, bucket (both `training/pace_ice` and `checkpoint-history/training/pace_ice` prefixes) and W&B for existing or active matching cells. Target names are `rho-vineppo-k3-r16-200-s42`, `-s43`, `-s44` (full prefix each time). The queue was empty and the local `*vineppo*k3*` check found no runs at preparation; W&B and bucket state were not rechecked. Adopt matching valid work; don't cancel or duplicate other jobs. Scratch was **287.9/300 GB used**; use one run at a time, rechecking headroom before each. The original wave reserved 10 GiB of shared headroom per short VinePPO run. Also check node-local temporary storage for one ~4.4 GB frozen-base verification download and bucket headroom for both archive namespaces (roughly 10–11 GB per seed based on the reference). Do not delete historical runs or weights to make room. Budget roughly 3 H100 training hours if MC generation scales approximately with K and other costs stay fixed; reserve up to the historical K=9 comparator total of ~4.17 recorded training hours for planning, plus setup and test. This is an estimate, not a promised speedup or a cutoff.
2. **Use the historical training pin.** `$S/worktrees/1c7ea5d` was the source in all three original `chain-plan.json` files but was absent at preparation. From the project checkout, recreate it if absent with `git worktree add --detach /storage/ice1/2/9/tsawada7/cs8803-drl-f26_vineppo/worktrees/1c7ea5d 1c7ea5d8f758fdfd4fd6210fcd5914c56d4b871f`, after checking for a stale registration with `git worktree list`. Assert the exact commit and a clean tree. Do not silently switch to the newer A2 pin or its node-local training launcher; the historical pin and archival policy make the timings more comparable. Compare each seed's command against `$T/handoff-rho-vineppo-200-s{seed}-03/chain-plan.json` and `attempt-0000/metadata.json`. The command below preserves the original options, changing K and tracking/output names and adding the explicit H100 assertion supported at that pin.
3. **Verify the stack and input provenance.** Use the established learner and vLLM Python environments from the project checkout, the model under `$S/cache/models/rho-1b-sft-GSM8K` (`realtreetune/rho-1b-sft-GSM8K` revision `b28fda3216f8178c1f37c3c764196e3ca2439a30`), and the staged `$S/cache/datasets/gsm8k` with the same train/validation/test split fingerprints and tokenizer as the references. Test-split `examples_sha256` in the snapshot is `2757a9cc87870fb8ac52150e08b6022471bc47614f4ab4da7b1a85e4b9e85d1e`. Check executable interpreters and HF/W&B credentials without printing secrets; ensure the historical worktree sees approved credentials, including `HF_TOKEN` for online checkpoint upload and read-back despite offline model/data loading. Verify the legacy `$HOME/scratch/cs8803-drl-f26_vineppo` in the pinned archive helper resolves to `$S` (it did at preparation). See the [reproduction setup](../../../../README.md#reproduce-the-experiments). Use PACE `ice-gpu` / `math` / `coc-ice`, one H100 (historical H100 80GB HBM3), 12 CPUs and 96 GiB from the launcher, with the historical five-hour limit. If the environment has changed, verify compatibility on the first run before starting the remaining seeds; don't change model, K or batch sizes to get it running.
4. **Submit one missing cell after preflight.** Use the historical `train_resumable.slurm`; it writes the plan and can continue a preempted run. Its automatic test honors the frozen validation winner. Keep `--archive-checkpoints yes` to match the three `K=9` runs, including synchronous checkpoint-history uploads/verification during training. `--keep-checkpoints 2` retains the latest two plus the validation winner if older; archived losers still have immutable receipts. Capture exact commands, Slurm IDs and log paths. Watch the chain and W&B on the first seed and check configuration and timing by the first scheduled checkpoint. Follow `status.json` and the chain's successor if yielded; an allocation exit is not run completion. A failure in upload or validation is a failed run, not permission to silently change the protocol.

```bash
set -euo pipefail
S=/storage/ice1/2/9/tsawada7/cs8803-drl-f26_vineppo
T="$S/training/pace_ice"
PROJECT=/home/hice1/tsawada7/Files/projects/cs8803-drl-f26_vineppo
export PYTHON="$PROJECT/.venv/bin/python" VLLM_PYTHON="$PROJECT/.venv-inference-glibc2.34/bin/python"
export TRAINING_CACHE="$S/cache" PACE_CHAIN_LOG_DIR="$S/logs"
export WANDB_BASE_URL=https://api.forge.coreweave.com
cd "$S/worktrees/1c7ea5d"
[[ $(git rev-parse HEAD) == 1c7ea5d8f758fdfd4fd6210fcd5914c56d4b871f ]]
[[ -z $(git --no-optional-locks status --porcelain) ]]
[[ -x $PYTHON && -x $VLLM_PYTHON && -w $PACE_CHAIN_LOG_DIR ]]

submit_k3() {
    local seed=$1 name
    [[ $seed == 42 || $seed == 43 || $seed == 44 ]] || return 2
    name="rho-vineppo-k3-r16-200-s$seed"
    [[ ! -e $T/$name ]] || return 2
    sbatch --parsable --time=05:00:00 --constraint=gpu-h100 --job-name="$name" \
        --output="$PACE_CHAIN_LOG_DIR/%x-%j.out" --error="$PACE_CHAIN_LOG_DIR/%x-%j.err" \
        experiments/training/pace_ice/train_resumable.slurm "$T/$name" \
        --algorithm vineppo --task gsm8k --model-protocol rhomath --expected-gpu H100 \
        --model-path "$S/cache/models/rho-1b-sft-GSM8K" --dataset-path "$S/cache/datasets/gsm8k" \
        --seed "$seed" --dtype bfloat16 --finetuning lora --lora-rank 16 --lora-alpha 32 \
        --learning-rate 0.00001 --lr-schedule constant --kl-coef 0.0001 \
        --num-iterations 200 --prompts-per-iteration 16 --num-samples 8 --update-epochs 2 \
        --minibatch-size 32 --microbatch-size 4 --mc-num-samples 3 \
        --backend vllm --num-workers 1 --worker-placement colocated --math-grader-workers 1 \
        --checkpoint-every 25 --resume-checkpoint-every 5 --checkpoint-format compact-lora \
        --keep-checkpoints 2 --archive-checkpoints yes \
        --evaluation validation-test --validation-rounds 4 --eval-seed 42 --eval-batch-size 256 \
        --wandb-mode online --wandb-entity tsawada --wandb-group rhomath-vineppo-k3 --wandb-name "$name"
}

# Invoke separately, only for missing cells, after preflight and quota checks:
# submit_k3 42
# submit_k3 43
# submit_k3 44
```

## Completion, archiving and comparison

- **Accept a run only with full evidence.** Verify the retained lineage covers iterations 1–200 exactly once, with 128 primary continuations per row and finite metrics. Check `mc_continuations == K * mc_expansions` for every VinePPO row (verified for historical `K=9`), positive aggregate MC work for VinePPO and zero for PPO. `mc_expansions` counts the deduplicated prefixes sent to the MC sampler; their count and output lengths can change with the policy. Verify H100 metadata, effective actor rank/alpha/LR and same prefix policy. Require all eight scheduled candidates (25, 50, …, 200), four validation rounds per candidate, and select highest **unrounded** validation Pass@1, earliest iteration on an exact tie. The iteration-0 baseline isn't eligible. Require `COMPLETE`, `selection-frozen.json`, and the `test-complete.json` selection/checkpoint/result digest binding. Use the [frozen strict vLLM test](../../../../experiments/training/EVALUATION.md#frozen-selection-and-final-test) on all 1,319 questions in 16 rounds, eval seed 42 (use the frozen vLLM per-request seed policy), batch size 256. This is mean Pass@1, not pass@16, majority vote, or 16 independent seeds. No test-driven checkpoint selection.
- **Archive and verify.** Require the pinned per-checkpoint receipts under `attempt-*/checkpoints` (retained locally or present in the archive) and a nondeleting whole-run push and SHA256 verification to `hf://buckets/tsawada/cs8803-drl-f26_vineppo/training/pace_ice/<run>`. From the tooling checkout (`6e25067` or a verified compatible version), in a separate `ice-cpu` compute allocation with network and node-local temp, use `"$PYTHON" -m scripts.remote_sync.hf_bucket_sync push "$T/$name" --root "$S"` then `"$PYTHON" -m scripts.remote_sync.hf_bucket_sync verify "$T/$name" --root "$S" --manifest "$PACE_CHAIN_LOG_DIR/$name-archive-manifest.json"` with the actual completed name. Retain stdout and the manifest outside the immutable run. See [archive contract](../../../../scripts/README.md#quickstart). Do **not** use `archive_run.slurm`, which ends with local pruning. If whole-run archiving fails, retry the archive rather than retraining. Do not use bucket deletes or overwrite prior run artifacts.
- **Timing estimand.** For each seed and arm use `T = sum(iteration_seconds) / 3600` at **200 iterations** on one H100. Preserve full precision; count only the retained training trajectory including scheduled validation and checkpoint I/O. Exclude queue/startup, discarded work, final test and the separate whole-run archive; report Slurm elapsed and any retried allocations separately. The historical in-loop `archive_candidate` is timed inside `checkpoint_seconds`, so also show `sum(iteration_seconds − checkpoint_seconds) / 3600` as a checkpoint-excluded sensitivity for all three arms. This is not GPU kernel time. Report `T_K9 − T_K3` (positive means hours saved), `100 × (T_K9 − T_K3) / T_K9`, and `T_PPO − T_K3` as the reference difference. Report stage breakdown at least for `mc_estimation_seconds`, `checkpoint_seconds`, and `validation_seconds`; `mc_generation_seconds` is nested in MC estimation, not additive. Include actual primary and MC continuations/tokens so launched K is not mistaken for a 3× total speedup or a fixed realized token ratio. No imputation for missing timing rows; disclose timing/provenance mismatches or a different GPU variant.
- **Accuracy estimand.** Use the [existing results extractor and CI helper](../../../../scripts/figures/collect_results_summary.py) for `example_id` → mean strict correctness over 16 rounds; require exact per-round IDs, binary `correct`, matching test dataset/protocol/grader, and valid frozen digests. Pair within seed on all 1,319 question IDs. Compute `ΔAcc = Pass@1_K3 − Pass@1_K9` in pp, and `K3 − PPO` and `K9 − PPO` as reference contrasts. Compute the 95% question-clustered interval from the **per-question differences** (`100 × (mean ± 1.96 × sample_SD / sqrt(1319))`), not from subtracted marginal intervals or 21,104 presumed-independent answers. Reproduce the historical `K9 − PPO` gaps as a sanity check. Average seed-level paired effects with equal weights and report separate descriptive 95% t intervals across three seeds (`df=2`, `t=4.30265`) for the primary accuracy and time contrasts; question intervals do not capture seed-to-seed uncertainty. Where faster but less accurate, report the size of both changes; don't claim equivalence or noninferiority from an interval that includes zero. The PPO comparison is a historical algorithm reference with a different commit/archive protocol, not a controlled change in K.

## Deliverables and stop conditions

Create a new `artifacts/training/pace_ice/results-summary-<timestamp>_rhomath-vineppo-k3/` with JSON/CSV for the nine expected cells, paired seed deltas, and the submission/verification ledger; put the report-ready summary under `prose/agent-reports/`. Include selected iteration/validation score, strict score and intervals, hours and sensitivity, MC counts and tokens, and repo/GPU/environment/Slurm/W&B/hash/archive provenance. Reuse the existing extraction and validation logic in a focused analysis script or reproducible command; don't change baseline collector behavior or regenerate historical snapshots. Show the actual accuracy/time points (a small paired plot is optional). If any arm or artifact is blocked, give its exact blocker and the verified subset; no three-seed interval for an incomplete primary comparison. If records need restoring, recover into a separate analysis tree with verified digests and explicit path mapping; don't edit the original receipts. For new prose or logs record `source ./bash.sh; timestamp` and `git rev-parse --short HEAD`. Do not commit or edit unrelated files.

## Copyable goal

```text
/goal Execute only experiment 3 in prose/workflow/tasks/agent-tasks/20261206-033138_rhomath-vineppo-k3-tradeoff-handoff.md. On PACE, preflight duplicates, quota, inputs and credentials, then run only the three missing fresh RhoMath 1.1B–GSM8K VinePPO K=3, rank-16, 200×128 cells on H100 for seeds 42, 43 and 44. Recreate the clean detached historical training pin 1c7ea5d if needed. Match the K=9 recipe except for --mc-num-samples 3, preserve the original checkpoint archive policy and validation-selected strict 16-round test, keep W&B online, and byte-verify the archives. Reuse the six historical K=9 and rank-16 LoRA-critic PPO references. Report per-seed paired strict Pass@1 differences and H100-hours saved at 25,600 primary rollouts, checkpoint-excluded timing sensitivity, actual MC work, and separate seed-level uncertainty. Deliver a dated JSON/CSV ledger and prose/agent-reports summary with provenance, or the verified subset and exact blockers. Do not run experiments 1/2/4, rerun baselines, add a K sweep or edit the manuscript.
```
