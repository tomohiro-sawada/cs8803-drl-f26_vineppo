# VinePPO modification experiments

20261202-024706 EST · `56449b2` · `tom/work`

The PPO GSM8K sweep is complete for both models. The RhoMath rank-1 preflight and dependent A2 runs are in Slurm. The A1 650 × 512 full-critic replay is still queued, and B is waiting for A2.

## PPO actor-rank sweep

Seed 42 in all cells. The critic stayed at rank 16, and actor alpha/rank stayed at 2. Each score comes from a validation-selected checkpoint and 16 held-out rounds. The export checks the test result and selection digests, the per-question scores, the trained rank, and the archive evidence. All six new cells have an `ARCHIVE_VERIFIED` marker. Historical rank-16 references carry byte-verification receipts from archive jobs `7293228` and `7300740`, which archive the frozen backbone separately. [Collector output and W&B provenance](../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/ppo-actor-ranks.json) · [CSV](../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/ppo-actor-ranks.csv) · [Figure](../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/ppo-actor-ranks.pdf)

| Actor rank | RhoMath 200 × 128 strict Pass@1 | OLMo 50 × 128 strict Pass@1 | OLMo lenient Pass@1 |
|---:|---:|---:|---:|
| 4 | 46.43% | 86.95% | 89.96% |
| 16 | 48.85% | 88.83% | 90.01% |
| 64 | 46.61% | 88.83% | 90.03% |
| 256 | 37.86% | 86.82% | 88.66% |

The OLMo rank-4 gap from rank 16 shrinks from −1.88 points strict [−2.61, −1.16] to −0.05 points lenient [−0.49, +0.38]. This is consistent with sensitivity to answer formatting. RhoMath rank 256 trails rank 16 by 10.99 points at the fixed learning rate. The rank-256 learning-rate control will help interpret that drop. [OLMo rank 4](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/0de72c36c9e94fd3a41208ff53538d6e) · [OLMo rank 16](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/ed6aa7cae74e4ab2942d7b5db541a179) · [RhoMath rank 16](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/4a6e9bc74810491fab4712c0d2c2cc0e)

## A1. Can a cheaper PPO critic close the gap?

For 200 × 128 across seeds 42–44, full-critic PPO took 2.33–2.47 hours, rank-16-critic PPO took 1.13 hours, and VinePPO took 1.37–1.42 hours. Rank-16-critic PPO gained 0.61 percentage points over full-critic PPO, with a three-seed 95% t interval of [−5.63, +6.85]. VinePPO gained 3.82 points over rank-16-critic PPO [0.48, 7.15]. The actor uses rank-16 LoRA throughout. The critic comparison bundles FP32 full training with BF16 LoRA training and associated checkpoint costs. [Per-seed training and timings](../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/a1-training.csv) · [Time–accuracy plot](../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/a1-critic-time-accuracy.pdf) · [Paired intervals and W&B runs](../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/a1-critic-comparison.json)

| 650 × 512, seed 42 | Recorded training time | Critic update | MC estimation | Strict Pass@1 |
|---|---:|---:|---:|---:|
| Full-critic PPO | 26.85 h | 66.1% | 0% | 53.62% |
| Rank-16-critic PPO | 13.11 h | 37.9% | 0% | 54.26% |
| VinePPO | 15.11 h | 0% | 49.8% | 56.90% |

At 650 × 512, rank-16-critic PPO was the fastest of the three runs. VinePPO gained 2.64 points over that run [0.86, 4.42]. The interval pairs held-out questions from one training seed. [Full-critic PPO](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/116ea5f7d5b54879b0a4ecab61e817ae) · [Rank-16-critic PPO](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/8737ac48cf3741ada61c0cb8a483973f) · [VinePPO](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/1738284b47af4e3390aa8b79494403cd)

| PPO replay | Critic MAE | Critic EV | Disjoint MC(9) MAE | Disjoint MC(9) EV |
|---|---:|---:|---:|---:|
| Full critic, 200 × 128, seed 43 | 0.301 | 0.247 | 0.056 | 0.949 |
| Rank-16 critic, 200 × 128, seed 43 | 0.279 | 0.421 | 0.055 | 0.951 |
| Rank-16 critic, 200 × 128, seed 42 | 0.312 | 0.263 | 0.051 | 0.956 |
| Rank-16 critic, 650 × 512, seed 42 | 0.179 | 0.646 | 0.042 | 0.967 |
| Full critic, 650 × 512, seed 42 | Pending | Pending | Pending | Pending |

The MC estimates use continuations from each PPO replay and disjoint reference samples. The prefix distribution can differ between PPO checkpoints. The results support a value-estimation gap on replayed prefixes and cannot establish that it caused the held-out Pass@1 differences. Replay `7446497` remains queued after successful checkpoint restore `7446496`. Archive verification for both 650 × 512 replays is part of the queued job. [Replay data and job IDs](../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/a1-replays.csv)

## A2. Actor rank by credit assignment

The current evidence covers five of the ten fixed-LR seed-42 cells. At rank 16 VinePPO leads rank-16-critic PPO by 2.26 points [0.70, 3.83] on paired questions. The rank-16 gap alone cannot establish how the gap changes at rank 1. The primary estimate is the three-seed difference-in-differences between rank 1 and rank 16. The report will show a question-paired interval per seed and a separate t interval over the three training seeds. [Partial matrix and analysis quantities](../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/a2-actor-rank-interaction.json) · [CSV](../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/a2-actor-rank-interaction.csv) · [Partial figure](../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/a2-actor-rank-interaction.pdf)

| Order | Run or gate | Slurm |
|---:|---|---|
| 1 | Two-update PPO rank-1 preflight | `7475750` |
| 2 | CPU check of adapter rank, vLLM publications, checkpoint reload, held-out receipt and archive bytes | `7475782` |
| 3 | PPO and VinePPO rank 1, seed 42 | `7475783`, `7475784` |
| 4 | VinePPO ranks 4, 64 and 256, seed 42, serial staging | `7475807`, `7475808`, `7475809` |
| 5 | PPO rank 256, seed 42, LR 2e−6 | `7475810` |
| 6 | PPO and VinePPO rank 1, seed 43 | `7475811`, `7475812` |
| 7 | PPO and VinePPO rank 1, seed 44 | `7475813`, `7475814` |

The launch ledger records the fixed H100 recipe, log paths, dependencies and training pin `5498ed2`. Production uses the clean detached `worktrees/vp38-5498ed2` and `train_node_local_lora.slurm`, with W&B online and byte verification before each job succeeds. New VinePPO runs archive after evaluation because the reference's in-training checkpoint uploads require shared-scratch paths. Use checkpoint-phase timing when comparing wall-clock across those archival protocols. To fit staging quota, the PPO rank-256 LR control retains the two newest checkpoints plus the validation winner. It keeps the checkpoint and validation cadence. The rank-256 VinePPO LR control triggers if the fixed-LR rank-256 score drops over 2 points. Both algorithms get the rank-1 LR control if either fixed-LR rank-1 score drops over 1.5 points. CPU gates `7475920` and `7475921` check those thresholds on the byte-verified held-out results. Jobs `7475922`–`7475924` receive GPU allocations only if their score gate passes. The conditional controls run serially after the fixed wave to keep archive staging within quota. [Launch ledger](../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/vp38-submissions.json) · [Slurm accounting](../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/slurm-accounting.psv) · [Queue snapshot](../../artifacts/training/pace_ice/results-summary-20261202-023704_modification-experiments/slurm-queue.psv)

PACE reported about 16 GiB of scratch headroom and all 48 H100s allocated. The bucket reported 774.2 GB stored, leaving about 225.8 GB under the previously recorded 1 TB allowance. The RhoMath model was already staged locally. A2 W&B run URLs and archive receipts will populate after jobs execute.

## B. Depth-scheduled Monte Carlo

Calibration awaits A2. The offline gate compares fixed K and a non-increasing schedule using measured suffix lengths, disjoint reference rewards and expected MC generated tokens. A candidate must improve both prefix- and step-weighted MAE at matched expected cost before any implementation or GPU run. The calibration uses PPO replay prefixes as a proxy for the VinePPO training prefix distribution. Any training comparison still needs realized MC token accounting. [Execution handoff](../workflow/tasks/agent-tasks/20261202-022825_vineppo-modification-experiments-handoff.md)
