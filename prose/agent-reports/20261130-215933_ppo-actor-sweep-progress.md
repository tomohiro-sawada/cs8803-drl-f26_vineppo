# PPO actor sweep and report closeout

20261130-215933 EST · `c075665`

## Results for the writeup

OLMo MATH VinePPO finished 50 updates at seed 42 and scored **72.89% Pass@1** on the 16-round held-out test. The checkpoint was selected by validation at iteration 50. Its paired gains were +2.30 points over SFT [1.38, 3.22], +1.03 over GRPO [0.22, 1.83], and +1.76 over rank-16-critic PPO [0.88, 2.65]. The intervals cluster by test question. This supersedes the pending cell and the MATH discussion in the November 26 draft. Archive job `7446241` linked the frozen base and verified 190 files, 4,546,547,625 bytes. [Training run](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/b7bbdb56675a49f3934ddc06fac14dfb)

- **RhoMath GSM8K.** At 200 × 128, three-seed mean Pass@1 is 51.73% for VinePPO, 47.60% for GRPO, 47.30% for full-critic PPO, and 46.21% for RLOO. At 650 × 512, seed-42 VinePPO leads full-critic PPO by 3.28 points [1.54, 5.03]. The three-seed VinePPO–GRPO gap is +3.06 points with a seed-level interval [−1.12, +7.24]. Keep the RLOO clipping and pre-clip gradient-norm caveat from the draft.
- **OLMo GSM8K.** VinePPO scored 89.18% strict and 90.08% lenient, while rank-16-critic PPO scored 88.83% strict and 90.01% lenient. Their paired strict gap is +0.35 points [−0.17, +0.88]. Official and lenient readings show the contribution of answer formatting. [VinePPO training run](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/a1e83cb10c8042dab7a8b1ca800a8eaa) · [PPO training run](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/ed6aa7cae74e4ab2942d7b5db541a179)
- **PPO critic ablation.** At RhoMath 200 × 128 and actor rank 16, seed-42 test Pass@1 was 48.85%, 47.68%, and 47.53% with critic ranks 16, 64, and 256. The full critic scored 45.57%. Across three seeds, rank-16 critic minus full critic was +0.61 points with a wide seed-level interval. At 650 × 512, rank-16 critic PPO scored 54.26% against 53.62% with the full critic, a paired +0.64 points [−1.08, +2.37] at seed 42. [Rank-16 critic at 650](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/8737ac48cf3741ada61c0cb8a483973f) · [Full critic at 650](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/116ea5f7d5b54879b0a4ecab61e817ae)

The [November 30 tables](../../artifacts/training/pace_ice/results-summary-20261130/tables.md) and [results JSON](../../artifacts/training/pace_ice/results-summary-20261130/results.json) carry the full comparisons, intervals, and W&B lineage. The [November 26 draft](20261126-192724_final-report-draft.md) describes the motivation, protocol, and earlier diagnostic analysis.

## GSM8K PPO actor sweep

Seed 42, with critic rank 16 and actor alpha/r = 2. The rank-16 rows are matched references. Pending cells show Slurm job IDs.

| Actor rank | RhoMath 1.1B, 200 × 128 | OLMo-3-7B-Instruct-SFT, 50 × 128 |
|---|---|---|
| 4 | `7446421` | `7446424` |
| 16 | 48.85% strict, iteration 175 | 88.83% strict, 90.01% lenient, iteration 50 |
| 64 | `7446309` | `7446422` |
| 256 | `7446310` | `7446423` |

Rank-16 reference training runs. [RhoMath](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/4a6e9bc74810491fab4712c0d2c2cc0e) · [OLMo](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/ed6aa7cae74e4ab2942d7b5db541a179)

The two-update RhoMath rank-4 smoke `7446240` and OLMo rank-256 smoke `7446242` use launcher pin `faef917`. Gates `7446419` and `7446420` require the 16-round smoke test and check adapter rank, worker capacity, and learner memory. Production pin `c075665` keeps checkpoints on the GPU node. Each run copies verified test records to shared scratch and verifies the checkpoint archive in the bucket. Rank 16 is the only actor rank with a completed production result on each model as of this update.

The matched full-actor PPO and the full-critic side of the 650 × 512 replay are pending. The completed short-budget critic replays and the single-seed long-budget PPO score comparison can already go into the report. [Execution handoff](../workflow/tasks/agent-tasks/20261130-213728_ppo-actor-rank-and-report-handoff.md)
