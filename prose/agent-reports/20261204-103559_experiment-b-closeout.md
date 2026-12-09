# Experiments A2 and B closeout

Recorded 20261204-103559 EST at `fb48d4c`. Publication update 20261204-165055 EST at `65979c5` on `tom/work`.

## Decision

**Stop after Step 2a.** Among 142 schedules tested against fixed K=9 and 198 against fixed K=5, none lowered both prefix-weighted and depth-averaged MAE on seed 42 while using 90–100% of the fixed arm's expected Monte Carlo tokens. No schedule qualified for validation on seed 43.

| Fixed K | Seed 42 expected tokens | Seed 42 prefix MAE | Seed 42 depth-averaged MAE |
|---:|---:|---:|---:|
| 9 | 825,104 | 0.05110 | 0.04315 |
| 5 | 458,391 | 0.06671 | 0.05616 |

The calibration used 256 continuations per distinct prefix from the RhoMath GSM8K rank-16 PPO replays. Slurm job 7522363 verified A2 and then stopped because the diagnostic assumed binary rewards. The rerun retained all rewards in {-1, 0, 1} and computed the exact expected absolute difference between a K-subset and its disjoint complement. Seed 43 fixed-arm profiles and per-depth counts, lengths, and MAE curves are in the [calibration JSON](../../artifacts/training/pace_ice/results-summary-20261204-103559_experiment-b/b-depth-calibration.json).

The candidate family consists of clipped, front-loaded linear schedules. Expected costs and errors come from PPO replay prefixes. The finding applies to this search and cannot establish the behavior of other schedules or of VinePPO during training.

## A2 prerequisite

The collector verified all 22 A2 rows against completion records and archive receipts. At the fixed learning rate, the VinePPO-minus-PPO gap was 2.26 points at rank 16 and 1.00 point at rank 1 for seed 42. Across seeds 42–44 the rank-1 minus rank-16 change in that algorithm gap averaged −2.18 points with a three-seed 95% t interval of [−4.57, +0.21]. The interval includes zero. [Final CSV](../../artifacts/training/pace_ice/results-summary-20261204-103559_experiment-b/a2-actor-rank-interaction.csv) · [JSON](../../artifacts/training/pace_ice/results-summary-20261204-103559_experiment-b/a2-actor-rank-interaction.json) · [Fixed-LR figure](../../artifacts/training/pace_ice/results-summary-20261204-103559_experiment-b/a2-actor-rank-interaction.pdf)

At rank 1, raising the learning rate from 1e−5 to 3e−5 raised seed-42 strict Pass@1 to 45.81% for PPO (+0.92 points [−0.50, +2.34]) and 51.51% for VinePPO (+5.62 [3.91, 7.32]). At rank 256, lowering the learning rate to 2e−6 raised PPO to 44.02% (+6.16 [4.39, 7.93]) and left VinePPO at 49.10% (+0.05 [−1.75, +1.85]). These paired intervals describe held-out question variation within seed 42. The controls show that learning rate can materially affect the observed rank effects. [PPO rank 1, job 7475922](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/bae8302002944d698145228b712d9744) · [VinePPO rank 1, job 7475923](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/7ab154efd0544d07aa748068b3ad06ee) · [VinePPO rank 256, job 7475924](https://forge.coreweave.com/wandb/tsawada/vineppo/runs/211f49377e3d48479991e659a71d54e9)

## Reproduce the offline calibration

`RUN_ROOT` needs the archive JSONL for both `value-replay-rho-ppo-rank16-s42-i200-30` and `value-replay-rho-ppo-rank16-s43-i200-30`.

```bash
python -m scripts.diagnostics.calibrate_depth_mc_schedule "$RUN_ROOT" b-depth-calibration.json
```
