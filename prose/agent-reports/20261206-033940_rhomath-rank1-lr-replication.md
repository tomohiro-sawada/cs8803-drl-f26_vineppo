# RhoMath rank-1 learning-rate replication

Snapshot `20261206-033940` EST at checkout `6e25067`. Experiment 2 covers RhoMath 1.1B on GSM8K at 200 iterations × 128 primary rollouts. The rank-1 actor LR comparison is `1e-5` versus `3e-5`. PPO uses a rank-16 critic at LR `1e-5` and VinePPO uses `K=9`.

## Verified historical results

All 14 historical cells were re-read from the canonical PACE result root. The collector matched the A2 selection, checkpoint and test digests and the archived byte-verification receipts. It checked all eight validation checkpoints, the frozen tie rule and 16 strict Pass@1 rounds on the same 1,319 questions. The current bucket and W&B preflight verified access and found zero matches for the four fresh run names. Scratch quota was 287.9/300 GB used, so submission is serial.

Each entry is a percentage-point change with a 95% interval clustered by question within a training seed. Each rank-16 gap uses the corresponding method and seed's historical rank-16 actor at `1e-5`.

| Seed | PPO LR gain | VinePPO LR gain | VinePPO minus PPO gain | PPO low-LR gap | PPO high-LR gap | VinePPO low-LR gap | VinePPO high-LR gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | +0.92 [-0.50, +2.34] | +5.62 [+3.91, +7.32] | +4.70 [+2.68, +6.71] | -3.96 [-5.32, -2.60] | -3.04 [-4.53, -1.54] | -5.22 [-6.88, -3.56] | +0.39 [-1.27, +2.06] |
| 43 | — | — | — | -1.62 [-3.05, -0.19] | — | -4.80 [-6.47, -3.14] | — |
| 44 | — | — | — | -3.91 [-5.39, -2.43] | — | -6.00 [-7.52, -4.48] | — |

Seed 42 was the original outcome-triggered LR check. Seeds 43 and 44 are the replication seeds. Their high-LR results, the replication-only mean and the descriptive three-seed interval are pending. The high-LR gaps compare recipes that differ in both actor rank and LR. The historical PPO rank-16 runs used `95de38c` and the historical VinePPO rank-16 runs used `1c7ea5d`.

The live bucket recheck downloaded and matched the SHA-256 digests of all 28 archived selection and test-result JSON objects and found all 14 selected checkpoint objects. The original receipts cover byte verification of the weights. The staged validation and test datasets also matched the original frozen plan by normalized digest. [Bucket provenance](../../artifacts/training/pace_ice/results-summary-20261206-033555_rhomath-rank1-lr/historical-bucket-provenance.json)

## Replication status

PPO seed 43 was submitted as Slurm job `7587897` from the clean detached `5498ed2` worktree using the same learner and vLLM package versions as the original. The staged SFT revision, weight digest, tokenizer digest and normalized training data matched the recorded provenance. At `20261206-035934` EST (checkout `6e25067`), Slurm reported `PENDING (Priority)` with no estimated start. The other three cells await a verified frozen test, byte-verified archive and cleared staging directory for the preceding allocation.

[Cell ledger (JSON)](../../artifacts/training/pace_ice/results-summary-20261206-033555_rhomath-rank1-lr/rank1-lr-replication.json) · [Cell ledger (CSV)](../../artifacts/training/pace_ice/results-summary-20261206-033555_rhomath-rank1-lr/rank1-lr-replication.csv) · [Exact submission record](../../artifacts/training/pace_ice/results-summary-20261206-033555_rhomath-rank1-lr/submissions.json)
