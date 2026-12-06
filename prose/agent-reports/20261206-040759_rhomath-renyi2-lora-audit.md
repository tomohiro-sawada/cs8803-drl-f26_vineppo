# RhoMath rank-16 actor checkpoint audit

Snapshot `20261206-040759` EST at checkout HEAD `6e25067`.

The checkpoint audit supports a paired Rényi-2 pilot. For both VinePPO and PPO, the median effective rank across 154 actor modules stayed below 8 at iterations 125, 150, 175 and 200 in all three seeds. At the last scheduled checkpoint, the median was 3.49–4.12 of 16 for VinePPO and 4.54–4.88 for PPO. The median scaled update Frobenius norms were similar across methods at iteration 200. These are within-checkpoint module medians.

| Seed | VinePPO rank | PPO rank | VinePPO norm | PPO norm |
|---|---:|---:|---:|---:|
| 42 | 3.487 | 4.630 | 0.124 | 0.122 |
| 43 | 4.116 | 4.877 | 0.123 | 0.123 |
| 44 | 3.630 | 4.536 | 0.124 | 0.122 |

Verified all 48 scheduled compact actor checkpoints against their validation SHA-256 records and all VinePPO candidates against their archive receipts. VinePPO iterations 25–150 came from checkpoint-history and iterations 175 and 200 came from the whole-run archive. PPO candidates were available locally. The diagnostics cover 7,392 module updates with zero undefined ranks. A dense reference check agreed with the Gram calculation for effective rank and scaled Frobenius norm.

The pilot launch is deferred behind the equal-H100-time and rank-1 learning-rate experiments. Slurm showed jobs 7587893, 7587894, 7587897 and 7587926 pending for priority, and the rank-1 handoff uses serial submission for its remaining seeds. Penalty calibration, actor training and Pass@1 effects remain pending.

[Per-module trajectory plot](../../artifacts/training/pace_ice/results-summary-20261206-035821_rhomath-renyi2-lora/actor-rank-and-norm.png) · [Inventories, data and reproduction commands](../../artifacts/training/pace_ice/results-summary-20261206-035821_rhomath-renyi2-lora/) · [Handoff](../workflow/tasks/agent-tasks/20261206-035647_rhomath-renyi2-lora-handoff.md)
