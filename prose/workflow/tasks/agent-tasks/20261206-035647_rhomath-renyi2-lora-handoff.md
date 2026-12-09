# Handoff — Rényi-2 regularization for rank-16 RhoMath actors

Prepared `20261206-035647` EST at checkout HEAD `6e25067`.

## Question and priority

At the same nominal actor rank, does encouraging higher realized rank change strict GSM8K Pass@1 differently for VinePPO and PPO? The five-day report priority is the equal-H100-time comparison and the rank-1 learning-rate replications. Inspect existing checkpoints while those run. Spend new GPU time on the paired actor experiment after those priorities are covered and only if the checkpoint analysis warrants it.

A nonzero rank-1 update has Rényi-2 spectral entropy zero at every magnitude. This intervention cannot directly explain the rank-1 recovery. Start at rank 16.

## Checkpoints first

Reuse the six RhoMath 1.1B–GSM8K short-budget runs for seeds 42, 43 and 44. The [K=3 handoff baseline table](20261206-033138_rhomath-vineppo-k3-tradeoff-handoff.md#baselines-to-reuse-not-retrain) identifies the VinePPO K=9 and PPO rank-16 LoRA-critic references, with run names, source pins, snapshot paths and archive receipts. Recover scheduled actor candidates at iterations 25 through 200 from verified checkpoints or checkpoint-history archives. Record missing checkpoints and verify source receipts before using restored files. Keep restores in a separate analysis tree.

For every adapted actor module and checkpoint, compute Rényi-2 effective rank, effective rank divided by 16, and the Frobenius norm of the scaled update `ΔW = (α/r)BA`. Record zero updates as undefined rank and norm zero. Plot module trajectories for both algorithms by seed, alongside their norms. Preserve module identities and show the distribution across modules. Use sustained underutilization across layers and checkpoints in either actor to decide whether to pilot. Record the criterion and result before launching. If coverage is insufficient, recover the missing evidence or report the blocker.

## Paired actor pilot

1. Start fresh from the same SFT model. Use seed 42 for each method and match its own baseline's recipe, including actor targets, alpha, optimizer, rollout budget (200 × 128), VinePPO K=9, PPO rank-16 critic and evaluation protocol. The penalty applies only to the active actor LoRA updates. Verify parity with the historical configs and check that a zero coefficient preserves the original learner behavior. Follow the existing PACE workflow for duplicate checks, quota, tracking, resume and archive verification.
2. Use the paper's negative log effective-rank penalty, averaged over the existing adapted actor modules. For `G = (BᵀB)(AAᵀ)`, the per-module contribution is `log tr(G²) − 2 log tr(G)`. Compute the traces in float32 outside mixed-precision autocast. Use the paper's documented near-zero stabilization and record its constants and activation schedule. Verify the Gram calculation and gradients against a small dense reference, including finite behavior at zero initialization and the constant penalty for nonzero rank-1 updates away from stabilization. Integrate once per optimizer step in aggregate, accounting for gradient accumulation. [Sawada and Goyal, Section 3 and Appendix E](https://arxiv.org/html/2611.17191v1#A5)
3. Calibrate on representative early actor updates with nonzero adapter weights. Compare the norm of the weighted penalty gradient with that of the baseline actor loss on the same LoRA parameters before clipping. Use a common target gradient ratio across algorithms, document the calibration data, resulting coefficients and realized ratios, and freeze the settings before the pilot. The supervised coefficient does not set the RL loss scale.
4. Compare the seed-42 trajectories at matched iterations. Check for sustained effective-rank movement relative to each baseline, healthy update norms and finite optimization metrics. Record the go/no-go criterion before reading pilot test scores. Replicate the pair on seeds 43 and 44 only if the manipulation works in the pilot and the deadline and GPU budget allow. Retain and report weak or asymmetric responses.

## Evaluation and deliverables

Use the original validation selection and frozen strict 16-round test. Report per-seed regularized minus baseline Pass@1 in percentage points for each algorithm and the paired difference between those gains (VinePPO minus PPO). Report rank and norm changes at matched iterations, checkpoint selection, H100 training time, and uncertainty across completed seed pairs. If rank rises with flat Pass@1, report the observed effect size and uncertainty as evidence that increasing utilization alone did little under this intervention. Publish the checkpoint inventory, per-module CSV and plots, configuration and run ledger, and a dated report under the existing results-summary and agent-report conventions. Record source commits, checkpoint hashes, Slurm/W&B IDs and archive receipts when applicable. Include the verified subset and exact blocker for incomplete stages.

## Lower-priority critic experiment

After the actor experiment and report priorities, consider a separate PPO run family that regularizes only the rank-16 LoRA critic, with the actor unregularized. Compare with the matched unregularized LoRA-critic baseline. Measure critic effective rank, held-out value MAE on common frozen replay prefixes with disjoint rollout references, and policy Pass@1. The existing full-critic and LoRA-critic comparison found similar policy accuracy despite different replay errors, so track both outcomes. Keep this arm outside the actor goal.

## Copyable goal

```text
/goal Execute the checkpoint audit and gated rank-16 actor experiment in prose/workflow/tasks/agent-tasks/20261206-035647_rhomath-renyi2-lora-handoff.md. Reuse the six matched RhoMath–GSM8K baselines and plot per-module Rényi-2 effective rank and update norms first. Preserve equal-H100-time and rank-1 LR priorities. If the audit warrants training and resources permit, calibrate against actor gradients and run the seed-42 actor-only pair, keeping PPO’s critic unregularized. Replicate seeds 43 and 44 only after the pilot verifies rank movement. Deliver reproducible diagnostics, paired strict Pass@1 effects and provenance, or the verified subset and exact blockers. Leave the critic-only experiment for a separate goal.
```
