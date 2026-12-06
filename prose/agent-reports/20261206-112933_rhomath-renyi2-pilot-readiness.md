# RhoMath Rényi-2 actor pilot readiness

Updated `20261206-112933` EST at checkout HEAD `6e25067`. The learner changes are in the working tree.

The [checkpoint audit](20261206-040759_rhomath-renyi2-lora-audit.md) met the diagnostic threshold. Slurm showed the seed-43 equal-H100 PPO job 7587893 running, the seed-44 job 7587894 and rank-1 replication job 7587897 pending for priority, and the equal-time diagnostic job 7587926 complete. The pilot stays behind completion of the two report priorities. No calibration or pilot allocation was submitted.

## Calibration and decision rule

The actor flag `--renyi2-coef` enables diagnostics from iteration 2. At zero it measures gradients without adding them, and when omitted it preserves the original path and checkpoint configuration. An enabled actor adds the mean negative log rank gradient once per logical optimizer step, after actor gradient accumulation and before clipping. The float32 log arguments use a floor of `1e-12`. The critic does not consume the flag.

Once the report priorities clear, run one fresh seed-42 calibration per algorithm for five iterations, with `--renyi2-coef 0`, preserving the historical constant LR, per-iteration rollout and minibatch settings. Disable automatic evaluation for calibration. For iterations 2–5, calculate the median of the four ratios of mean unweighted penalty gradient norm to mean actor gradient norm using the `renyi2_grad_norm` and `renyi2_actor_grad_norm` metrics. Require finite positive norms and set each fixed coefficient to `0.10 / median ratio`. Start each full pilot afresh from the SFT model. Check the weighted gradient and actor norm readbacks during pilot training.

For the replication decision, require the median module effective rank to improve by at least one rank unit against the matched baseline in each method at three of the last four scheduled checkpoints. Require finite metrics and examine the update-norm trajectories for collapse or divergence. Use rank and optimization metrics for this decision before reading strict test scores.

## Historical source parity

The actor change applies to both historical pins. From the current working tree, export the five-file core diff below and apply it inside separate detached pilot worktrees at VinePPO `1c7ea5d` and PPO `95de38c`. A patch check succeeded against both pins. On each pin add `--renyi2-coef` to the launcher allowlist alongside `--kl-coef` and record the resulting source patch and hash in the run ledger. The working tree has concurrent launcher edits for other experiments, so export only the specified core files.

```bash
git diff -U1 -- src/algorithms/actor.py src/core/lora.py src/runtime/config.py \
  src/runtime/train.py experiments/training/run.py > /tmp/rhomath-renyi2-core.patch
# In each separate pilot worktree:
git apply --check /tmp/rhomath-renyi2-core.patch
git apply /tmp/rhomath-renyi2-core.patch
sed -i 's/|--kl-coef|/|--kl-coef|--renyi2-coef|/' experiments/training/launch.sh
```
