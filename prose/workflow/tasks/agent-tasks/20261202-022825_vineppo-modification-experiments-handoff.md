# Handoff: Modification experiments (A1 closeout, A2 actor-rank × credit assignment, and B token-matched depth-scheduled MC)

Prepared `20261202-022825` on experiment commit `5498ed2` (`tom/work`; report checkout at `6c08f47`). This handoff defines the scientific framing, experimental designs, controls, verification gates, and deliverables for the project's "meaningful modification" workstream. No new Slurm jobs were submitted while drafting this document.

## 1. Scientific context and literature positioning

### Empirical ground truths from existing results (do not misstate)

Before launching new runs or writing analysis prose, keep three verified facts straight from the [November 30 snapshot](../../../../artifacts/training/pace_ice/results-summary-20261130/tables.md) and the report manuscript audit:

1. **All main reproduction arms—including VinePPO—already train a rank-16 all-linear LoRA actor** (`--dtype bfloat16 --finetuning lora --lora-rank 16 --lora-alpha 32 --learning-rate 1e-5`, frozen BF16 backbone). VinePPO has no critic network. Adding LoRA to VinePPO is already done; the open questions concern **actor rank sensitivity** (A2) and **MC rollout allocation** (B).
2. **The observed ~2× PPO speedup comes from the *critic*, not the actor, and Pass@1 is statistical parity.** Both `PPO` and `PPO rank-16` hold the rank-16 LoRA actor fixed and change only the critic (full FP32 critic vs. BF16 frozen backbone with rank-16 all-linear LoRA critic + scalar value head):
   - Wall-clock: `2.33–2.47 h → 1.13 h` at RhoMath 200 × 128 (`19.2–21.9 s → 6.7–6.8 s`/iter critic update; checkpointing `20.8–24.5% → 0.8–0.9%`); `26.85 h → 13.11 h` at RhoMath 650 × 512 (`98.3 s → 27.5 s`/iter critic update). Because full critic is FP32 and LoRA critic is BF16, the speedup reflects that combined implementation change.
   - Held-out strict GSM8K Pass@1: **+0.61 pp [−5.63, +6.85]** across three seeds at 200 × 128 (`47.91%` vs. `47.30%`; seed 42 `+3.28`, seed 43 `−1.71`, seed 44 `+0.27`), and **+0.64 pp [−1.08, +2.37]** on seed 42 at 650 × 512 (`54.26%` vs. `53.62%`). Claim "similar observed Pass@1 in roughly half the wall-clock time," not superior accuracy.
3. **Do not expect a ~2× wall-clock speedup from LoRA rank changes in VinePPO.** VinePPO wall-clock is MC-rollout dominated (Amdahl's Law):
   - RhoMath 200 × 128 (`1.37–1.42 h`): **46.9–48.5%** MC estimation, **26.4–27.2%** actor update.
   - RhoMath 650 × 512 (`15.11–16.33 h`): **49.2–50.4%** MC estimation, **31.7–32.8%** actor update.
   - OLMo-3 GSM8K (`3.97 h`): **73.5%** MC estimation, **14.0%** actor update.
   - OLMo-3 MATH (`44.48 h`): **93.2%** MC estimation, **1.5%** actor update.

### Literature positioning and incremental contributions

| Workstream | Closest verified precedent | What our experiment adds (and exact claim scope) |
|---|---|---|
| **A1. Full-critic PPO vs. LoRA-critic PPO vs. VinePPO** *(Lead course-project modification)* | Santacroce et al., *Efficient RLHF* (2023), trained a LoRA critic in PPO and measured runtime/memory, adapting **both** actor and critic. | Hold the actor fixed (rank-16 LoRA) and compare all three alternatives on **wall-clock, prefix-value error (vs. 256-rollout MC reference), and GSM8K Pass@1**. Addresses a sharper question directly targeting VinePPO's core thesis: *Does VinePPO retain an accuracy advantage once PPO has a cheaper critic?* At 650 × 512, LoRA-critic PPO (`13.11 h`) is already faster in total wall-clock than VinePPO (`15.11 h`), yet VinePPO still wins on Pass@1 (`56.90%` vs. `54.26%`) and reaches 71% validation faster (`10.04 h`). Note: full critic is FP32 while LoRA critic is BF16; the replay MAE gap is evidence **consistent with** a credit-assignment explanation, not causal proof that value error caused the Pass@1 gap. |
| **A2. Actor LoRA rank × credit assignment (PPO vs. VinePPO)** *(Primary new GPU experiment)* | *LoRA Without Regret* (Schulman / Thinking Machines Lab, 2025) swept rank and LR on GSM8K and MATH with a GRPO-like group baseline, finding even `r=1` can match full fine-tuning. *Learning to Reason in 13 Parameters* (Morris et al., 2026) pushed ultra-low-parameter RL further. | Tests the **interaction** between actor rank and credit-assignment mechanism: *Does moving from `r=16` down to `r=1` (and across `{1, 4, 16, 64, 256}`) change Pass@1 differently under learned-critic PPO than under unbiased step-level MC VinePPO?* Requires the **exact same rank pairs in both algorithms** plus an explicit learning-rate confound check (since fixed `lr=1e-5` with `alpha=2r` can destabilize high ranks and under-step `r=1`). |
| **B. Prespecified decreasing MC depth schedule `K(d)` at matched generated-token cost** *(Secondary / stretch algorithmic modification)* | Original VinePPO uses fixed `K` independent continuations per state. *EPIG-Tree* (2026) derives how repeated suffix rollouts reduce continuation uncertainty vs. sampling new branches. Prompt-level adaptive allocation allocates across **questions**, not reasoning-step depths. | Tests a **prespecified non-increasing depth schedule `K(d)`** against fixed-`K` VinePPO at **matched generated-token cost**—directly motivated by our own 200 × 128 value-replay data, where MC `K=1` MAE drops from **0.241** at step 0 to **0.057** at step 5 and **0.035** at step 6+ (vs. `K=9` MAE **0.086** at step 0). **Decisive control: equal realized generated MC tokens** (not equal rollout count, because early prefixes have longer remaining suffixes). |

### Live cluster state at handoff (`20261202-022825`)

- **All 8 cells of the `vp37` PPO actor-rank sweep (`r ∈ {4, 16, 64, 256}` on RhoMath and OLMo GSM8K) are complete** and collected in `/storage/ice1/2/9/tsawada7/cs8803-drl-f26_vineppo/figure-drafts/ppo-actor-ranks-vp37.json` (batch collector job `7446638` finished cleanly on Dec 2):
  - RhoMath 200 × 128 (seed 42, rank-16 critic): `r=4` **46.43%** (`−2.42 pp`), `r=16` **48.85%** (ref), `r=64` **46.61%** (`−2.24 pp`), `r=256` **37.86%** (`−10.99 pp`, selected iter 100).
  - OLMo-3 GSM8K 50 × 128 (seed 42, rank-16 critic): `r=4` **86.95%** strict (`−1.88 pp [−2.61, −1.16]`, **89.96%** lenient, selected iter 40, job `7446424`), `r=16` **88.83%** strict / **90.01%** lenient (ref), `r=64` **88.83%** strict / **90.03%** lenient (`+0.00 pp`), `r=256` **86.82%** strict / **88.66%** lenient (`−2.00 pp`, selected iter 10). Notice that OLMo `r=4`'s strict gap (`−1.88 pp`) virtually disappears under lenient grading (`−0.05 pp`), pointing to format sensitivity rather than reasoning collapse.
- **Three `vp37` jobs remain queued in `squeue`:**
  - `7446497` (`Priority`): full-critic 650 × 512 value replay + archive (restore `7446496` already completed). **Do not cancel this job**—it directly closes out A1's 650 × 512 critic-replay comparison.
  - `7446498` (`Priority`) and `7446499` (`Dependency`): RhoMath full-actor PPO smoke and 200-iter control. Leave intact unless scratch/quota requires explicit prioritization (and verify status with `squeue`/`sacct` before acting).

---

## 2. Execution plan and strict priority order

Execute in order: **Phase 0 → Phase 1 (A2) → Phase 2 (B)**. Do not let Phase 2 delay Phase 1 results or report-ready summaries.

### Phase 0: Inventory and A1 closeout (non-blocking)

1. Check `squeue -u tsawada7`, `sacct`, `pace-quota`, and `git status` on `tom/work`. Note that uncommitted `vp37` Slurm logs (`7446424`, `7446638`) exist in the checkout; leave unrelated logs clean and stage only intended files.
2. Verify all 8 `vp37` PPO actor-rank runs have `COMPLETE`, `ARCHIVE_VERIFIED`, and validated 16-round test receipts, and export an updated complete `ppo-actor-ranks` CSV/JSON/summary (including the newly finished OLMo `r=4` cell and its lenient comparison).
3. Monitor `7446497` (650 × 512 full-critic replay). Once it finishes and verifies, assemble the complete **A1 comparison** across both budgets (200 × 128 and 650 × 512): full-critic PPO vs. LoRA-16-critic PPO vs. VinePPO on wall-clock, stage timing, replay MAE/EV, and strict Pass@1 with paired CIs.

### Phase 1 (Primary new GPU work): Experiment A2 — Actor LoRA rank × credit assignment

#### Step 1a: Core `r=1` vs. `r=16` interaction pair on RhoMath 1.1B GSM8K (200 × 128, seed 42)

Run these **first** so the decisive `r=16 → r=1` interaction between PPO and VinePPO is secured immediately.

| Algorithm | Actor rank | `lora-alpha` | Critic / MC | Reference or new run | Est. H100 time |
|---|---:|---:|---|---|---:|
| PPO | 16 | 32 | `--critic-lora-rank 16` | Existing: `handoff-rho-ppo-lora-critic-rank16-200-s42-30` (48.85%) | Done |
| VinePPO | 16 | 32 | `--mc-num-samples 9` | Existing: `handoff-rho-vineppo-200-s42-03` (51.11%) | Done |
| **PPO** | **1** | **2** | `--critic-lora-rank 16` | **New:** `vp38-rho-ppo-actor-r1-critic-r16-s42` | ~1.15 h |
| **VinePPO** | **1** | **2** | `--mc-num-samples 9` | **New:** `vp38-rho-vineppo-actor-r1-s42` | ~1.40 h |

- **Recipe fidelity:** Copy the exact seed-42 RhoMath 200 × 128 recipes from the two rank-16 references' `chain-plan.json` (`--task gsm8k --model-protocol rhomath --dtype bfloat16 --finetuning lora --learning-rate 0.00001 --lr-schedule constant --kl-coef 0.0001 --prompts-per-iteration 16 --num-samples 8 --update-epochs 2 --minibatch-size 32 --microbatch-size 4 --num-iterations 200 --checkpoint-every 25 --validation-rounds 4 --eval-seed 42 --backend vllm --num-workers 1 --worker-placement colocated`, H100, frozen 16-round test). Change **only** `--lora-rank`, `--lora-alpha`, `--output`, and `--wandb-name`/`--wandb-group`.
- **Rank-1 preflight gate (required before production):** `vllm/config/lora.py` natively lists capacity `1` (`1, 8, 16, 32, 64, 128, 256, 320, 512`), so `experiments/training/launch.sh` already passes `--max-lora-rank 1` verbatim. Still, run one 2-iteration smoke for `r=1` verifying PEFT adapter creation, actual logged adapter rank `1`, vLLM adapter load/sync, training step, checkpoint reload, and 16-round test evaluation. Fail loudly on any mismatch—do not add fallback rank remapping unless vLLM genuinely rejects rank 1.

#### Step 1b: Complete the 2 × 5 seed-42 RhoMath matrix (`r ∈ {1, 4, 16, 64, 256}`)

PPO already covers `{4, 16, 64, 256}` (plus `r=1` from Step 1a). Launch the three remaining VinePPO cells on RhoMath 200 × 128, seed 42 (`alpha = 2r`, `lr = 1e-5`, `--mc-num-samples 9`):

- `vp38-rho-vineppo-actor-r4-s42` (`--lora-rank 4 --lora-alpha 8`; `launch.sh` already maps rank 4 → worker capacity 8) — ~1.4 h H100.
- `vp38-rho-vineppo-actor-r64-s42` (`--lora-rank 64 --lora-alpha 128`) — ~1.4 h H100.
- `vp38-rho-vineppo-actor-r256-s42` (`--lora-rank 256 --lora-alpha 512`) — ~1.6 h H100.

#### Step 1c: Confound controls and 3-seed interaction upgrade (high scientific value)

1. **Learning-rate confound check (critical for interpreting `r=256` and `r=1`):**
   - Holding `alpha/r = 2` and `lr = 1e-5` fixed across a 256× rank span can confound rank capacity with optimization stability (cf. *LoRA Without Regret*): PPO `r=256` collapsed to 37.86% with validation peaking early at iter 100.
   - Run **PPO `r=256` at `lr = 2e-6`** (`vp38-rho-ppo-actor-r256-lr2e6-critic-r16-s42`, seed 42, ~1.3 h H100) to test whether the `r=256` drop is an LR/scaling instability rather than overfitting noise. If VinePPO `r=256` also drops >2 pp below `r=16`, run the matching **VinePPO `r=256` at `lr = 2e-6`** (~1.6 h H100).
   - Similarly, if either algorithm's `r=1` run underperforms `r=16` by >1.5 pp at `lr = 1e-5`, test **`r=1` at `lr = 3e-5`** on both PPO and VinePPO (seed 42, ~2.6 h H100 combined) so low-rank capacity isn't confounded with under-stepping.
   - **Reporting rule:** Always keep fixed-LR (`1e-5`) and LR-controlled rows in separate, explicitly labeled blocks.
2. **Three-seed replication of the core `r=1` interaction (seeds 43 and 44):**
   - On RhoMath 200 × 128, `r=16` already has **three completed seeds** for both PPO (`48.85, 46.82, 48.06%`) and VinePPO (`51.11, 51.40, 52.67%`). Because PPO `r=16` varies by 2.03 pp across seeds 42–43, single-seed question-clustered CIs cannot establish an algorithm × rank interaction.
   - Run **seeds 43 and 44** for `PPO actor r=1 (critic r=16)` and `VinePPO actor r=1` (~5.1 h H100 total). Compute the three-seed paired difference-in-differences:
     $$\Delta_{\text{int}}^{(s)} = \big(\text{VinePPO}_{r=1}^{(s)} - \text{VinePPO}_{r=16}^{(s)}\big) - \big(\text{PPO}_{r=1}^{(s)} - \text{PPO}_{r=16}^{(s)}\big)$$
     and report both per-seed question-paired intervals and the 3-seed $t$-interval.

#### Step 1d (Optional, only if H200 quota and time remain after Steps 1a–1c): OLMo-3 GSM8K minimal `r=1` pair

- Run matched `r=1` (`alpha=2`) on OLMo-3-7B-Instruct-SFT GSM8K (50 × 128, seed 42, H200) for PPO (`--critic-lora-rank 16`, ~1.7 h) and VinePPO (`--mc-num-samples 9`, ~4.0 h), compared against existing `r=16` references (`88.83%` strict / `90.01%` lenient PPO; `89.18%` strict / `90.08%` lenient VinePPO). Always report both strict and lenient Pass@1.
- **Explicitly out of scope:** Do **not** run OLMo-3 MATH rank ablations (~44.5 h/run, 93.2% MC estimation).

---

### Phase 2 (Secondary / stretch algorithmic modification, gated on Phase 1): Experiment B — Prespecified depth schedule `K(d)` at matched generated-token cost

Only start training in Phase 2 after Phase 1 Steps 1a–1b are launched and healthy. **Step 2a is CPU/offline and can be done anytime.**

#### Step 2a: Offline token-and-MAE calibration from existing 256-rollout replays (zero GPU cost)

- Write a compact, reproducible diagnostic script (e.g., `scripts/diagnostics/calibrate_depth_mc_schedule.py`) operating on the archived 256-continuation replays (`value-replay-rho-ppo-*-i200-30`, or a 2-iteration RhoMath VinePPO prefix audit if exact VinePPO prefix lengths differ).
- Measure at every step depth $d \in \{0, 1, 2, 3, 4, 5, 6+\}$:
  1. Distinct prefix count $n(d)$,
  2. Empirical mean MC continuation length $\bar{L}(d)$ (tokens generated per continuation),
  3. Exact disjoint-reference MC value MAE as a function of $K \in \{1, \dots, 16\}$.
- **Calibration constraint (decisive control):** Early prefixes have longer suffixes ($\bar{L}(0) > \bar{L}(5)$), so reallocating rollouts from deep to shallow steps increases total generated tokens if $\sum_d K(d)$ is held constant. Instead, select **one prespecified non-increasing schedule $K(d)$** and **one matched fixed-$K_{\text{ref}}$ baseline** such that expected MC generated tokens match within **±10%**:
  $$\sum_d n(d)\, K(d)\, \bar{L}(d) \;\approx\; K_{\text{ref}} \sum_d n(d)\, \bar{L}(d).$$
  - Example design space to evaluate offline: targeting $K_{\text{ref}} = 5$ (e.g., $K(0)=7, K(1)=6, K(2)=4, K(3)=3, K(4)=2, K(\ge 5)=1$, adjusted using measured $\bar{L}(d)$) OR targeting $K_{\text{ref}} = 9$ (front-loaded $K(0) > 9$, decaying to $1\text{–}2$ for $d \ge 5$, which lets us reuse existing `handoff-rho-vineppo-200-s42-03` directly as the $K_{\text{ref}}=9$ arm!). Choose the target ($K_{\text{ref}}=9$ preferred if front-loading stays within vLLM memory/latency limits, otherwise $K_{\text{ref}}=5$) strictly based on the offline calibration curve **before** launching training, and freeze the schedule in a manifest.
- Verify offline that the chosen $K(d)$ achieves lower prefix-weighted (and step-weighted) MC value MAE than fixed $K_{\text{ref}}$ at equal expected MC tokens. If offline calibration shows **no** MAE improvement per token (because $\bar{L}(0)$ is so much larger than $\bar{L}(d \ge 4)$ that front-loading buys less variance reduction per token), **report that negative offline finding honestly and do not waste GPU hours training an unmotivated schedule.**

#### Step 2b: Minimal, assert-heavy implementation in `src/algorithms/vineppo.py`

Follow `AGENTS.md` (minimal lines of code, zero silent fallbacks, strict asserts) and preserve `AGENT INSTRUCTIONS` in `src/algorithms/vineppo.py`:

- Add an explicit CLI option such as `--mc-depth-schedule` (comma-separated positive integers `k0,k1,...,kM`, where depths $d \ge M$ use `kM`; mutually exclusive with non-default `--mc-num-samples`, validated strictly on parse with `ValueError`/asserts).
- Preserve `MC_PREFIX_POLICY` ("distinct token prefix sampled once"). Each prefix's depth $d$ is its index in `step_boundaries[:-1]` (`0` for the bare prompt, `1` after step 1, etc.). When deduplicating identical token prefixes across episodes in a batch, **assert** that every occurrence of an identical prefix maps to the same scheduled $k(d)$ (fail loudly if not—never silently pick one!).
- Extend `estimate_vineppo_batch` and `generate_each` (in `src/core/inference.py` and `src/core/vllm_inference.py`) cleanly so distinct prefixes can request per-prefix `num_samples` while keeping all iteration MC requests in flight concurrently on vLLM and reducing in deterministic submission order.
- Add focused unit tests in `tests/` verifying:
  - strict schedule parsing and non-positive/empty rejection,
  - bit-for-bit equivalence when `K(d) == K` constant vs. scalar `--mc-num-samples K`,
  - prefix deduplication and depth-consistency assertion,
  - accurate MC token accounting per depth and overall.

#### Step 2c: Matched-token training comparison (RhoMath 1.1B GSM8K, 200 × 128, seed 42)

- Run the prespecified $K(d)$ schedule on RhoMath 200 × 128 (seed 42, rank-16 LoRA actor, matched to `handoff-rho-vineppo-200-s42-03`).
- Ensure a matched fixed-$K_{\text{ref}}$ arm exists on the exact same seed and budget (reuse `handoff-rho-vineppo-200-s42-03` if $K_{\text{ref}}=9$; run fixed $K_{\text{ref}}$ if $K_{\text{ref}} \neq 9$), plus one lower fixed-$K$ anchor (e.g., $K=3$, ~0.95 h H100) so results can be interpreted on the **(realized total MC tokens, Pass@1)** Pareto frontier.
- **Transparency gate:** Because policy response length evolves during RL training, realized total MC tokens can drift from offline calibration. Record exact realized `Primary tokens`, `MC tokens`, `MC estimation %`, wall-clock hours, validation trajectory, and 16-round strict test Pass@1. If realized MC tokens diverge >15% from $K_{\text{ref}}$, analyze and plot Pass@1 vs. realized MC tokens explicitly—never claim token-matched superiority if the schedule spent materially more tokens.

---

## 3. Infrastructure, storage, and verification contract

- **Canonical paths (PACE-ICE):**
  - `S=/storage/ice1/2/9/tsawada7/cs8803-drl-f26_vineppo`, `T=$S/training/pace_ice`.
  - RhoMath SFT: `$S/cache/models/rho-1b-sft-GSM8K` (`realtreetune/rho-1b-sft-GSM8K`, commit `b28fda3216f8178c1f37c3c764196e3ca2439a30`).
  - OLMo SFT: `$S/cache/math/models/Olmo-3-7B-Instruct-SFT-e1452fc` (`allenai/Olmo-3-7B-Instruct-SFT`, commit `e1452fc572d51966ff4aaeb25118b891eb93e549`).
  - GSM8K dataset: `$S/cache/datasets/gsm8k`.
  - Bucket: `hf://buckets/tsawada/cs8803-drl-f26_vineppo/` (nondeleting operations only).
- **Launcher and quota hygiene:**
  - Run from a clean detached worktree pinned to the exact commit under `$S/worktrees/`, with the established PACE environment (`PYTHON`, `VLLM_PYTHON`, `TRAINING_CACHE`, `PACE_CHAIN_LOG_DIR`, `WANDB_BASE_URL=https://api.forge.coreweave.com`, `ARCHIVE_STAGE_ROOT`, W&B online, entity `tsawada`).
  - Prefer `experiments/training/pace_ice/train_node_local_lora.slurm` (hardened at `9195074` for durable staging and archive-only retry) to protect the 300 GB scratch quota. Check `pace-quota` before launching each wave.
  - Use clear, unique run names (`vp38-*`) that encode algorithm, actor rank, critic/MC setting, LR if non-default, and seed.
- **Archive and verification acceptance (per run):**
  - `COMPLETE` present, frozen 16-round test validated against selection hash, `ARCHIVE_VERIFIED` written after byte-level bucket verification (with linked frozen base where identical), and W&B run URL logged.
  - Never modify historical run directories, historical snapshots (`artifacts/training/pace_ice/results-summary-20261130/`), or the report manuscript `iclr2025_conference.tex`.
- **Code & test hygiene (if Phase 2 modifies `src/`):**
  - Run focused new unit tests, the full CPU pytest suite, shell syntax checks (`bash -n`) for any touched launcher, and `git diff --check`. Commit scoped changes cleanly on `tom/work` (no merge to `main`).

---

## 4. Required analyses and deliverables

Deliver machine-readable artifacts (JSON/CSV under a new dated summary directory), clean publication-ready plots, and a dated report-ready summary under `prose/agent-reports/<timestamp>_modification-experiments-summary.md` (with `bash.timestamp` and `git rev-parse --short HEAD` for traceability):

1. **A1 closeout table & narrative:** Full-critic PPO vs. LoRA-16-critic PPO vs. VinePPO across both 200 × 128 (3 seeds) and 650 × 512 (seed 42), reporting wall-clock, critic/MC time split, replay MAE & EV (including 650 × 512 full-critic replay once `7446497` finishes), strict Pass@1, and paired CIs—with explicit FP32/BF16 and correlational caveats.
2. **A2 interaction table & figure:**
   - Full 2 × 5 RhoMath 200 × 128 table (PPO vs. VinePPO across `r ∈ {1, 4, 16, 64, 256}` at fixed `lr=1e-5, alpha=2r`) showing selected iteration, wall-clock hours, strict Pass@1 [95% question-clustered CI], paired delta vs. `r=16`, and VinePPO-minus-PPO gap at each rank.
   - Dedicated **algorithm × rank interaction** summary (`r=1` vs. `r=16`, 3-seed paired difference-in-differences with $t$-interval once seeds 43–44 complete).
   - Separate, clearly labeled **LR-confound control** rows (`r=256` at `lr=2e-6`; `r=1` at `lr=3e-5` if triggered).
   - Updated complete 4-rank OLMo-3 PPO table (including the completed `r=4` strict and lenient rows, plus optional OLMo `r=1` pair if run).
3. **B offline calibration & online Pareto results (if Phase 2 runs):**
   - Per-depth prefix count $n(d)$, mean suffix length $\bar{L}(d)$, and offline MAE vs. expected MC tokens for $K(d)$ vs. fixed $K$.
   - Online RhoMath 200 × 128 comparison of $K(d)$ vs. fixed-$K$ VinePPO showing realized `MC tokens`, `Primary tokens`, wall-clock hours, validation curves, and 16-round strict Pass@1 with paired CIs.
4. **Closeout ledger:** Every Slurm job ID, commit hash, W&B URL, bucket verification receipt, exact pending/skipped items with concrete reasons, and links to all generated data/figures/prose.

---

## 5. Copyable goal

Run the following from the `cs8803-drl-f26_vineppo` checkout on `tom/work`:

```text
/goal Execute prose/workflow/tasks/agent-tasks/20261202-022825_vineppo-modification-experiments-handoff.md on tom/work in strict priority order (Phase 0 -> Phase 1 A2 -> Phase 2 B). First inspect squeue, sacct, pace-quota, and the completed vp37 PPO actor-rank artifacts without cancelling queued job 7446497 (full-critic 650 replay), and export the complete 8-cell PPO actor-rank summary including OLMo rank 4. Next execute Phase 1 (A2) on RhoMath 1.1B GSM8K (200x128): run a rank-1 vLLM preflight smoke, launch the matched seed-42 r=1 pair (PPO rank-16 critic and VinePPO, lora-alpha=2), complete VinePPO ranks 4/64/256 (alpha=2r, lr=1e-5) for the full 2x5 matrix, run the r=256 lr=2e-6 confound control (and r=1 lr=3e-5 if triggered), and replicate the r=1 pair on seeds 43 and 44 to estimate the 3-seed algorithm-by-rank difference-in-differences. Use train_node_local_lora.slurm from a clean detached worktree, keep W&B online, and byte-verify every bucket archive. After Phase 1 is secured, run Phase 2 Step 2a (zero-GPU offline calibration of depth-scheduled K(d) vs fixed K at equal expected MC tokens from the 256-rollout replays); proceed to minimal assert-checked implementation in src/algorithms/vineppo.py and matched-token RhoMath 200x128 training only if offline calibration shows a genuine MAE-per-token gain and quota/time permit. Skip OLMo MATH entirely. Preserve all historical runs, snapshots, and nondeleting bucket rules; do not edit the report manuscript. Deliver machine-readable results, plots, and a dated prose/agent-reports summary with timestamps, commit hashes, Slurm/W&B/archive provenance, and explicit caveats for A1, A2, and B.
```
