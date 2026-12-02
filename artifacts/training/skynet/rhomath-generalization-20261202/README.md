# RhoMath 1.1B on GSM8K

Recorded 20261202-115728 from experiment checkout `5498ed2`.

The plot adapts the RhoMath–GSM8K panel of Figure 5. It shows 26 matched checkpoints per method at seed 42, spaced every 25 iterations through iteration 650. The four arms share the 650 × 512 training budget. PPO is the full-critic arm. The star marks the shared, unadapted SFT model at iteration zero and is excluded from the curves. [VinePPO Figure 5](https://arxiv.org/pdf/2410.01679v2#page=6)

Each point shows Pass@1 on a fixed cohort of 373 training questions and the full 1,319-question test set. Both scores average 16 rounds and use the strict GSM8K grader. The solid lines use local linear smoothing (LOWESS, fraction 0.40, no robust reweighting) over each method's observed train-accuracy range. The smoothing is a display choice. The straight-line fits and common-support estimates are available in `summary.json`.

Across the full seed-42 trajectories, VinePPO's straight-line slope is 0.427. After restricting to the 58.88–73.93% train-accuracy range shared by all four methods, VinePPO's slope is 0.699. Within that range, the fitted test accuracy at 69.44% train accuracy is 52.64% for VinePPO and 51.62% for full-critic PPO. These fits are descriptive. Seed-43 and seed-44 GRPO and VinePPO results are included in the data. Question-clustered intervals in the CSV are conditional on the saved policy.

- `diagnostic-results.csv` contains all 208 verified checkpoint scores, question-clustered intervals and archived record references. Scores in the CSV are percentages. The figure uses proportions.
- `summary.json` contains lineage coverage, the SFT reference, the cross-cluster pilot, slope estimates, and the historical proxy comparison.
- `checkpoints.json` records the checkpoint, source metadata, selection and frozen-weight SHA-256 digests. `cohorts.json` freezes question IDs and hashes. `protocol.json` records decoding and scoring settings.
- Record references are relative to the experiment's archived results directory. Raw generation logs and weights remain in the experiment archive.

From the repository root:

```bash
uv run --no-project --with matplotlib==3.11.2 --with statsmodels==0.15.0 \
  python scripts/figures/plot_rhomath_figure5.py artifacts/training/skynet/rhomath-generalization-20261202
```
