"""Plot every module trajectory, with the across-module median in black."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).parent
fig, axes = plt.subplots(4, 3, sharex=True, figsize=(12, 11), layout="constrained")
for index, algorithm in enumerate(("vineppo", "ppo")):
    groups = defaultdict(lambda: defaultdict(list))
    with (out / f"modules-{algorithm}.csv").open() as stream:
        for row in csv.DictReader(stream):
            groups[int(row["seed"])][row["module"]].append(row)
    for column, seed in enumerate((42, 43, 44)):
        axes[2 * index, column].set_title(f"{algorithm} · seed {seed}")
        for offset, (field, label) in enumerate((
            ("effective_rank", "Rényi-2 effective rank"), ("frobenius_norm", "Update Frobenius norm"),
        )):
            ax = axes[2 * index + offset, column]
            by_step = defaultdict(list)
            for trajectory in groups[seed].values():
                steps = [int(row["iteration"]) for row in trajectory]
                values = [float(row[field]) if row[field] else float("nan") for row in trajectory]
                ax.plot(steps, values, color="#2166ac", alpha=0.18, linewidth=0.7)
                for step, value in zip(steps, values, strict=True):
                    if value == value:
                        by_step[step].append(value)
            steps = sorted(by_step)
            ax.plot(steps, [median(by_step[s]) for s in steps], color="black", linewidth=1.6)
            if field == "effective_rank":
                ax.axhline(8, color="#a63603", linestyle="--", linewidth=0.9)
                ax.set_ylim(0, 16.2)
            if column == 0:
                ax.set_ylabel(label)
            if index == 1 and offset == 1:
                ax.set_xlabel("Training iteration")
fig.savefig(out / "actor-rank-and-norm.png", dpi=180)
