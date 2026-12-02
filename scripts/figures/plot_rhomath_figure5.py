"""Render the matched seed-42 RhoMath panel using the archived diagnostic scores."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from statsmodels.nonparametric.smoothers_lowess import lowess

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = {
    "vineppo": ("VinePPO", "#652c7f"),
    "ppo": ("PPO", "#df9a12"),
    "rloo": ("RLOO", "#3ea9c1"),
    "grpo": ("GRPO", "#27966d"),
}
ITERATIONS = set(range(25, 651, 25))


def render(directory: Path) -> None:
    with (directory / "diagnostic-results.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["seed"]) == 42]
    assert len(rows) == len(METHODS) * len(ITERATIONS)
    baseline = json.loads((directory / "summary.json").read_text())["baseline"]

    with plt.rc_context({"font.size": 10, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(5.9, 4.35), layout="constrained")
        handles = []
        for method, (label, color) in METHODS.items():
            points = [row for row in rows if row["arm"] == method]
            assert len(points) == len(ITERATIONS)
            assert {int(row["iteration"]) for row in points} == ITERATIONS
            train, test = (
                np.array(
                    [(float(row["train"]), float(row["test"])) for row in points]
                ).T
                / 100
            )
            curve = lowess(test, train, frac=0.4, it=0)
            ax.scatter(train, test, s=16, color=color, alpha=0.32, linewidths=0)
            ax.plot(*curve.T, color=color, linewidth=2.1)
            handles.append(Line2D([], [], color=color, lw=2.1, label=label))

        handles.append(
            ax.scatter(
                baseline["train"] / 100,
                baseline["test"] / 100,
                marker="*",
                s=78,
                color="#3d4248",
                label="SFT",
                zorder=4,
            )
        )
        ax.set(
            title="RhoMath 1.1B · GSM8K",
            xlabel="Fixed-train Pass@1",
            ylabel="Test Pass@1",
        )
        ax.xaxis.set_major_locator(MultipleLocator(0.05))
        ax.yaxis.set_major_locator(MultipleLocator(0.025))
        ax.grid(color="#dadadd", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.margins(x=0.065, y=0.065)
        fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
        for ext in ("pdf", "png"):
            fig.savefig(directory / f"rhomath-gsm8k-figure5.{ext}", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)
