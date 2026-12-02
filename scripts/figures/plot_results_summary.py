"""Draw the results-summary figures from collect_results_summary.py's JSON.

    uv run --no-project --with matplotlib python \
        scripts/figures/plot_results_summary.py RESULTS.json OUT_DIR

Writes the PNGs to OUT_DIR. matplotlib is not a project dependency, hence
the uv invocation.
"""

import json
import sys
from pathlib import Path
from statistics import linear_regression, mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__:
    from .replay_ids import REPLAY_LABELS, by_id
else:
    from replay_ids import REPLAY_LABELS, by_id

COLORS = {
    "SFT": "#7f7f7f",
    "RestEM": "#8c6d31",
    "RLOO": "#6a51a3",
    "GRPO": "#1f6f8b",
    "PPO": "#d98c2b",
    "VinePPO": "#b5493a",
}
PHASES = {
    "Primary sampling": "primary_generation_seconds",
    "MC value estimation": "mc_estimation_seconds",
    "Critic values": "ppo_estimation_seconds",
    "Old log-probs": "score_cache_seconds",
    "Actor update": "actor_update_seconds",
    "Critic update": "critic_update_seconds",
    "Checkpoint": "checkpoint_seconds",
    "Validation": "validation_seconds",
}


VARIANTS = {"rank": "//", "full": ".."}


def color(arm):
    return COLORS.get(arm.split()[0], "#555555")


def label(arm):
    """Tick label: the method, with the critic rank or "full" (fine-tuning)."""
    method, *rest = arm.split()
    return f"{method}\n{rest[0]}" if rest[0:1] and rest[0][:4] in VARIANTS else method


def style(axis, ylabel=None, title=None):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#dddddd", linewidth=0.8)
    axis.set_axisbelow(True)
    if ylabel:
        axis.set_ylabel(ylabel)
    if title:
        axis.set_title(title, fontsize=11, fontweight="bold")


def interval_bars(axis, arms, key="test", offset=0.0, width=0.6, **kwargs):
    for index, (arm, runs) in enumerate(arms.items()):
        (run,) = runs
        score, low, high = run[key]
        axis.bar(index + offset, score, width, color=color(arm), **kwargs)
        axis.errorbar(
            index + offset,
            score,
            yerr=[[score - low], [high - score]],
            color="black",
            capsize=3,
            linewidth=1,
        )
        axis.text(index + offset, high + 0.3, f"{score:.1f}", ha="center", fontsize=8)
    axis.set_xticks(range(len(arms)), [label(arm) for arm in arms])


def seed_bars(axis, rho, arms):
    """Bar: mean over seeds. Dots: seeds. One seed: its 95% interval by question."""
    arms = [arm for arm in arms if arm in rho]
    for index, arm in enumerate(arms):
        runs = rho[arm]
        scores = [run["test"][0] for run in runs]
        top = max(scores)
        axis.bar(
            index,
            mean(scores),
            0.6,
            color=color(arm),
            alpha=0.35,
            hatch=VARIANTS.get(arm.partition(" ")[2][:4]),
        )
        axis.scatter([index] * len(scores), scores, color=color(arm), zorder=3)
        if len(runs) == 1:
            score, low, top = runs[0]["test"]
            axis.errorbar(
                index,
                score,
                yerr=[[score - low], [top - score]],
                color="black",
                capsize=3,
                linewidth=1,
            )
        axis.text(index, top + 0.4, f"{mean(scores):.1f}", ha="center", fontsize=8)
    axis.set_xticks(range(len(arms)), [label(arm) for arm in arms])


def test_figure(rho, out):
    figure, (short, long) = plt.subplots(
        1, 2, figsize=(12, 4.2), sharey=True, gridspec_kw={"width_ratios": [1.4, 1]}
    )
    sft = rho.get("SFT")
    arms = [
        "RestEM matched",
        "RLOO 200",
        "GRPO 200",
        "GRPO full 200",
        "PPO 200",
        "PPO rank-16 200",
        "VinePPO 200",
    ]
    long_arms = ["RLOO 650", "GRPO 650", "PPO 650", "PPO rank-16 650", "VinePPO 650"]
    seed_bars(
        short,
        rho,
        arms + [arm for arm in rho if arm not in arms + long_arms and arm != "SFT"],
    )
    style(short, "Test Pass@1 (%)", "25,600 primary samples")
    seed_bars(long, rho, long_arms)
    style(long, title="332,800 primary samples")
    for axis in (short, long):
        if sft:
            baseline = sft[0]["test"][0]
            axis.axhline(baseline, color=COLORS["SFT"], linestyle="--", linewidth=1)
            axis.set_xlim(left=-1.1)
            axis.text(-1.05, baseline + 0.3, f"SFT {baseline:.1f}", fontsize=8)
    historical = set(arms + long_arms + ["SFT"])
    if historical <= rho.keys():
        short.set_ylim(36, 62)
    figure.suptitle(
        "RhoMath 1.1B on GSM8K: validation-selected checkpoint, 16 test rounds. "
        "Dots: seeds; error bars: one seed's 95% CI"
    )
    figure.tight_layout()
    figure.savefig(out / "rhomath-gsm8k-test.png", dpi=150)


def smooth(values, window=25):
    return [
        mean(values[max(0, index - window + 1) : index + 1])
        for index in range(len(values))
    ]


def curve_figure(rho, out):
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    for arm in (arm for arm in SHORT_ARMS if arm in rho):
        curves = [{i: score for i, score, _ in run["validation"]} for run in rho[arm]]
        steps = sorted(curves[0])
        assert all(sorted(curve) == steps for curve in curves), arm
        axes[0].plot(
            steps,
            [mean(curve[step] for curve in curves) for step in steps],
            marker="o",
            markersize=3,
            color=color(arm),
            label=arm.split()[0],
        )
    style(
        axes[0],
        "Validation Pass@1 (%)",
        "200 iterations x 128 (mean over available seeds)",
    )
    for arm in (arm for arm in LONG_ARMS if arm in rho):
        for index, run in enumerate(rho[arm]):
            faint = {"alpha": 0.45, "linewidth": 1} if index else {}
            steps, scores, _ = zip(*run["validation"])
            axes[1].plot(
                steps, scores, marker="o", markersize=3, color=color(arm), **faint
            )
            axes[1].scatter(
                [run["selected"]],
                [scores[steps.index(run["selected"])]],
                s=90,
                facecolors="none",
                edgecolors=color(arm),
            )
            steps, rewards = zip(*run["reward"])
            axes[2].plot(steps, smooth(rewards), color=color(arm), **faint)
    style(axes[1], title="650 iterations x 512 (faint: seeds 43, 44; ring: selected)")
    style(axes[2], "Mean training reward", "650 x 512: reward, 25-iteration mean")
    for axis in axes:
        axis.set_xlabel("Training iteration")
    if axes[0].lines:
        axes[0].legend(frameon=False)
    figure.tight_layout()
    figure.savefig(out / "rhomath-gsm8k-curves.png", dpi=150)


def cost_figure(rho, out):
    figure, (phases, curve) = plt.subplots(1, 2, figsize=(14, 4.6))
    arms = ["RLOO 650", "GRPO 650", "VinePPO 650", "PPO rank-16 650", "PPO 650"]
    arms = [arm for arm in arms if arm in rho]
    left = [0.0] * len(arms)
    palette = plt.get_cmap("tab10")
    for index, (label, key) in enumerate(PHASES.items()):
        hours = [rho[arm][0]["phase_seconds"][key] / 3600 for arm in arms]
        phases.barh(arms, hours, left=left, color=palette(index), label=label)
        left = [a + b for a, b in zip(left, hours)]
    for row, arm in enumerate(arms):
        total = rho[arm][0]["phase_seconds"]["iteration_seconds"] / 3600
        phases.text(total + 0.2, row, f"{total:.1f} h", va="center", fontsize=8)
        _, scores, hours = zip(*rho[arm][0]["validation"])
        curve.plot(
            hours,
            scores,
            marker="o",
            markersize=3,
            color=color(arm),
            linestyle="--" if "rank" in arm else "-",
            label=arm,
        )
    phases.invert_yaxis()
    phases.set_xlim(right=30)
    phases.spines[["top", "right"]].set_visible(False)
    phases.set_xlabel("Hours in recorded training iterations (one H100)")
    phases.set_title("Where the time goes", fontsize=11, fontweight="bold")
    phases.legend(
        frameon=False,
        fontsize=8,
        ncols=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
    )
    style(curve, "Validation Pass@1 (%)", "Validation against time spent")
    curve.set_xlabel("Hours in recorded training iterations (one H100)")
    curve.legend(frameon=False, fontsize=8)
    figure.suptitle("RhoMath 1.1B on GSM8K, 650 iterations x 512, seed 42")
    figure.tight_layout()
    figure.savefig(out / "rhomath-650-cost.png", dpi=150)


def generalization_figure(rho, out):
    """Validation against training accuracy per checkpoint (the paper's Figure 5).

    Each arm's line is the least-squares fit over all its seeds' checkpoints.
    """
    figure, axis = plt.subplots(figsize=(6.8, 4.6))
    for arm in (arm for arm in LONG_ARMS if arm in rho):
        points = [
            (accuracy, {i: score for i, score, _ in run["validation"]}[i])
            for run in rho[arm]
            for i, accuracy in run.get("train_accuracy", ())
        ]
        if len({x for x, _ in points}) < 2:
            continue
        train, scores = zip(*points)
        slope, intercept = linear_regression(train, scores)
        axis.scatter(train, scores, s=12, color=color(arm), alpha=0.6)
        ends = [min(train), max(train)]
        axis.plot(
            ends,
            [intercept + slope * x for x in ends],
            color=color(arm),
            label=f"{arm.split()[0]}: slope {slope:.2f}, {len(rho[arm])} seed(s)",
        )
    if not axis.lines:
        return
    style(axis, "Validation Pass@1 (%)", "Validation against training accuracy")
    axis.set_xlabel("Training accuracy over the preceding 25 iterations (%)")
    axis.legend(frameon=False, fontsize=8)
    figure.suptitle(
        "RhoMath 1.1B on GSM8K, 650 iterations x 512, one dot per checkpoint"
    )
    figure.tight_layout()
    figure.savefig(out / "rhomath-650-generalization.png", dpi=150)


SHORT_ARMS = ("RLOO 200", "GRPO 200", "PPO 200", "VinePPO 200")
LONG_ARMS = ("RLOO 650", "GRPO 650", "PPO 650", "VinePPO 650")


CRITIC_FIGURES = {
    "rhomath-lora-critic": {
        "title": "full and LoRA critics at iteration 200 of 200 x 128",
        "critics": {
            "PPO 200": "Full FP32",
            "PPO rank-16 200": "LoRA 16",
            "PPO rank-64 200": "LoRA 64",
            "PPO rank-256 200": "LoRA 256",
        },
        "replays": {
            "full-s43-i200": ("#d98c2b", "-"),
            "rank16-s43-i200": ("#8c510a", "--"),
            "rank16-s42-i200": ("#8c510a", ":"),
            "rank64-s42-i200": ("#bf812d", ":"),
            "rank256-s42-i200": ("#dfc27d", ":"),
        },
        "limits": (40, 52),
    },
    "rhomath-lora-critic-650": {
        "title": "full and LoRA critics at iteration 650 of 650 x 512, seed 42",
        "critics": {"PPO 650": "Full FP32", "PPO rank-16 650": "LoRA 16"},
        "replays": {
            "full-s42-i650": ("#d98c2b", "-"),
            "rank16-s42-i650": ("#8c510a", "-"),
            "full-s43-i200": ("#d98c2b", ":"),
            "rank16-s42-i200": ("#8c510a", ":"),
        },
        "limits": (46, 58),
    },
}


def critic_figure(data, out, name, title, critics, replays, limits):
    """Full against LoRA critics: accuracy, time per update and value error.

    The MC lines are those of the first replay in `replays`.
    """
    rho, replay = data["rhomath-gsm8k"], data["value_replay"]
    figure, (test, seconds, error) = plt.subplots(
        1, 3, figsize=(16, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.5]}
    )
    for index, arm in enumerate(critics):
        scores = [run["test"][0] for run in rho[arm]]
        test.bar(index, mean(scores), 0.6, color=color(arm), alpha=0.35)
        test.scatter([index] * len(scores), scores, color=color(arm), zorder=3)
        test.text(
            index, max(scores) + 0.3, f"{mean(scores):.1f}", ha="center", fontsize=8
        )
        per_update = {
            key: mean(run["phase_seconds"][key] / run["iterations"] for run in rho[arm])
            for key in ("critic_update_seconds", "actor_update_seconds")
        }
        bottom = 0.0
        for key, shade in (
            ("critic_update_seconds", 1.0),
            ("actor_update_seconds", 0.4),
        ):
            seconds.bar(
                index,
                per_update[key],
                0.6,
                bottom=bottom,
                color=color(arm),
                alpha=shade,
            )
            bottom += per_update[key]
        seconds.text(
            index,
            bottom + 0.4,
            f"{per_update['critic_update_seconds']:.1f} + "
            f"{per_update['actor_update_seconds']:.1f}",
            ha="center",
            fontsize=8,
        )
    for axis in (test, seconds):
        axis.set_xticks(range(len(critics)), list(critics.values()))
    test.set_ylim(*limits)
    style(test, "Test Pass@1 (%)", "PPO test Pass@1 (dots: seeds)")
    style(seconds, "Seconds per update", "Critic update (dark) + actor update")
    for label, (shade, line) in replays.items():
        critic = replay[label]["critic"]
        depths = sorted(critic["by_depth"], key=int)
        error.plot(
            [int(depth) for depth in depths],
            [critic["by_depth"][depth]["mean_absolute_error"] for depth in depths],
            color=shade,
            linestyle=line,
            marker="o",
            markersize=3,
            label=f"{REPLAY_LABELS[label]} (EV {critic['explained_variance']:.2f})",
        )
    reference = replay[next(iter(replays))]
    for k, shade in ((1, "#f4a582"), (3, "#d6604d"), (9, "#b2182b")):
        estimate = reference[f"mc_{k}"]
        depths = sorted(estimate["by_depth"], key=int)
        error.plot(
            [int(depth) for depth in depths],
            [estimate["by_depth"][depth]["mean_absolute_error"] for depth in depths],
            color=shade,
            marker="s",
            markersize=3,
            label=f"MC, K = {k} (EV {estimate['explained_variance']:.2f})",
        )
    style(error, "Mean absolute value error", "Value error by reasoning depth")
    error.set_xlabel("Step the state precedes (last point: that step or later)")
    error.set_ylim(0, 0.6)
    error.legend(frameon=False, fontsize=7, ncols=2, loc="upper center")
    figure.suptitle(
        f"RhoMath 1.1B on GSM8K: {title}. Value error is against 256 rollouts per state"
    )
    figure.tight_layout()
    figure.savefig(out / f"{name}.png", dpi=150)


def olmo_figure(data, out):
    figure, (math, gsm) = plt.subplots(
        1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.6]}
    )
    interval_bars(math, data.get("olmo-math", {}))
    if len(data.get("olmo-math", {})) >= 4:
        math.set_ylim(60, 80)
    style(math, "Test Pass@1 (%)", "MATH, 500 questions")
    interval_bars(gsm, data.get("olmo-gsm8k", {}), offset=-0.2, width=0.38)
    interval_bars(
        gsm,
        data.get("olmo-gsm8k", {}),
        key="test_lenient",
        offset=0.2,
        width=0.38,
        alpha=0.45,
        hatch="//",
    )
    if len(data.get("olmo-gsm8k", {})) >= 4:
        gsm.set_ylim(55, 95)
    style(
        gsm, title="GSM8K, 1,319 questions (solid: official grader; hatched: lenient)"
    )
    figure.suptitle(
        "OLMo 3 7B Instruct SFT: 6,400 primary samples, seed 42, bars: 95% CI"
    )
    figure.tight_layout()
    figure.savefig(out / "olmo-test.png", dpi=150)


def main(results, out):
    data = json.loads(Path(results).read_text())
    out = Path(out)
    data["value_replay"] = by_id(data)
    rho = data.get("rhomath-gsm8k", {})
    if rho:
        test_figure(rho, out)
        curves = {
            arm: runs for arm, runs in rho.items() if all(r["validation"] for r in runs)
        }
        if curves.keys() & set(SHORT_ARMS + LONG_ARMS):
            curve_figure(curves, out)
        if curves.keys() & set(LONG_ARMS + ("PPO rank-16 650",)):
            cost_figure(curves, out)
            generalization_figure(curves, out)
    for name, spec in CRITIC_FIGURES.items():
        missing = spec["replays"].keys() - data["value_replay"].keys()
        if missing:
            labels = ", ".join(REPLAY_LABELS[key] for key in sorted(missing))
            print(f"{name}: pending replay {labels}", file=sys.stderr)
        elif spec["critics"].keys() <= rho.keys():
            critic_figure(data, out, name, **spec)
    if data.get("olmo-math") or data.get("olmo-gsm8k"):
        olmo_figure(data, out)
    plt.close("all")


if __name__ == "__main__":
    main(*sys.argv[1:])
