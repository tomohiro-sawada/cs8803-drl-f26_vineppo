"""Collect the PPO GSM8K actor-rank sweep with question-paired intervals."""

import argparse
import json
from pathlib import Path

from scripts.diagnostics.regrade_evaluation import lenient, load, question_means
from scripts.figures.collect_results_summary import ci, extract

MODELS = {
    "rho": ("rhomath", 200, "handoff-rho-ppo-lora-critic-rank16-200-s42-30"),
    "olmo": ("olmo3-sft", 50, "handoff-olmo3-gsm8k-ppo-rank16-50-s42-30"),
}
RANKS = (4, 16, 64, 256)


def read(path):
    return json.loads(path.read_text())


def run_result(root, model_protocol, iterations, rank):
    record, scores = extract(root)
    assert record["task"] == "gsm8k" and record["seed"] == 42, root
    assert record["logged_iterations"] == record["expected_iterations"] == iterations, (
        root
    )
    if rank == "full":
        meta = read(root / "metadata.json")
        test_path = root / "exported-test/test/result.json"
    else:
        meta = read(root / "attempt-0000/metadata.json")
        test_path = Path(read(root / "test-complete.json")["result"])
    cli = meta["cli"]
    assert cli["algorithm"] == "ppo" and cli["critic_lora_rank"] == 16, root
    assert cli["model_protocol"] == model_protocol, root
    assert cli["num_samples"] == 8 and cli["prompts_per_iteration"] == 16, root
    if rank == "full":
        assert cli["finetuning"] == "full" and cli["lora_rank"] is None, root
    else:
        assert cli["finetuning"] == "lora" and cli["lora_rank"] == rank, root
        assert cli["lora_alpha"] == 2 * rank, root
    test = read(test_path)
    result = {
        "run": root.name,
        "selected": record["selection_iteration"],
        "strict": [100 * x for x in record["test_pass_at_1"]],
        "training_hours": record["phase_seconds"]["iteration_seconds"] / 3600,
        "slurm": record["slurm"],
        "wandb": record["wandb"],
        "training_backend": cli["backend"],
        "training_dtype": cli["dtype"],
        "learning_rate": cli["learning_rate"],
    }
    if model_protocol == "olmo3-sft":
        grades = question_means(load(test_path.parent), lenient)
        assert grades.keys() == scores.keys(), root
        result["lenient"] = [100 * x for x in ci(list(grades.values()))]
    return result, scores, test["protocol"], test["dataset"]


def collect(runs_dir, *, partial, full):
    data = {}
    for model, (protocol, iterations, baseline) in MODELS.items():
        control, control_scores, test_protocol, dataset = run_result(
            runs_dir / baseline, protocol, iterations, 16
        )
        rows = {}
        for rank in (*RANKS, *(("full",) if model in full else ())):
            if rank == 16:
                rows["16"] = control
                continue
            label = "full" if rank == "full" else f"r{rank}"
            name = f"vp37-{model}-ppo-actor-{label}-critic-r16-s42"
            root = runs_dir / name
            if partial and rank != "full" and not (root / "COMPLETE").is_file():
                rows[str(rank)] = {"run": name, "status": "pending"}
                continue
            row, scores, actual_protocol, actual_dataset = run_result(
                root, protocol, iterations, rank
            )
            assert actual_protocol == test_protocol and actual_dataset == dataset, root
            assert scores.keys() == control_scores.keys(), root
            row["strict_delta_vs_rank16"] = [
                100 * x for x in ci([scores[q] - control_scores[q] for q in scores])
            ]
            rows[str(rank)] = row
        data[model] = {
            "iterations": iterations,
            "samples_per_iteration": 128,
            "ranks": rows,
        }
    return data


def plot_ranks(data, output):
    import matplotlib.pyplot as plt

    figure, panels = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    names = {"rho": "RhoMath 1.1B", "olmo": "OLMo-3-7B-SFT"}
    for axis, (model, setting) in zip(panels, data.items(), strict=True):
        rows = setting["ranks"]
        ranks = [rank for rank in RANKS if "strict" in rows[str(rank)]]
        center, low, high = zip(*(rows[str(rank)]["strict"] for rank in ranks))
        axis.set_xscale("log", base=4)
        axis.set_xticks(RANKS, RANKS)
        axis.errorbar(
            ranks,
            center,
            yerr=[
                [a - b for a, b in zip(center, low)],
                [b - a for a, b in zip(center, high)],
            ],
            marker="o",
            capsize=3,
            linestyle="none",
            label="LoRA actor",
        )
        if "full" in rows:
            score, lower, upper = rows["full"]["strict"]
            axis.axhspan(lower, upper, color="0.8")
            axis.axhline(score, color="0.35", linestyle="--", label="Full actor")
            axis.legend(frameon=False, loc="best")
        axis.set_title(f"{names[model]} · {setting['iterations']} × 128")
        axis.set_xlabel("Actor LoRA rank")
        axis.set_ylabel("Held-out Pass@1 (%)")
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--partial", action="store_true", help="Include pending sweep cells."
    )
    parser.add_argument("--full", choices=MODELS, nargs="*", default=())
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    data = collect(
        args.runs_dir.resolve(strict=True), partial=args.partial, full=args.full
    )
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    if args.figure is not None:
        plot_ranks(data, args.figure)


if __name__ == "__main__":
    main()
