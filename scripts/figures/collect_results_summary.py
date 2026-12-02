"""Collect the numbers behind the results-summary figures into one JSON file.

    python -m scripts.figures.collect_results_summary RUNS_DIR OUT.json

RUNS_DIR is .../training/pace_ice. Each run is read through the script that
produced the 2026-11-22 report tables, so the figures and those tables share
one source: the frozen 16-round test, the validation manifest and the training
metrics. Test scores are unrounded points with intervals clustered by question. "Lenient"
is the GSM8K reading defined in scripts/diagnostics/regrade_evaluation.py.
A validation point's hours sum iteration_seconds over the logged iterations up
to it, so they include sampling, updates, checkpoints and earlier validations.
Its training accuracy is the mean stopped_correctness_mean of the iterations
since the previous validation point: correctness of the stopped training
responses, sampled at temperature 1 on training questions.

Besides the runs, the file holds: "paired", same-seed differences between
arms of one budget and against SFT, in points over the test questions;
"value_replay", value_estimate_analysis.py's summary of each replay; and
"sft_validation_protocol", the unadapted models scored with the validation
protocol on the validation split and on 373 random training questions.
"""

import argparse
import json
import runpy
from itertools import pairwise
from pathlib import Path

from scripts.diagnostics.regrade_evaluation import lenient, load, question_means
from scripts.diagnostics.value_estimate_analysis import summarize
from scripts.figures.replay_ids import REPLAY_LABELS

ANALYSIS = "experiments/training/pace_ice/handoff_20261120/vp-training-analysis.py"
analysis = runpy.run_path(str(Path(__file__).resolve().parents[2] / ANALYSIS))
extract, ci = analysis["extract"], analysis["ci"]


RUNS = {
    "rhomath-gsm8k": {
        "SFT": ["sft-baseline-test-rhomath-gsm8k-vllm-h100-01"],
        "RestEM matched": ["handoff-rho-restem-match-s42-03"],
        "RLOO 200": [f"handoff-rho-rloo-200-s{seed}-03" for seed in (42, 43, 44)],
        "GRPO 200": [f"handoff-rho-grpo-200-s{seed}-03" for seed in (42, 43, 44)],
        "GRPO full 200": [
            f"handoff-rho-grpo-full-200-s{seed}-40" for seed in (42, 43, 44)
        ],
        "PPO 200": [
            "handoff-rho-ppo-200-s42-03",
            "handoff-rho-ppo-200-s43-07",
            "handoff-rho-ppo-200-s44-07",
        ],
        "PPO rank-16 200": [
            f"handoff-rho-ppo-lora-critic-rank16-200-s{seed}-30"
            for seed in (42, 43, 44)
        ],
        "PPO rank-64 200": ["handoff-rho-ppo-lora-critic-rank64-200-s42-30"],
        "PPO rank-256 200": ["handoff-rho-ppo-lora-critic-rank256-200-s42-30"],
        "VinePPO 200": [f"handoff-rho-vineppo-200-s{seed}-03" for seed in (42, 43, 44)],
        "RLOO 650": ["handoff-rho-rloo-650-s42-07"],
        "GRPO 650": [
            "handoff-rho-grpo-650-s42-07",
            "handoff-rho-grpo-650-s43-30",
            "handoff-rho-grpo-650-s44-30",
        ],
        "PPO 650": ["handoff-rho-ppo-650-s42-07"],
        "PPO rank-16 650": ["handoff-rho-ppo-lora-critic-rank16-650-s42-30"],
        "VinePPO 650": [
            "handoff-rho-vineppo-650-s42-11",
            "handoff-rho-vineppo-650-s43-30",
            "handoff-rho-vineppo-650-s44-30",
        ],
    },
    "olmo-math": {
        "SFT": ["handoff-olmo3-math-sft-04"],
        "RestEM matched": ["handoff-olmo3-math-restem-match-s42-20"],
        "RLOO 50": ["handoff-olmo3-math-rloo-50-s42-20"],
        "GRPO 50": ["handoff-olmo3-math-grpo-50-s42-10"],
        "PPO rank-16 50": ["handoff-olmo3-math-ppo-rank16-50-s42-30"],
        "VinePPO 50": ["handoff-olmo3-math-vineppo-50-s42-30"],
    },
    "olmo-gsm8k": {
        "SFT": ["handoff-olmo3-gsm8k-sft-10"],
        "RestEM matched": ["handoff-olmo3-gsm8k-restem-match-s42-20"],
        "RLOO 50": ["handoff-olmo3-gsm8k-rloo-50-s42-20"],
        "GRPO 50": ["handoff-olmo3-gsm8k-grpo-50-s42-10"],
        "PPO rank-16 50": ["handoff-olmo3-gsm8k-ppo-rank16-50-s42-30"],
        "VinePPO 50": ["handoff-olmo3-gsm8k-vineppo-50-s42-30"],
    },
}
SFT_CHECK = {"RhoMath": "rho", "OLMo 3": "olmo3"}


def logged(runs_dir, lineage):
    """Metric rows by iteration over a resume chain; a later attempt wins."""
    rows = {}
    for name in lineage:
        root = runs_dir / name
        for path in sorted(root.glob("attempt-*/metrics.jsonl")) + [
            *root.glob("metrics.jsonl")
        ]:
            for line in path.open():
                row = json.loads(line)
                rows[row["iteration"]] = row
    return rows


def describe(root, task, name, *, explicit=False):
    run, scores = extract(root)
    assert run["task"] == task.rsplit("-", 1)[1], root
    rows = logged(root.parent, run["lineage"])
    seed = run["seed"]
    if explicit:
        protocol = run["test_protocol"]
        expected_model = "rhomath" if task.startswith("rhomath-") else "olmo3-sft"
        assert (
            protocol["rounds"] == 16
            and protocol.get("model_protocol", "rhomath") == expected_model
        ), root
        assert run["test_dataset"]["rows"] == len(scores), root
        seed = run["training_seed"]
        if seed is None:
            assert not rows, f"Missing training seed: {root}"
            seed = protocol["seed"]
    assert len(rows) == run["logged_iterations"], name

    def hours(iteration):
        seconds = (r["iteration_seconds"] for i, r in rows.items() if i <= iteration)
        return round(sum(seconds) / 3600, 3)

    def train_accuracy(start, stop):
        scores = [
            r["stopped_correctness_mean"] for i, r in rows.items() if start < i <= stop
        ]
        return round(100 * sum(scores) / len(scores), 2)

    points = [i for i, _ in run["validation"]]
    record = {
        "run": name,
        "seed": seed,
        "test_protocol": run["test_protocol"],
        "test_dataset": run["test_dataset"],
        "iterations": run["logged_iterations"],
        "health": run["training_health_mean"],
        "health_tail": run["training_health_tail_mean"],
        "selected": run["selection_iteration"],
        "test": [100 * x for x in run["test_pass_at_1"]],
        "validation": [[i, round(100 * a, 2), hours(i)] for i, a in run["validation"]],
        "primary_tokens": run["primary_tokens"],
        "mc_tokens": run["mc_tokens"],
        "phase_seconds": run["phase_seconds"],
        "wandb": run["wandb"],
        "reward": [[i, rows[i]["reward_mean"]] for i in sorted(rows)],
        "train_accuracy": [
            [stop, train_accuracy(start, stop)] for start, stop in pairwise(points)
        ],
    }
    if task == "olmo-gsm8k":
        grades = question_means(load(run["test_records_directory"]), lenient)
        assert grades.keys() == scores.keys(), name
        record["test_lenient"] = [100 * x for x in ci(list(grades.values()))]
    return record, scores


def paired(arms, scores, *, explicit=False):
    """Same-seed differences in points: arms of one budget, and each arm against SFT."""
    result = {}
    for first in arms:
        for second in arms:
            if first == second or "SFT" in first:
                continue
            if "SFT" not in second and (
                first.split()[-1] != second.split()[-1] or first < second
            ):
                continue
            by_seed = {}
            for a in arms[first]:
                for b in arms[second]:
                    if "SFT" in second or a["seed"] == b["seed"]:
                        if explicit:
                            assert all(
                                a[k] == b[k] for k in ("test_protocol", "test_dataset")
                            ), (
                                f"Inconsistent held-out evaluation: {a['run']} and {b['run']}"
                            )
                        left, right = scores[a["run"]], scores[b["run"]]
                        assert left.keys() == right.keys(), (a["run"], b["run"])
                        by_seed[a["seed"]] = [
                            100 * x for x in ci([left[q] - right[q] for q in left])
                        ]
            if by_seed:
                result[f"{first} minus {second}"] = by_seed
    return result


def sft_check(root):
    """Validation-protocol Pass@1 of the unadapted model, intervals by question."""
    records = load(root / "validation")
    strict = question_means(records, lambda record: record["correct"])
    loose = question_means(records, lenient)
    return {
        "strict": [100 * x for x in ci(list(strict.values()))],
        "lenient": [100 * x for x in ci(list(loose.values()))],
        "rounds": len(records) // len(strict),
    }


def main(runs_dir, out, run=None):
    runs_dir = Path(runs_dir).resolve(strict=True)
    entries = (
        run
        if run is not None
        else [
            (task, arm, runs_dir / name)
            for task, arms in RUNS.items()
            for arm, names in arms.items()
            for name in names
        ]
    )
    data, scores = {}, {}
    for task, arm, path in entries:
        assert task in RUNS and arm.strip(), (task, arm)
        root = Path(path).resolve(strict=True)
        assert root.is_dir(), root
        name = str(root) if run is not None else root.name
        assert name not in scores, f"Repeated run: {root}"
        record, scores[name] = describe(root, task, name, explicit=run is not None)
        records = data.setdefault(task, {}).setdefault(arm, [])
        assert all(r["seed"] != record["seed"] for r in records), (task, arm, root)
        if run is not None and records:
            assert all(
                record[k] == records[0][k] for k in ("test_protocol", "test_dataset")
            ), f"Inconsistent held-out evaluation within {task} / {arm}: {root}"
        records.append(record)
        print(task, arm, record["seed"], record["selected"], f"{record['test'][0]:.4f}")

    data["paired"] = {
        task: paired(arms, scores, explicit=run is not None)
        for task, arms in data.items()
    }
    pending = {}
    data["value_replay"] = replays = {}
    for name in REPLAY_LABELS:
        path = runs_dir / f"value-replay-rho-ppo-{name}-30/value-replay.jsonl"
        if path.exists():
            with path.open() as stream:
                replays[name] = summarize([json.loads(line) for line in stream])
        else:
            pending[name] = str(path)

    data["sft_validation_protocol"] = sft = {}
    for label, model in SFT_CHECK.items():
        for split in ("validation", "train373"):
            root = runs_dir / f"sft-validation-protocol-{model}-gsm8k-{split}-30"
            if (root / "validation").exists():
                sft.setdefault(label, {})[split] = sft_check(root)
            else:
                pending[f"sft-{model}-{split}"] = str(root / "validation")
    data["pending_diagnostics"] = pending
    Path(out).write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs_dir", help="Historical runs and optional diagnostic directories"
    )
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--run", nargs=3, action="append", metavar=("TASK", "ARM", "PATH")
    )
    main(**vars(parser.parse_args()))
