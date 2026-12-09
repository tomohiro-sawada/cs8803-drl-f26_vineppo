"""Collect the question-paired rank-1 LR replication from frozen GSM8K tests."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev

from experiments.training.evaluate import validate_results
from scripts.figures.collect_actor_rank_interaction import (
    ALGORITHMS, FIXED_LR, collect_cells, paired_points, save,
)
from scripts.figures.print_results_tables import T_975_DF2

SEEDS = (42, 43, 44)
HIGH_LR = 3e-5
PIN = "5498ed295cdf1fafaf25f8ee028f78d098560797"
RECIPES = ((1, FIXED_LR), (1, HIGH_LR), (16, FIXED_LR))


def read(path):
    return json.loads(path.read_text())


def verify(run, row, outcome):
    algorithm, rank, seed, lr = (row[k] for k in ("algorithm", "rank", "seed", "learning_rate"))
    pointer = read(run / "test-complete.json")
    selection = read(Path(pointer["selection"]))
    test_path = Path(pointer["result"])
    test = read(test_path)
    provenance = read(test_path.with_name("provenance.json"))
    (metadata_path,) = run.glob("attempt-*/metadata.json")
    metadata = read(metadata_path)
    assert metadata["start_iteration"] == 0 and metadata["cli"]["wandb_mode"] == "online", run
    assert "H100" in metadata["gpu"]["name"] and all("H100" in g["name"] for g in provenance["gpu"]), run
    assert test["evaluation_run"]["wandb"]["mode"] == "online", run
    assert provenance["checkpoint"] == test["checkpoint"] == selection["best"]["checkpoint"], run
    assert provenance["protocol"] == test["protocol"] == selection["test_protocol"], run
    assert provenance["dataset"] == test["dataset"] and test["num_examples"] == 1319, run
    assert provenance["verifier_policy"] == "vineppo-question-final-answer-safe-v2", run
    assert {k: test["protocol"][k] for k in ("backend", "seed", "rounds", "num_samples")} == {
        "backend": "vllm", "seed": 42, "rounds": 16, "num_samples": 1,
    }, run
    validate_results(test, "gsm8k", Path(test["training_run"]["path"]), split="test")
    scores, protocol, dataset = outcome
    for summary in test["rounds"]:
        index = summary["round"]
        count = 0
        with (test_path.parent / f"round-{index:02d}/records.jsonl").open() as stream:
            for line in stream:
                record = json.loads(line)
                assert type(record["correct"]) is bool, run
                assert (record["round"], record["seed"], record["sample_index"]) == (index, 42 + index, 0), run
                count += record["correct"]
        assert count == summary["total_correct"], (run, index)
    candidates = selection["candidates"]
    assert selection["frozen"] and selection["tie_rule"] == "highest_validation_accuracy_then_earliest_iteration", run
    assert [c["checkpoint"]["iteration"] for c in candidates] == list(range(25, 201, 25)), run
    assert selection["best"] == min(candidates, key=lambda c: (-c["accuracy"], c["checkpoint"]["iteration"])), run
    for candidate in candidates:
        assert candidate["protocol"] == selection["validation_protocol"], run
        assert candidate["dataset"] == selection["plan"]["validation_dataset"], run
        assert candidate["protocol"]["rounds"] == 4 and candidate["protocol"]["seed"] == 42, run
        validate_results(candidate, "gsm8k", Path(selection["training_output"]), split="validation")
    metrics = [json.loads(line) for line in metadata_path.with_name("metrics.jsonl").read_text().splitlines()]
    assert [m["iteration"] for m in metrics] == list(range(1, 201)), run
    assert sum(m["primary_continuations"] for m in metrics) == 25_600, run
    assert all(isfinite(m["loss"]) and m["actor_learning_rate"] == lr for m in metrics), run
    if algorithm == "ppo":
        assert metadata["cli"]["critic_learning_rate"] == FIXED_LR, run
        assert all(m["critic_learning_rate"] == FIXED_LR for m in metrics), run
    if rank == 1 and lr == HIGH_LR and seed != 42:
        assert row["commit"] == PIN and read(run / "COMPLETE") == pointer, run
        assert metadata["workers"][0]["engine"]["max_lora_rank"] == 1, run
        assert metadata["model"]["lora"]["adapters"]["default"]["r"] == 1, run
    row.update(
        validation_pass_at_1_pct=100 * selection["best"]["accuracy"],
        records_path=str(run),
        test_result_path=str(test_path),
        frozen_selection_path=pointer["selection"],
        selected_checkpoint_bucket_path=(
            f"training/pace_ice/{run.name}/attempt-0000/checkpoints/{Path(test['checkpoint']['path']).name}"
        ),
    )
    return scores, protocol | {
        "verifier_policy": provenance["verifier_policy"],
        "verifier_provenance": provenance["verifier_provenance"],
    }, dataset


def collect(root, logs, historical, new, reference):
    entries = [
        (algorithm, rank, seed, lr)
        for seed in SEEDS
        for algorithm in ALGORITHMS
        for rank, lr in RECIPES
    ]
    rows, outcomes = collect_cells(root, logs, historical + new, entries)
    reference_rows = {cell["run"]: cell for cell in reference["runs"]}
    new_names = {job["requested_job"] for job in new}
    for key, row in rows.items():
        algorithm, rank, seed, lr = key
        fresh = (rank, lr) == (1, HIGH_LR) and seed != 42
        row.update(
            actor_rank=rank, actor_learning_rate=lr,
            critic_rank=16 if algorithm == "ppo" else None,
            critic_learning_rate=FIXED_LR if algorithm == "ppo" else None,
            vineppo_k=9 if algorithm == "vineppo" else None,
            source="replication" if fresh else "historical",
        )
        if not fresh:
            historical_row = reference_rows[row["run"]]
            for field in ("selected", "commit", "slurm", "strict", "selection_sha256", "checkpoint_sha256", "test_result_sha256", "archive"):
                assert row[field] == historical_row[field], (key, field)
        if row["status"] == "complete":
            outcomes[key] = verify(root / row["run"], row, outcomes[key])
        elif row["run"] in new_names:
            row["blocking_requirement"] = "Frozen test and bucket byte-verification receipt required"
        else:
            row["blocking_requirement"] = "Awaiting serial H100 submission and archive verification"
    anchor, protocol, dataset = outcomes["ppo", 1, 42, FIXED_LR]
    assert all((scores.keys(), p, d) == (anchor.keys(), protocol, dataset)
               for scores, p, d in outcomes.values())
    contrasts = {}
    for seed in SEEDS:
        def pair(*terms):
            return paired_points(outcomes, *((method, rank, seed, lr) for method, rank, lr in terms))

        contrasts[seed] = {}
        for method in ALGORITHMS:
            high, low, baseline = ((method, rank, lr) for rank, lr in ((1, HIGH_LR), (1, FIXED_LR), (16, FIXED_LR)))
            contrasts[seed][method] = {
                "lr_gain_pp": pair(high, low),
                "high_lr_gap_to_rank16_pp": pair(high, baseline),
                "low_lr_gap_to_rank16_pp": pair(low, baseline),
            }
        contrasts[seed]["vineppo_minus_ppo_lr_gain_pp"] = pair(
            ("vineppo", 1, HIGH_LR), ("vineppo", 1, FIXED_LR),
            ("ppo", 1, HIGH_LR), ("ppo", 1, FIXED_LR),
        )
    estimates = [contrasts[s]["vineppo_minus_ppo_lr_gain_pp"] for s in SEEDS]
    assert round(estimates[0][0], 2) == 4.70, estimates[0]
    replication_mean = mean(e[0] for e in estimates[1:]) if all(estimates[1:]) else None
    descriptive = None
    if all(estimates):
        effects = [e[0] for e in estimates]
        center = mean(effects)
        radius = T_975_DF2 * stdev(effects) / 3**0.5
        descriptive = [center, center - radius, center + radius]
    return {
        "runs": list(rows.values()),
        "test_dataset": dataset,
        "test_protocol": protocol,
        "contrasts_by_seed": contrasts,
        "replication_only_mean_pp": replication_mean,
        "three_seed_descriptive_t_interval_pp": descriptive,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("runs", "historical_slurm_logs", "historical_submissions", "reference", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    data = collect(
        args.runs.resolve(strict=True), args.historical_slurm_logs,
        read(args.historical_submissions), read(args.output / "submissions.json"), read(args.reference),
    )
    save(data, args.output, "rank1-lr-replication")


if __name__ == "__main__":
    main()
