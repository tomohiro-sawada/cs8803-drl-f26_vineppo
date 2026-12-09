"""Validate full audit coverage and summarize the launch criterion."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

out = Path(__file__).parent
summary = {}
for algorithm in ("vineppo", "ppo"):
    groups = defaultdict(dict)
    with (out / f"modules-{algorithm}.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = int(row["seed"]), int(row["iteration"])
            assert row["module"] not in groups[key]
            groups[key][row["module"]] = row
    with (out / f"inventory-{algorithm}.jsonl").open() as stream:
        inventory = [json.loads(line) for line in stream]
    expected = {(seed, step) for seed in (42, 43, 44) for step in range(25, 201, 25)}
    assert set(groups) == expected
    assert len(inventory) == len(expected)
    assert {(row["seed"], row["iteration"]) for row in inventory} == expected
    modules = set(groups[42, 25])
    checkpoints = []
    for row in inventory:
        rows = groups[row["seed"], row["iteration"]]
        assert set(rows) == modules and len(rows) == row["modules"]
        ranks = [float(item["effective_rank"]) for item in rows.values() if item["effective_rank"]]
        norms = [float(item["frobenius_norm"]) for item in rows.values()]
        assert len(ranks) == sum(norm > 0 for norm in norms)
        checkpoints.append(dict(
            seed=row["seed"], iteration=row["iteration"], median_rank=median(ranks),
            median_norm=median(norms), zero_updates=len(norms) - len(ranks),
        ))
    qualifying = [
        seed for seed in (42, 43, 44)
        if all(row["median_rank"] < 8 for row in checkpoints
               if row["seed"] == seed and row["iteration"] >= 125)
    ]
    summary[algorithm] = dict(qualifying_seeds=qualifying, checkpoints=checkpoints)
summary["diagnostic_gate_met"] = any(len(result["qualifying_seeds"]) >= 2 for result in summary.values())
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
