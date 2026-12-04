"""Calibrate on the rank-16 seed-42 replay and validate on independent seed 43."""

import json
import sys
from functools import cache
from math import comb
from pathlib import Path
from statistics import mean


@cache
def error(positives, negatives, k):
    """Exact expected absolute difference between a K-subset and its complement."""
    zeros = 256 - positives - negatives
    total = positives - negatives
    return sum(
        comb(positives, p)
        * comb(negatives, n)
        * comb(zeros, k - p - n)
        * abs((p - n) / k - (total - p + n) / (256 - k))
        for p in range(max(0, k - zeros - negatives), min(k, positives) + 1)
        for n in range(max(0, k - p - zeros), min(k - p, negatives) + 1)
    ) / comb(256, k)


def profile(path):
    groups = [[] for _ in range(7)]
    seen = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key, depth = row["prefix_sha256"], min(row["step"], 6)
        if key in seen:
            assert seen[key] == depth
            continue
        seen[key] = depth
        rewards, lengths = row["continuation_rewards"], row["continuation_tokens"]
        assert len(rewards) == len(lengths) == 256 and set(rewards) <= {-1, 0, 1}
        groups[depth].append((rewards.count(1), rewards.count(-1), mean(lengths)))
    return [
        {
            "count": len(g),
            "mean_tokens": mean(length for _, _, length in g),
            "mae": [mean(error(p, n, k) for p, n, _ in g) for k in range(1, 17)],
        }
        for g in groups
    ]


def score(groups, schedule):
    errors = [g["mae"][k - 1] for g, k in zip(groups, schedule, strict=True)]
    return {
        "tokens": sum(
            g["count"] * g["mean_tokens"] * k for g, k in zip(groups, schedule)
        ),
        "prefix_mae": sum(g["count"] * e for g, e in zip(groups, errors))
        / sum(g["count"] for g in groups),
        "depth_mae": mean(errors),
    }


def improves(row, baseline):
    return 0.90 <= row["tokens"] / baseline["tokens"] <= 1 and all(
        row[k] < baseline[k] for k in ("prefix_mae", "depth_mae")
    )


def main(root, output):
    profiles = {
        s: profile(
            root / f"value-replay-rho-ppo-rank16-s{s}-i200-30/value-replay.jsonl"
        )
        for s in (42, 43)
    }
    results = []
    for fixed in (9, 5):
        baseline = {s: score(groups, [fixed] * 7) for s, groups in profiles.items()}
        # Front-loaded linear schedules clipped to the calibrated K range.
        candidates = {
            tuple(max(1, round(start - slope * d / 4)) for d in range(7))
            for start in range(fixed + 1, 17)
            for slope in range(1, 25)
        }
        eligible = [
            (v["prefix_mae"], sched)
            for sched in candidates
            if improves(v := score(profiles[42], sched), baseline[42])
        ]
        entry = {
            "fixed": fixed,
            "baseline": baseline,
            "candidates": len(candidates),
            "passes": False,
        }
        if eligible:
            _, schedule = min(eligible)
            measured = {s: score(groups, schedule) for s, groups in profiles.items()}
            entry.update(
                schedule=schedule,
                measured=measured,
                passes=improves(measured[43], baseline[43]),
            )
        results.append(entry)
        if entry["passes"]:
            break
    output.write_text(
        json.dumps({"profiles": profiles, "comparisons": results}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
