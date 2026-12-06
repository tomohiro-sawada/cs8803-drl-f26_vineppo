"""Validation-only selection at the RhoMath equal-H100-time cutoff."""

import hashlib
import json
import math
from pathlib import Path

CUTOFF_SECONDS = 47203.38996977068


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retained_clock(root):
    lineage = [root.resolve(strict=True)]
    while (plan := lineage[0] / "chain-plan.json").is_file():
        options = read(plan)["options"]
        args = dict(zip(options[::2], options[1::2], strict=True))
        if "--resume" not in args:
            break
        parent = Path(args["--resume"]).resolve().parents[2]
        assert parent.parent == root.resolve().parent and parent not in lineage, parent
        lineage.insert(0, parent)
    rows, sources = {}, []
    for run in lineage:
        for path in sorted(run.glob("attempt-*/metrics.jsonl")) + list(run.glob("metrics.jsonl")):
            if not path.stat().st_size:
                continue
            meta = path.with_name("metadata.json")
            start = read(meta).get("start_iteration", 0)
            rows = {i: row for i, row in rows.items() if i <= start}
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    i, seconds = row["iteration"], row["iteration_seconds"]
                    assert start < i <= 650 and i not in rows, (path, i)
                    assert math.isfinite(seconds) and seconds >= 0, (path, i)
                    rows[i] = (seconds, str(path.parent))
            sources.append({"metrics": str(path), "metrics_sha256": sha256(path),
                            "metadata_sha256": sha256(meta), "start_iteration": start})
    return [str(path) for path in lineage], rows, sources


def freeze(root, selection_path):
    selection = read(selection_path)
    assert selection["schema_version"] == 1 and selection["frozen"] is True
    assert selection["task"] == "gsm8k"
    assert selection["tie_rule"] == "highest_validation_accuracy_then_earliest_iteration"
    validation = selection["validation_protocol"]
    assert (validation["backend"], validation["rounds"], validation["seed"],
            validation["batch_size"]) == ("vllm", 4, 42, 256)
    assert selection["test_protocol"] == {**validation, "rounds": 16}
    lineage, rows, sources = retained_clock(root)
    assert Path(selection["training_output"]).parent == Path(lineage[-1])
    candidates = selection["candidates"]
    assert [c["checkpoint"]["iteration"] for c in candidates] == selection["candidate_iterations"]
    assert selection["candidate_iterations"] == list(range(25, 651, 25))
    ledger = []
    for c in candidates:
        checkpoint, source = c["checkpoint"], c["checkpoint_source"]
        i = checkpoint["iteration"]
        assert c["complete"] and c["split"] == "validation" and c["task"] == "gsm8k"
        assert c["protocol"] == validation and c["dataset"] == selection["plan"]["validation_dataset"]
        assert c["num_examples"] == 373 and c["rounds_completed"] == 4
        assert c["total_count"] == 1492
        assert math.isclose(c["accuracy"], c["total_correct"] / 1492, abs_tol=1e-15, rel_tol=0)
        assert str(Path(source["path"]).parent) in lineage
        assert Path(checkpoint["path"]).parent.parent == Path(source["path"])
        missing = [j for j in range(1, i + 1) if j not in rows]
        seconds = sum(rows[j][0] for j in range(1, i + 1) if j in rows)
        eligibility = "over_cutoff" if seconds > CUTOFF_SECONDS else (
            "unresolved_clock" if missing else "eligible"
        )
        ledger.append({
            "iteration": i, "validation_accuracy": c["accuracy"],
            "seconds": seconds, "missing_iterations": missing, "eligibility": eligibility,
            "checkpoint": checkpoint, "checkpoint_source": source,
            "metric_attempt": rows[i][1] if i in rows else None, "primary_responses": i * 512,
        })
    eligible = [row for row in ledger if row["eligibility"] == "eligible"]
    assert eligible, f"No verified eligible checkpoints: {root}"
    rank = lambda row: (-row["validation_accuracy"], row["iteration"])
    winner = min(eligible, key=rank)
    assert all(
        rank(row) >= rank(winner) for row in ledger if row["eligibility"] == "unresolved_clock"
    ), f"Clock gap could change winner: {root}"
    return {
        "cutoff_seconds": CUTOFF_SECONDS, "run": lineage[-1], "lineage": lineage,
        "timing_sources": sources, "source_selection": str(selection_path),
        "source_selection_sha256": sha256(selection_path),
        "training_seed": selection["plan"]["trainer_config"]["seed"],
        "full_measured_seconds": ledger[-1]["seconds"],
        "full_clock_gaps": ledger[-1]["missing_iterations"],
        "last_verified_eligible_iteration": eligible[-1]["iteration"],
        "winner_iteration": winner["iteration"], "candidates": ledger,
    }


def verify_winner(manifest_path):
    manifest = read(manifest_path)
    source = Path(manifest["source_selection"])
    assert sha256(source) == manifest["source_selection_sha256"], source
    assert manifest == freeze(Path(manifest["run"]), source), manifest_path
    selection = read(source)
    winner = next(c for c in selection["candidates"]
                  if c["checkpoint"]["iteration"] == manifest["winner_iteration"])
    checkpoint = Path(winner["checkpoint"]["path"])
    metadata = Path(winner["checkpoint_source"]["path"]) / "metadata.json"
    assert sha256(checkpoint) == winner["checkpoint"]["sha256"], checkpoint
    assert sha256(metadata) == winner["checkpoint_source"]["metadata_sha256"], metadata
    return selection, winner
