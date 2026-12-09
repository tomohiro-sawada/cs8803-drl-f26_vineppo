"""Verify the strict round records for a frozen RhoMath cutoff winner."""

import argparse
import json
from pathlib import Path
from statistics import mean

from experiments.training.equal_h100_cutoff import read, sha256, verify_winner
from experiments.training.evaluate import (
    VERIFIER_POLICY,
    load_examples,
    validate_results,
    write_json,
)
from scripts.diagnostics.regrade_evaluation import regrade


def verify(manifest_path, result_path, historical_receipt=None):
    selection, winner = verify_winner(manifest_path)
    manifest_digest = sha256(manifest_path)
    result_digest = sha256(result_path)
    if historical_receipt is not None:
        receipt = read(historical_receipt)
        assert Path(receipt["result"]) == result_path
        assert receipt["result_sha256"] == result_digest
        assert receipt["selection"] == read(manifest_path)["source_selection"]
        assert receipt["selection_sha256"] == sha256(Path(receipt["selection"]))
        assert winner == selection["best"]

    result = read(result_path)
    validate_results(result, "gsm8k", Path(selection["training_output"]), split="test")
    assert result["checkpoint"] == winner["checkpoint"]
    assert result["checkpoint_source"] == winner["checkpoint_source"]
    assert result["protocol"] == selection["test_protocol"]
    if historical_receipt is None:
        assert result["cutoff_selection"]["sha256"] == manifest_digest
    provenance_path = result_path.with_name("provenance.json")
    provenance = read(provenance_path)
    assert all(provenance[key] == result[key] for key in
               ("checkpoint", "checkpoint_source", "protocol", "dataset"))
    assert provenance["metadata_sha256"] == winner["checkpoint_source"]["metadata_sha256"]
    assert provenance["verifier_policy"] == VERIFIER_POLICY
    assert len(provenance["gpu"]) == 1 and "H100" in provenance["gpu"][0]["name"]
    examples, dataset = load_examples(Path(result["dataset"]["path"]), "gsm8k", "test")
    assert result["dataset"] == dataset == selection["plan"]["test_dataset"]
    assert dataset["fingerprint"] == "23d99c6f5f132d12"
    assert dataset["examples_sha256"] == "2757a9cc87870fb8ac52150e08b6022471bc47614f4ab4da7b1a85e4b9e85d1e"

    counts, digests = dict.fromkeys((example.id for example in examples), 0), {}
    assert len(counts) == len(examples) == 1319
    directories = sorted(result_path.parent.glob("round-*"))
    assert [p.name for p in directories] == [f"round-{i:02d}" for i in range(16)]
    for directory, summary in zip(directories, result["rounds"], strict=True):
        records = directory / "records.jsonl"
        assert read(directory / "metrics.json") == summary
        correct = 0
        with records.open() as stream:
            for line, example in zip(stream, examples, strict=True):
                row = json.loads(line)
                assert row["example_id"] == example.id
                assert row["question"] == example.question
                assert row["reference_answer"] == example.reference_answer
                assert row["round"] == summary["round"] and row["seed"] == summary["seed"]
                assert row["sample_index"] == 0 and row["task"] == "gsm8k"
                assert row["actor"] == result["actor"]
                assert type(row["correct"]) is bool and row["correct"] == regrade(row)
                correct += row["correct"]
                counts[example.id] += row["correct"]
        assert correct == summary["total_correct"]
        digests[str(records)] = sha256(records)
    scores = {key: count / 16 for key, count in counts.items()}
    assert mean(scores.values()) == result["total_correct"] / 21104
    return {
        "result": str(result_path), "result_sha256": result_digest,
        "cutoff_selection": str(manifest_path), "cutoff_selection_sha256": manifest_digest,
        "provenance_sha256": sha256(provenance_path), "rounds_sha256": digests,
        "strict_pass_at_1": mean(scores.values()), "checkpoint": winner["checkpoint"],
        "protocol": result["protocol"], "dataset": dataset, "gpu": provenance["gpu"],
    }, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("manifest", "result", "receipt"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    receipt, _ = verify(args.manifest, args.result)
    write_json(args.receipt, receipt, exclusive=True)
