import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.figures import collect_results_summary as collect
from scripts.figures import print_results_tables as tables

SNAPSHOTS = Path("artifacts/training/pace_ice")


def write(path, record):
    path.write_text(json.dumps(record) + "\n")
    return path


def completed_run(root, *, seed=42):
    root.mkdir()
    write(root / "metadata.json", {"trainer_config": {}, "cli": {"seed": seed}})
    for i in range(16):
        folder = root / f"round-{i:02d}"
        folder.mkdir()
        records = [
            {"example_id": "a", "correct": True},
            {"example_id": "b", "correct": False},
        ]
        (folder / "records.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records)
        )
    write(
        root / "result.json",
        {
            "complete": True,
            "rounds_completed": 16,
            "split": "test",
            "checkpoint": {},
            "num_examples": 2,
            "accuracy": 0.5,
            "task": "gsm8k",
            "protocol": {"rounds": 16, "seed": 21},
            "dataset": {"rows": 2},
        },
    )
    return root


def test_collect_explicit_and_render_partial(tmp_path, capsys):
    root = completed_run(tmp_path / "arbitrary-name-s99", seed=71)
    out = tmp_path / "results.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.figures.collect_results_summary",
            str(tmp_path),
            str(out),
            "--run",
            "rhomath-gsm8k",
            "VinePPO 200",
            str(root),
        ],
        check=True,
    )
    data = json.loads(out.read_text())
    (record,) = data["rhomath-gsm8k"]["VinePPO 200"]
    assert record["run"] == str(root)
    assert record["test"][0] == 50 and record["seed"] == 71
    assert "full-s42-i650" in data["pending_diagnostics"]
    tables.main(out)
    assert "50.00%" in capsys.readouterr().out

    pytest.importorskip("matplotlib")
    from scripts.figures import plot_results_summary as plots

    plots.main(out, tmp_path)
    assert (tmp_path / "rhomath-gsm8k-test.png").is_file()


def test_collect_historical_invocation(tmp_path, monkeypatch):
    root = completed_run(tmp_path / "handoff-rho-vineppo-200-s42-03")
    monkeypatch.setattr(
        collect, "RUNS", {"rhomath-gsm8k": {"VinePPO 200": [root.name]}}
    )
    out = tmp_path / "results.json"
    collect.main(tmp_path, out)
    data = json.loads(out.read_text())
    assert data["rhomath-gsm8k"]["VinePPO 200"][0]["test"][0] == 50
    assert "full-s42-i650" in data["pending_diagnostics"]


@pytest.mark.parametrize("corruption", ["records", "pair", "diagnostic", "missing-run"])
def test_collect_rejects_invalid_inputs(tmp_path, corruption):
    root = completed_run(tmp_path / "arbitrary-a")
    out = tmp_path / "results.json"
    runs = [("rhomath-gsm8k", "VinePPO 200", root)]
    error = AssertionError
    if corruption == "records":
        path = root / "round-00/records.jsonl"
        path.write_text(path.read_text().splitlines()[0] + "\n" + path.read_text())
    elif corruption == "pair":
        other = completed_run(tmp_path / "arbitrary-b")
        test = json.loads((other / "result.json").read_text())
        test["protocol"]["seed"] = 99
        write(other / "result.json", test)
        runs.append(("rhomath-gsm8k", "GRPO 200", other))
    elif corruption == "diagnostic":
        directory = tmp_path / "value-replay-rho-ppo-full-s42-i650-30"
        directory.mkdir()
        (directory / "value-replay.jsonl").write_text("invalid")
        error = json.JSONDecodeError
    else:
        runs.append(("rhomath-gsm8k", "GRPO 200", tmp_path / "missing"))
        error = FileNotFoundError
    with pytest.raises(error):
        collect.main(tmp_path, out, run=runs)
    assert not out.exists()


@pytest.mark.parametrize("date", ["20261124", "20261126", "20261130"])
def test_plot_and_table_frozen_snapshots(tmp_path, capsys, date):
    pytest.importorskip("matplotlib")
    from scripts.figures import plot_results_summary as plots

    snapshot = SNAPSHOTS / f"results-summary-{date}"
    plots.main(snapshot / "results.json", tmp_path)
    assert {p.name for p in snapshot.glob("*.png")} <= {
        p.name for p in tmp_path.glob("*.png")
    }
    assert (tmp_path / "olmo-test.png").is_file()
    tables.main(snapshot / "results.json")
    if date == "20261130":
        assert not (tmp_path / "rhomath-lora-critic-650.png").exists()
        assert "Full critic, seed 42, 650 x 512" in capsys.readouterr().err
        data = json.loads((snapshot / "results.json").read_text())
        replays = plots.by_id(data)
        data["value_replay"] = replays | {"full-s42-i650": replays["rank16-s42-i650"]}
        complete = write(tmp_path / "complete.json", data)
        plots.main(complete, tmp_path)
        assert (tmp_path / "rhomath-lora-critic-650.png").is_file()
