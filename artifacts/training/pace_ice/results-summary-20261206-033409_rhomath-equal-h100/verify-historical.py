import json
import runpy
from pathlib import Path

from experiments.training.equal_h100_cutoff import read
from scripts.figures.verify_equal_h100_test import verify

directory = Path(__file__).resolve().parent
ci = runpy.run_path("experiments/training/pace_ice/handoff_20261120/vp-training-analysis.py")["ci"]
scores = {}
for arm in ("ppo-lora-critic-rank16-s42", "vineppo-s42", "vineppo-s43"):
    manifest = directory / f"{arm}-cutoff.json"
    historical = Path(read(manifest)["run"]) / "test-complete.json"
    row, scores[arm] = verify(manifest, Path(read(historical)["result"]), historical)
    row["strict_pass_at_1_ci_pp"] = [100 * x for x in ci(scores[arm].values())]
    row["historical_receipt"] = str(historical)
    (directory / f"{arm}-verified-test.json").write_text(json.dumps(row, indent=2) + "\n")
    print(arm, row["strict_pass_at_1"], flush=True)
vine, ppo = scores["vineppo-s42"], scores["ppo-lora-critic-rank16-s42"]
assert list(vine) == list(ppo)
pair = {"seed": 42, "question_count": len(vine),
        "paired_delta_ci_pp": [100 * x for x in ci([vine[q] - ppo[q] for q in vine])]}
(directory / "paired-results.json").write_text(json.dumps([pair], indent=2) + "\n")
print(pair)
