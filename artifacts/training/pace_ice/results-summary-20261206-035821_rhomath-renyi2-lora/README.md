# RhoMath rank-16 actor checkpoint audit

Audit started `20261206-035821` EST at checkout HEAD `6e25067`. The historical
training pins are `1c7ea5d` for VinePPO and `95de38c` for PPO. The inventories
record the actual source, byte count, validated SHA-256 and number of actor
modules for each candidate. A VinePPO candidate's digest must match both its
validation record and its checkpoint-history receipt.

Run from the repository root with the established project environment and
authenticated read access to the project bucket. The recovery uses one temporary
checkpoint at a time.

```bash
root=/storage/ice1/2/9/tsawada7/cs8803-drl-f26_vineppo/training/pace_ice
out=artifacts/training/pace_ice/results-summary-20261206-035821_rhomath-renyi2-lora
PYTHONPATH=. .venv/bin/python "$out/audit.py" ppo "$root" "$out"
PYTHONPATH=. .venv/bin/python "$out/audit.py" vineppo "$root" "$out"
python "$out/summarize.py"
uv run --no-project --with matplotlib python "$out/plot.py"
```

See [the pilot gate](pilot-gate.md) for the checkpoint decision rule.
