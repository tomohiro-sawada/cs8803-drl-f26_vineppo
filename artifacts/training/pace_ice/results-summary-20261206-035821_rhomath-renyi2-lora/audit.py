"""Audit compact actor checkpoints. Run with the project Python and repository cwd."""
import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import torch
from huggingface_hub import HfFileSystem

from scripts.remote_sync.hf_bucket_sync import file_sha256


def audit(args):
    torch.set_num_threads(1)
    fields = ("algorithm", "seed", "iteration", "module", "effective_rank",
              "rank_fraction", "frobenius_norm")
    with (args.out / f"modules-{args.algorithm}.csv").open("w", newline="") as data, (
        args.out / f"inventory-{args.algorithm}.jsonl"
    ).open("w") as inventory, tempfile.TemporaryDirectory(prefix="renyi2-") as temp:
        writer = csv.DictWriter(data, fieldnames=fields)
        writer.writeheader()
        for seed in (42, 43, 44):
            template = {
                "vineppo": "handoff-rho-vineppo-200-s{}-03",
                "ppo": "handoff-rho-ppo-lora-critic-rank16-200-s{}-30",
            }[args.algorithm]
            attempt = args.root / template.format(seed) / "attempt-0000"
            candidates = json.loads((attempt / "selection.json").read_text())["candidates"]
            records = {c["checkpoint"]["iteration"]: c["checkpoint"] for c in candidates}
            assert set(records) == set(range(25, 201, 25)), attempt
            config = json.loads((attempt / "actors/v199/adapter_config.json").read_text())
            assert config["r"] == 16 and config["lora_alpha"] == 32
            assert not (config["rank_pattern"] or config["alpha_pattern"] or config["use_rslora"])
            for iteration, record in sorted(records.items()):
                path = attempt / "checkpoints" / f"iteration-{iteration}.pt"
                assert str(path) == record["path"]
                source = str(path)
                if args.algorithm == "vineppo":
                    receipt = json.loads(path.with_suffix(".archive.json").read_text())
                    assert receipt["sha256"] == record["sha256"], path
                    source = receipt["bucket"]
                    # Inventory shows 175 and 200 in the whole-run archive.
                    if iteration in (175, 200):
                        source = source.replace("/checkpoint-history/training/", "/training/", 1)
                    path = Path(temp) / path.name
                    with fs.open(source, "rb") as stream, path.open("wb") as dest:
                        shutil.copyfileobj(stream, dest, length=8 << 20)
                    assert path.stat().st_size == receipt["bytes"], path
                assert file_sha256(path) == record["sha256"], path
                checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                assert checkpoint["iteration"] == iteration
                weights = checkpoint["policy"]
                suffix = ".lora_A.default.weight"
                modules = sorted(key.removesuffix(suffix) for key in weights if key.endswith(suffix))
                assert modules and len(weights) == 2 * len(modules)
                for module in modules:
                    a = weights[module + suffix].double()
                    b = weights[module + ".lora_B.default.weight"].double()
                    assert a.shape[0] == b.shape[1] == 16
                    gram = (b.T @ b) @ (a @ a.T)
                    energy = gram.trace().item()
                    assert energy >= 0
                    rank = energy ** 2 / (gram @ gram).trace().item() if energy else None
                    assert rank is None or 1 - 1e-9 <= rank <= 16 + 1e-9
                    writer.writerow(dict(zip(fields, (
                        args.algorithm, seed, iteration, module, rank,
                        rank / 16 if rank is not None else None, 2 * energy ** 0.5,
                    ), strict=True)))
                inventory.write(json.dumps(dict(
                    algorithm=args.algorithm, seed=seed, iteration=iteration, source=source,
                    bytes=path.stat().st_size, sha256=record["sha256"], modules=len(modules),
                )) + "\n")
                inventory.flush()
                data.flush()
                del checkpoint, weights
                if args.algorithm == "vineppo":
                    path.unlink()
                print(args.algorithm, seed, iteration, len(modules), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=("ppo", "vineppo"))
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    fs = HfFileSystem()
    audit(args)
