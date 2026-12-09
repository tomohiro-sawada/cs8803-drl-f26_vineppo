"""Stage and retry the complete node-local LoRA archive from shared storage."""

import argparse
import fcntl
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from experiments.training.resume import atomic_record, sync_directory
from scripts.remote_sync import hf_bucket_sync as bucket


def copy_durable(source, target):
    assert not Path(source).is_symlink(), source
    shutil.copy2(source, target)
    with open(target, "rb") as stream:
        os.fsync(stream.fileno())


def selected_state(staged, original, checkpoint):
    """Read the selected checkpoint with blob paths mapped to the staged mirror."""
    import torch

    from runtime.checkpoints import COMPACT_LORA

    path = staged / Path(checkpoint["path"]).relative_to(original)
    assert bucket.file_sha256(path) == checkpoint["sha256"], path
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    assert state["format_version"] == COMPACT_LORA, "Expected a compact LoRA checkpoint"
    for key in ("frozen", "critic_blob"):
        if key in state:
            spec = state[key]
            blob = staged / Path(spec["path"]).relative_to(original)
            assert blob.parent == path.parent and blob.resolve(strict=True) == blob
            assert bucket.file_sha256(blob) == spec["sha256"], blob
            state[key] = spec | {"path": str(blob)}
    assert "frozen" in state
    return state


def stage_run(source, pending):
    with TemporaryDirectory(dir=pending.parent, prefix=f".{pending.name}-") as tmp:
        staged = Path(tmp) / "run"
        shutil.copytree(
            source,
            staged,
            symlinks=True,
            ignore=shutil.ignore_patterns("wandb"),
            copy_function=copy_durable,
        )
        assert not any(path.is_symlink() for path in staged.rglob("*"))
        pointer = json.loads((staged / "test-complete.json").read_text())
        assert pointer["protocol"]["rounds"] == 16
        selection = staged / Path(pointer["selection"]).relative_to(source)
        assert bucket.file_sha256(selection) == pointer["selection_sha256"]
        checkpoint = json.loads(selection.read_text())["best"]["checkpoint"]
        assert checkpoint["sha256"] == pointer["checkpoint_sha256"]
        selected_state(staged, source, checkpoint)
        for directory, _, _ in os.walk(staged, topdown=False):
            sync_directory(directory)
        staged.rename(pending)
        sync_directory(pending.parent)


def published_pointer(pending, result):
    pointer = json.loads((pending / "test-complete.json").read_text())
    original = Path(pointer["selection"]).parents[1]
    for key in ("selection", "result"):
        relative = Path(pointer[key]).relative_to(original)
        assert bucket.file_sha256(pending / relative) == pointer[f"{key}_sha256"]
        pointer[key] = str(result / relative)
    return pointer


def publish_result(pending, result, pointer):
    with TemporaryDirectory(dir=result.parent, prefix=f".{result.name}-") as tmp:
        staged = Path(tmp) / "result"
        shutil.copytree(
            pending,
            staged,
            ignore=shutil.ignore_patterns("*.pt"),
            copy_function=copy_durable,
        )
        atomic_record(staged / "test-complete.json", pointer)
        atomic_record(staged / "COMPLETE", pointer)
        staged.rename(result)
        sync_directory(result.parent)


def archive(result, staging_root, source=None):
    result = result.resolve()
    assert result.parent.parts[-2:] == ("training", "pace_ice"), result
    staging_root = staging_root.resolve(strict=True)
    pending = staging_root / "training" / "pace_ice" / result.name
    assert (
        pending != result
        and result not in pending.parents
        and pending not in result.parents
    )
    pending.parent.mkdir(parents=True, exist_ok=True)
    verified = result / "ARCHIVE_VERIFIED"
    proof = {"bucket": bucket.BUCKET, "staging_run": str(pending)}
    with pending.with_name(f".{pending.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if source is not None:
            assert not result.exists() and not pending.exists(), (
                "Use archive-only retry"
            )
            stage_run(source.resolve(strict=True), pending)
        if not verified.is_file():
            assert pending.is_dir() and pending.resolve(strict=True) == pending, pending
            pointer = published_pointer(pending, result)
            if not result.exists():
                publish_result(pending, result, pointer)
            assert json.loads((result / "COMPLETE").read_text()) == pointer, result
            assert json.loads((result / "test-complete.json").read_text()) == pointer, (
                result
            )
            args = SimpleNamespace(root=staging_root, runs=[pending])
            bucket.push(args)
            bucket.verify(args)
            atomic_record(verified, proof)
        if pending.is_dir():
            assert json.loads(verified.read_text()) == proof, verified
            shutil.rmtree(pending)
            sync_directory(pending.parent)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("staging_root", type=Path)
    parser.add_argument(
        "--source", type=Path, help="Stage a new run, otherwise retry the archive"
    )
    os.environ["HF_HUB_OFFLINE"] = "0"
    archive(**vars(parser.parse_args()))
