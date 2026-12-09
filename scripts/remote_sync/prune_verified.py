"""Prune checkpoints covered by a byte-for-byte archive verification."""

import argparse
import fcntl
import json
import os
import re
from pathlib import Path

from experiments.training.resume import atomic_record, sync_directory
from scripts.remote_sync.hf_bucket_sync import BUCKET, RUNS, file_sha256, local_files


def checkpoint(relative):
    path = Path(relative)
    return path.suffix == ".pt" and "checkpoints" in path.parts[:-1]


def identity(path):
    stat = path.lstat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def prune(run, manifest, receipt):
    run = run.resolve(strict=True)
    prefix = run.relative_to(RUNS.resolve(strict=True)).as_posix()
    assert prefix.startswith("training/pace_ice/") and (run / "COMPLETE").is_file()
    assert all(run not in p.resolve().parents for p in (manifest, receipt))
    # Use the chain's writer lock when present. Other completed runs are immutable.
    writer_lock = run / ".resume.lock"
    lock = (
        writer_lock
        if writer_lock.exists()
        else run.with_name(f".{run.name}.prune.lock")
    )
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        prune_completed(run, prefix, manifest, receipt)
    finally:
        os.close(fd)


def prune_completed(run, prefix, manifest, receipt):
    verified = json.loads(manifest.read_text())
    assert verified["run"] == prefix and verified["bucket"] == BUCKET, manifest
    expected = verified["files"]
    assert expected and all(
        name == Path(name).as_posix()
        and not Path(name).is_absolute()
        and ".." not in Path(name).parts
        and type(entry["bytes"]) is int
        and entry["bytes"] >= 0
        and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        for name, entry in expected.items()
    ), manifest
    files = local_files(run)
    candidates = [name for name in expected if checkpoint(name)]
    intent = receipt.with_name(receipt.name + ".intent.json")
    plan = {
        "run": prefix,
        "manifest_sha256": file_sha256(manifest),
        "paths": candidates,
    }
    if intent.exists():
        assert json.loads(intent.read_text()) == plan, intent
    else:
        assert not receipt.exists(), "Legacy receipt requires manual reconciliation"
        assert files.keys() == expected.keys(), (
            "Run inventory changed since verification"
        )
    assert files.keys() <= expected.keys()
    assert expected.keys() - files.keys() <= set(candidates)
    assert all(files[name] == expected[name]["bytes"] for name in files)

    identities = {}
    for name in candidates:
        path = run / name
        if name not in files:
            assert not path.exists() and not path.is_symlink(), path
            continue
        assert path.resolve(strict=True) == path, path
        before = identity(path)
        assert file_sha256(path) == expected[name]["sha256"], (
            f"Checkpoint changed: {path}"
        )
        assert identity(path) == before, path
        identities[name] = before

    if not intent.exists():
        atomic_record(intent, plan)
    for name, before in identities.items():
        path = run / name
        assert path.resolve(strict=True) == path and identity(path) == before, path
        path.unlink()
        sync_directory(path.parent)

    with receipt.open("w") as stream:
        for name in candidates:
            stream.write(
                json.dumps({"run": prefix, "path": name, **expected[name]}) + "\n"
            )
        stream.flush()
        os.fsync(stream.fileno())
    atomic_record(
        receipt.with_suffix(".complete.json"),
        {
            "run": prefix,
            "files": len(expected),
            "bytes": sum(entry["bytes"] for entry in expected.values()),
            "verification_manifest": str(manifest),
            "deleted_paths": str(receipt),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "manifest", "receipt"):
        parser.add_argument(name, type=Path)
    prune(**vars(parser.parse_args()))
