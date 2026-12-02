import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from runtime.checkpoints import checkpoint_models
from scripts.remote_sync import hf_bucket_sync as bucket
from scripts.remote_sync import node_local_archive as node
from scripts.remote_sync import prune_verified


def write(path, value):
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def verified_run(tmp_path, monkeypatch):
    root = tmp_path / "shared"
    run = root / "training/pace_ice/run"
    folder = run / "attempt-0000/checkpoints"
    folder.mkdir(parents=True)
    (run / "COMPLETE").touch()
    checkpoints = [folder / f"iteration-{i}.pt" for i in (1, 2)]
    for checkpoint in checkpoints:
        checkpoint.write_bytes(b"original")
    monkeypatch.setattr(prune_verified, "RUNS", root)
    remote = tmp_path / "remote"
    shutil.copytree(run, remote)
    monkeypatch.setattr(bucket, "remote_files", lambda _: bucket.local_files(remote))
    monkeypatch.setattr(bucket, "node_local_tmpdir", lambda: tmp_path)
    monkeypatch.setattr(
        bucket,
        "hf",
        lambda _, __, url, destination: shutil.copyfile(
            remote / url.split("/run/", 1)[1], destination
        ),
    )
    args = SimpleNamespace(root=root, runs=[run], manifest=tmp_path / "verified.json")
    return args, remote, checkpoints, tmp_path / "pruned.jsonl"


def test_failed_verification_leaves_no_manifest(verified_run):
    args, remote, checkpoints, receipt = verified_run
    (remote / checkpoints[-1].relative_to(args.runs[0])).write_bytes(b"modified")
    with pytest.raises(AssertionError, match="Content mismatch"):
        bucket.verify(args)
    assert not args.manifest.exists()
    with pytest.raises(FileNotFoundError):
        prune_verified.prune(args.runs[0], args.manifest, receipt)
    assert all(p.exists() for p in checkpoints)


@pytest.mark.parametrize("invalid", ["replacement", "wrong-prefix", "legacy-log"])
def test_prune_checks_every_checkpoint_before_deleting(verified_run, invalid):
    args, _, checkpoints, receipt = verified_run
    bucket.verify(args)
    if invalid == "replacement":
        checkpoints[-1].write_bytes(b"modified")
    elif invalid == "wrong-prefix":
        write(args.manifest, json.loads(args.manifest.read_text()) | {"run": "other"})
    else:
        args.manifest.write_text("verified training/pace_ice/run: 3 files, 16 bytes")
    with pytest.raises((AssertionError, json.JSONDecodeError)):
        prune_verified.prune(args.runs[0], args.manifest, receipt)
    assert all(p.exists() for p in checkpoints)
    assert not receipt.exists()


def test_prune_can_resume_after_unlink_before_receipt(verified_run, monkeypatch):
    args, _, checkpoints, receipt = verified_run
    bucket.verify(args)
    with monkeypatch.context() as patch:

        def interrupt(directory):
            raise InterruptedError(directory)

        patch.setattr(prune_verified, "sync_directory", interrupt)
        with pytest.raises(InterruptedError):
            prune_verified.prune(args.runs[0], args.manifest, receipt)
    assert not checkpoints[0].exists() and checkpoints[1].exists()
    assert not receipt.exists()

    for _ in range(2):
        prune_verified.prune(args.runs[0], args.manifest, receipt)
    assert not any(p.exists() for p in checkpoints)
    assert (args.runs[0] / "COMPLETE").exists()
    rows = [json.loads(line) for line in receipt.read_text().splitlines()]
    assert [Path(row["path"]).name for row in rows] == [p.name for p in checkpoints]


@pytest.mark.parametrize("failure", ["push", "verify"])
def test_archive_retry_after_allocation_disappears(tmp_path, monkeypatch, failure):
    source = tmp_path / "node-local"
    attempt = source / "attempt-0000"
    checkpoints = attempt / "checkpoints"
    checkpoints.mkdir(parents=True)
    result = tmp_path / "results/training/pace_ice/sweep"
    result.parent.mkdir(parents=True)
    stage = tmp_path / "durable"
    stage.mkdir()
    frozen = checkpoints / bucket.FROZEN_BLOB
    critic = checkpoints / "critic-1.pt"
    torch.save({"policy": {"base": torch.tensor(1)}, "reference": {}}, frozen)
    torch.save({"critic": {}, "critic_optimizer": {}}, critic)

    def proof(path):
        return {"path": str(path), "sha256": bucket.file_sha256(path)}

    path = checkpoints / "iteration-1.pt"
    torch.save(
        {
            "format_version": 2,
            "model_identity": ["lora"],
            "frozen": proof(frozen),
            "critic_blob": proof(critic),
            "policy": {"adapter": torch.tensor(2)},
        },
        path,
    )
    checkpoint = proof(path)
    selection = write(
        attempt / "selection-frozen.json", {"best": {"checkpoint": checkpoint}}
    )
    evaluation = write(source / "result.json", {"accuracy": 0.75})
    write(
        source / "test-complete.json",
        {
            "protocol": {"rounds": 16},
            "selection": str(selection),
            "selection_sha256": bucket.file_sha256(selection),
            "result": str(evaluation),
            "result_sha256": bucket.file_sha256(evaluation),
            "checkpoint_sha256": checkpoint["sha256"],
        },
    )
    remote = {}
    calls = []

    def transfer(action, args):
        calls.append(action)
        pending, prefix = bucket.targets(args)[0]
        assert prefix == "training/pace_ice/sweep"
        files = {p: (pending / p).read_bytes() for p in bucket.local_files(pending)}
        assert not (result / "ARCHIVE_VERIFIED").exists()
        if calls.count(action) == 1 and action == failure:
            raise OSError(failure)
        if action == "push":
            remote.update(files)
        else:
            assert remote == files

    monkeypatch.setattr(bucket, "push", lambda args: transfer("push", args))
    monkeypatch.setattr(bucket, "verify", lambda args: transfer("verify", args))
    with pytest.raises(OSError, match=failure):
        node.archive(result, stage, source)
    shutil.rmtree(source)

    assert not (result / "ARCHIVE_VERIFIED").exists()
    pointer = json.loads((result / "test-complete.json").read_text())
    assert json.loads(Path(pointer["result"]).read_text())["accuracy"] == 0.75
    pending = stage / "training/pace_ice/sweep"
    state = node.selected_state(pending, source, checkpoint)
    policy, _ = checkpoint_models(state)
    assert policy == {"base": torch.tensor(1), "adapter": torch.tensor(2)}
    assert Path(state["critic_blob"]["path"]).is_file()
    node.archive(result, stage)
    assert (result / "ARCHIVE_VERIFIED").is_file() and not pending.exists()
    assert (result / "COMPLETE").is_file()
    assert calls[-2:] == ["push", "verify"]
    before = calls.copy()
    node.archive(result, stage)
    assert calls == before
