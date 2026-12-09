"""Collect the RhoMath GSM8K PPO–VinePPO rank interaction from verified held-out runs."""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean, stdev

from scripts.figures.collect_results_summary import ci, extract
from scripts.figures.print_results_tables import T_975_DF2
from scripts.remote_sync.hf_bucket_sync import BUCKET

ALGORITHMS = ("ppo", "vineppo")
RANKS = (1, 4, 16, 64, 256)
FIXED_LR = 1e-5
HISTORICAL_ARCHIVES = {
    "ppo": {42: "7293228", 43: "7298730", 44: "7298732"},
    "vineppo": {42: "7230112", 43: "7230164", 44: "7230236"},
}


def name(algorithm, rank, seed, lr):
    if rank == 16:
        if algorithm == "ppo":
            return f"handoff-rho-ppo-lora-critic-rank16-200-s{seed}-30"
        return f"handoff-rho-vineppo-200-s{seed}-03"
    wave = "vp37" if algorithm == "ppo" and rank != 1 and lr == FIXED_LR else "vp38"
    lr_tag = {FIXED_LR: "", 2e-6: "-lr2e6", 3e-5: "-lr3e5"}[lr]
    critic = "-critic-r16" if algorithm == "ppo" else ""
    return f"{wave}-rho-{algorithm}-actor-r{rank}{lr_tag}{critic}-s{seed}"


def points(values):
    return [100 * value for value in ci(values)]


def collect_cells(root, logs, submissions, entries):
    submitted = {job["requested_job"]: job for job in submissions}
    rows, outcomes = {}, {}
    for algorithm, rank, seed, lr in entries:
        run_name = name(algorithm, rank, seed, lr)
        run = root / run_name
        job = submitted.get(run_name)
        key = (algorithm, rank, seed, lr)
        row = rows[key] = {
            "algorithm": algorithm,
            "rank": rank,
            "seed": seed,
            "learning_rate": lr,
            "run": run_name,
            "status": "submitted" if job else "not_submitted",
            "slurm": [job["slurm_id"]] if job else [],
        }
        historical = rank == 16 or run_name.startswith("vp37-")
        if historical:
            assert (run / "COMPLETE").is_file(), run
        if not (run / "COMPLETE").is_file():
            continue
        marker = run / "ARCHIVE_VERIFIED"
        if rank != 16 and not marker.is_file():
            assert not historical, run
            row["status"] = "test_complete_archive_pending"
            continue
        if historical:
            if rank == 16:
                archive_job = HISTORICAL_ARCHIVES[algorithm][seed]
                (receipt,) = logs.glob(f"*-{archive_job}.out")
            else:
                (receipt,) = logs.glob(f"{run_name}-[0-9]*.out")
        else:
            assert job and json.loads(marker.read_text())["bucket"] == BUCKET, run
            receipt = Path(job["stdout"])
        pattern = rf"^verified training/pace_ice/{re.escape(run_name)}: (\d+) files, (\d+) bytes$"
        ((files, size),) = re.findall(pattern, receipt.read_text(), re.MULTILINE)
        record, scores = extract(run)
        pointer = json.loads((run / "test-complete.json").read_text())
        test_dir = Path(record["test_records_directory"])
        test_wandb = json.loads((test_dir / "wandb.json").read_text())["url"]
        selection = json.loads(Path(pointer["selection"]).read_text())
        assert selection["best"]["checkpoint"]["sha256"] == pointer["checkpoint_sha256"]
        (metadata_path,) = run.glob("attempt-*/metadata.json")
        metadata = json.loads(metadata_path.read_text())
        cli = metadata["cli"]
        expected = {
            "algorithm": algorithm,
            "seed": seed,
            "task": "gsm8k",
            "model_protocol": "rhomath",
            "dtype": "bfloat16",
            "finetuning": "lora",
            "backend": "vllm",
            "lora_rank": rank,
            "lora_alpha": 2 * rank,
            "learning_rate": lr,
            "lr_schedule": "constant",
            "kl_coef": 1e-4,
            "eval_seed": 42,
            "validation_rounds": 4,
            "num_iterations": 200,
            "prompts_per_iteration": 16,
            "num_samples": 8,
            "update_epochs": 2,
            "minibatch_size": 32,
            "microbatch_size": 4,
            "checkpoint_every": 25,
        }
        expected |= (
            {"critic_lora_rank": 16} if algorithm == "ppo" else {"mc_num_samples": 9}
        )
        assert all(cli[k] == v for k, v in expected.items()), (
            run,
            {k: (cli[k], v) for k, v in expected.items() if cli[k] != v},
        )
        assert (
            record["logged_iterations"] == 200
            and record["test_protocol"]["rounds"] == 16
        )
        assert record["wandb"] and not metadata["git"]["dirty"], run
        if job:
            assert metadata["git"]["commit"] == job["commit"] and record["slurm"] == [
                job["slurm_id"]
            ]
        outcomes[key] = scores, record["test_protocol"], record["test_dataset"]
        row.update(
            status="complete",
            selected=record["selection_iteration"],
            strict=points(scores.values()),
            training_hours=record["phase_seconds"]["iteration_seconds"] / 3600,
            checkpoint_seconds=record["phase_seconds"]["checkpoint_seconds"],
            primary_tokens=record["primary_tokens"],
            mc_tokens=record["mc_tokens"],
            slurm=record["slurm"],
            commit=metadata["git"]["commit"],
            wandb=record["wandb"],
            test_wandb=test_wandb,
            checkpoint_sha256=pointer["checkpoint_sha256"],
            selection_sha256=pointer["selection_sha256"],
            test_result_sha256=pointer["result_sha256"],
            archive={
                "uri": f"hf://buckets/{BUCKET}/training/pace_ice/{run_name}",
                "bytes": int(size),
                "files": int(files),
                "receipt": str(receipt),
                "slurm_id": receipt.stem.rsplit("-", 1)[1],
            },
        )

    return rows, outcomes


def paired_points(outcomes, *keys):
    if any(key not in outcomes for key in keys):
        return None
    control, protocol, dataset = outcomes[keys[0]]
    scores = []
    for key in keys:
        values, actual_protocol, actual_dataset = outcomes[key]
        assert values.keys() == control.keys() and (
            actual_protocol,
            actual_dataset,
        ) == (protocol, dataset)
        scores.append(values)
    return points(
        [
            sum(
                sign * values[question]
                for sign, values in zip(
                    (1, -1, -1, 1)[: len(scores)], scores, strict=True
                )
            )
            for question in control
        ]
    )


def collect(root, logs, submissions):
    entries = [
        (algorithm, rank, seed, lr)
        for algorithm in ALGORITHMS
        for rank, seed, lr in (
            *((rank, 42, FIXED_LR) for rank in RANKS),
            *((rank, seed, FIXED_LR) for seed in (43, 44) for rank in (1, 16)),
            (256, 42, 2e-6),
            (1, 42, 3e-5),
        )
    ]
    rows, outcomes = collect_cells(root, logs, submissions, entries)

    def paired(*keys):
        return paired_points(outcomes, *keys)

    for key, row in rows.items():
        algorithm, rank, seed, lr = key
        row["strict_delta_vs_rank16"] = paired(key, (algorithm, 16, seed, FIXED_LR))
        if lr != FIXED_LR:
            row["strict_delta_vs_fixed_lr"] = paired(
                key, (algorithm, rank, seed, FIXED_LR)
            )
    gaps = {
        rank: paired(("vineppo", rank, 42, FIXED_LR), ("ppo", rank, 42, FIXED_LR))
        for rank in RANKS
    }
    interaction = {
        seed: paired(
            ("vineppo", 1, seed, FIXED_LR),
            ("vineppo", 16, seed, FIXED_LR),
            ("ppo", 1, seed, FIXED_LR),
            ("ppo", 16, seed, FIXED_LR),
        )
        for seed in (42, 43, 44)
    }
    seed_ci = None
    if all(interaction.values()):
        effects = [estimate[0] for estimate in interaction.values()]
        center = mean(effects)
        radius = T_975_DF2 * stdev(effects) / len(effects) ** 0.5
        seed_ci = [center, center - radius, center + radius]

    def estimate(key):
        gap = rows[key]["strict_delta_vs_rank16"]
        return gap[0] if gap is not None else None

    rank1_gaps = [estimate((algorithm, 1, 42, FIXED_LR)) for algorithm in ALGORITHMS]
    rank256_gap = estimate(("vineppo", 256, 42, FIXED_LR))
    rank1_trigger = None if None in rank1_gaps else min(rank1_gaps) < -1.5
    rank256_trigger = None if rank256_gap is None else rank256_gap < -2
    for key, triggered in [
        ((algorithm, 1, 42, 3e-5), rank1_trigger) for algorithm in ALGORITHMS
    ] + [(("vineppo", 256, 42, 2e-6), rank256_trigger)]:
        row = rows[key]
        if triggered is False:
            assert row["status"] != "complete", row["run"]
            row["status"] = "skipped_threshold"
        elif triggered is None and row["slurm"]:
            assert row["status"] != "complete", row["run"]
            row["status"] = "submitted_conditional"
    return {
        "runs": list(rows.values()),
        "seed42_vineppo_minus_ppo": gaps,
        "interaction_by_seed": interaction,
        "interaction_three_seed_t_interval": seed_ci,
        "lr_control_triggers": {
            "both_rank1_lr3e5": rank1_trigger,
            "vineppo_rank256_lr2e6": rank256_trigger,
        },
    }


def save(data, output, stem="a2-actor-rank-interaction"):
    (output / f"{stem}.json").write_text(
        json.dumps(data, indent=2) + "\n"
    )
    rows = []
    for row in data["runs"]:
        flat = {}
        for key, value in row.items():
            if key.startswith("strict") and value is not None:
                flat.update(zip((key, key + "_low", key + "_high"), value, strict=True))
            elif key == "archive":
                flat.update({f"archive_{field}": val for field, val in value.items()})
            else:
                flat[key] = (
                    " ".join(map(str, value)) if isinstance(value, list) else value
                )
        rows.append(flat)
    with (output / f"{stem}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def plot(data, output):
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(5.6, 3.4), layout="constrained")
    for algorithm, label in (
        ("ppo", "PPO, rank-16 critic"),
        ("vineppo", "VinePPO, K=9"),
    ):
        rows = [
            row
            for row in data["runs"]
            if (row["algorithm"], row["seed"], row["learning_rate"], row["status"])
            == (algorithm, 42, FIXED_LR, "complete")
        ]
        center, lo, hi = zip(*(row["strict"] for row in rows), strict=True)
        axis.errorbar(
            [row["rank"] for row in rows],
            center,
            yerr=[
                [c - l for c, l in zip(center, lo)],
                [h - c for h, c in zip(hi, center)],
            ],
            label=label,
            marker="o",
            capsize=3,
            linestyle="none",
        )
    axis.set_xscale("log", base=4)
    axis.set_xticks(RANKS, RANKS)
    axis.set(
        xlabel="Actor LoRA rank",
        ylabel="Strict held-out Pass@1 (%)",
        title="RhoMath 1.1B GSM8K · 200 × 128 · seed 42",
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("historical_slurm_logs", type=Path)
    parser.add_argument("submissions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    data = collect(
        args.runs.resolve(strict=True),
        args.historical_slurm_logs,
        json.loads(args.submissions.read_text()),
    )
    save(data, args.output)
    if args.plot:
        plot(data, args.output / "a2-actor-rank-interaction.pdf")


if __name__ == "__main__":
    main()
