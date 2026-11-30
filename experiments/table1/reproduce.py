"""Run DomainBed validation search, final training, and Table 1 aggregation."""

import argparse
import csv
import fcntl
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

import yaml

from domainbed import datasets, model_selection
from domainbed.lib.misc import seed_hash


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
IID = model_selection.IIDAccuracySelectionMethod


def write_json(path, data):
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def run(directory, stage, config, algorithm, dataset, target, trial, hparams_seed, overrides):
    search = stage == "search"
    spec = {
        "algorithm": algorithm,
        "dataset": dataset,
        "target": target,
        "trial_seed": trial,
        "hparams_seed": hparams_seed,
        "seed": seed_hash(dataset, algorithm, [target], hparams_seed, trial),
        "stage": stage,
        "steps": config[f"{stage}_steps"],
        "holdout_fraction": config["holdout_fraction"],
        "hparams": overrides,
    }
    if (directory / "done").exists():
        if json.loads((directory / "run.json").read_text()) != spec:
            raise ValueError(f"Saved run does not match the requested configuration: {directory}")
    else:
        if directory.exists() and any(directory.iterdir()):
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            directory.rename(directory.with_name(f"{directory.name}.interrupted-{timestamp}"))
        directory.mkdir(parents=True, exist_ok=True)
        write_json(directory / "run.json", spec)
        command = [
            sys.executable, "-m", "domainbed.scripts.train",
            "--output_dir", str(directory), "--data_dir", config["data_dir"],
            "--algorithm", algorithm, "--dataset", dataset,
            "--test_envs", str(target), "--trial_seed", str(trial),
            "--seed", str(spec["seed"]), "--hparams_seed", str(hparams_seed),
            "--holdout_fraction", str(spec["holdout_fraction"]), "--steps", str(spec["steps"]),
            "--find_hparams", str(int(search)), "--test_hparams", str(int(not search)),
            "--hparams", json.dumps(overrides),
        ]
        if search:
            command.append("--skip_model_save")
        print(f"Starting {stage}: {dataset} {algorithm} env={target} trial={trial} hparams={hparams_seed}", flush=True)
        with (directory / "launch.log").open("w") as log:
            subprocess.run(command, cwd=REPO / "domain_generalization", stdout=log, stderr=subprocess.STDOUT, check=True)
        if not (directory / "done").exists():
            raise RuntimeError(f"Training returned without a completion marker: {directory}")
    records = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()]
    chosen = max((IID._step_acc(record) for record in records), key=lambda row: row["val_acc"])
    return chosen


def report(work, results, config):
    fields = ("algorithm", "dataset", "held_out", "trial_seed", "hparams_seed", "validation_accuracy", "target_accuracy")
    with (work / "table1_trials.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    fields = ("algorithm", *config["datasets"], "Average")
    rows = []
    for algorithm in config["algorithms"]:
        row = {"algorithm": algorithm}
        for dataset in config["datasets"]:
            cells = [r["target_accuracy"] for r in results if r["algorithm"] == algorithm and r["dataset"] == dataset]
            expected = datasets.num_environments(dataset) * len(config["trial_seeds"])
            if len(cells) == expected:
                row[dataset] = 100 * mean(cells)
        if all(dataset in row for dataset in config["datasets"]):
            row["Average"] = mean(row[dataset] for dataset in config["datasets"])
        rows.append(row)
    with (work / "table1.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--assets-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--algorithms", nargs="+")
    args = parser.parse_args()
    assets = args.assets_dir.resolve()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    lock = (work / ".run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = yaml.safe_load(args.config.read_text())
    if args.datasets:
        config["datasets"] = args.datasets
    if args.algorithms:
        config["algorithms"] = args.algorithms
    if config["search_steps"] != 3001:
        raise ValueError("DomainBed find_hparams runs 3001 steps")
    config["data_dir"] = str(assets / "data")
    overrides = {
        "clip_backbone": str(assets / "weights/ViT-B-16.pt"),
        "qlora_model": str(assets / "weights/hf-vit-b16"),
        "qlora_attention": "sdpa",
    }
    source = {
        str(path.relative_to(REPO)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [Path(__file__), *sorted((REPO / "domain_generalization/domainbed").rglob("*.py"))]
    }
    protocol = {
        "config": config,
        "hparams": overrides,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "source_sha256": source,
        "environment": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True,
        ).strip(),
    }
    protocol_path = work / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError(f"Existing results use a different protocol: {protocol_path}")
    write_json(protocol_path, protocol)
    results = []
    for dataset in config["datasets"]:
        for algorithm in config["algorithms"]:
            for target in range(datasets.num_environments(dataset)):
                for trial in config["trial_seeds"]:
                    group = Path(dataset, algorithm, f"env{target}", f"trial{trial}")
                    inputs = overrides.copy()
                    if algorithm == "CLIP_QLoRA_LFA":
                        base = work / "final" / dataset / "CLIP_QLoRA" / f"env{target}" / f"trial{trial}"
                        checkpoint = base / "IID_best.pkl"
                        if not checkpoint.is_file():
                            raise FileNotFoundError(f"Required matched QLoRA checkpoint is missing: {checkpoint}")
                        inputs["qlora_checkpoint"] = str(checkpoint)
                    candidates = {}
                    for hparams_seed in config["hparams_seeds"]:
                        directory = work / "search" / group / f"hparams{hparams_seed}"
                        candidates[hparams_seed] = run(
                            directory, "search", config, algorithm, dataset, target, trial, hparams_seed, inputs,
                        )
                    chosen = max(candidates, key=lambda seed: candidates[seed]["val_acc"])
                    result = run(work / "final" / group, "final", config, algorithm, dataset, target, trial, chosen, inputs)
                    results.append({
                        "algorithm": algorithm, "dataset": dataset, "held_out": target,
                        "trial_seed": trial, "hparams_seed": chosen, "validation_accuracy": result["val_acc"],
                        "target_accuracy": result["test_acc"],
                    })
                    report(work, results, config)


if __name__ == "__main__":
    main()
