"""Render Table 3 means and the underlying per-condition CSV."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import yaml


HERE = Path(__file__).resolve().parent
METHODS = {
    "DP_cached": "Cached DP", "LFA_cached": "Cached LFA", "DP": "Uncached DP",
    "LFA": "Uncached LFA", "DPLCLIP": "DPLCLIP", "QLoRA": "QLoRA",
}
DATASETS = ("PACS", "DomainNet")
METRICS = {
    "extraction_seconds": "Extraction (s)",
    "cache_mib": "Cache (MiB)",
    "training_peak_mib": "Peak GPU memory (MiB)",
    "training_seconds": "Training (s)",
}


def read_runs(work):
    runs = defaultdict(list)
    configs = {}
    for path in sorted((work / "runs").glob("*/*/*/result.json")):
        result = json.loads(path.read_text())
        workload = result["workload"]
        dataset = workload["dataset"]
        method = workload["method"]
        if dataset not in DATASETS or method not in METHODS:
            continue
        comparison = (
            workload["config"], workload["dataset_sha256"],
            result["provenance"]["source_sha256"], result["provenance"]["gpu"],
        )
        if configs.setdefault(dataset, comparison) != comparison:
            raise ValueError(f"Results use different settings, data, source, or GPUs for {dataset}")
        runs[dataset, method].append(result)
    return runs


def samples(runs, metric):
    if metric in ("extraction_seconds", "cache_mib"):
        return [run["extraction"]["seconds" if metric == "extraction_seconds" else "bytes"] /
                (1 if metric == "extraction_seconds" else 1024**2)
                for run in runs if run["extraction"] is not None]
    return [run[metric] for run in runs]


def label(value, metric, dataset):
    if value is None:
        return "—"
    if metric == "trainable_parameters":
        return f"{value / 1000:,.0f}K"
    if metric == "cache_mib" and dataset == "DomainNet":
        return f"{value / 1024:.2f} GiB"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    work = args.work_dir
    runs = read_runs(work)
    if not runs:
        raise SystemExit("No PACS or DomainNet results found")
    reference = yaml.safe_load((HERE / "reference.yaml").read_text())
    rows = []
    headings = ["Metric", "Dataset", *METHODS.values()]
    table = ["| " + " | ".join(headings) + " |", "| --- | --- | " + " | ".join(["---:"] * len(METHODS)) + " |"]
    lines = [("Trainable parameters", "All", "trainable_parameters", reference["trainable_parameters"])]
    lines += [(METRICS[metric], dataset, metric, reference[dataset][metric])
              for metric in METRICS for dataset in DATASETS]
    for heading, dataset, metric, paper_values in lines:
        cells = [heading, dataset]
        for method, published in zip(METHODS, paper_values):
            cell_runs = runs[dataset, method] if dataset != "All" else [
                run for name in DATASETS for run in runs[name, method]
            ]
            measured = samples(cell_runs, metric)
            average = mean(measured) if measured else None
            rows.append({
                "dataset": dataset, "method": method, "metric": metric, "runs": len(measured),
                "mean": average, "sd": stdev(measured) if len(measured) > 1 else None, "paper": published,
            })
            if published is None:
                cells.append("—")
            else:
                cells.append(f"{label(average, metric, dataset)} ({label(published, metric, dataset)})")
        table.append("| " + " | ".join(cells) + " |")
    counts = [f"{dataset}/{method}={len(runs[dataset, method])}" for dataset in DATASETS for method in METHODS]
    steps = sorted({run["workload"]["config"]["steps"] for cell in runs.values() for run in cell})
    step_counts = ", ".join(str(count) for count in steps)
    markdown = (
        "# Pattern Recognition 2026 Table 3\n\n"
        "Cells show the measured mean followed by the paper value in parentheses. "
        "DomainNet cache sizes are shown in GiB. The CSV stores cache sizes in MiB.\n\n"
        f"Measured training steps: {step_counts}. Paper training steps: 300.\n\n"
        + "\n".join(table) + "\n\n"
        + "Completed runs per condition: " + ", ".join(counts) + ".\n"
    )
    (work / "table3.md").write_text(markdown)
    with (work / "table3.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(markdown)


if __name__ == "__main__":
    main()
