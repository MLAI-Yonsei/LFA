"""Measure the fixed-step DomainBed adaptation workload in Pattern Recognition 2026 Table 3."""

import argparse
import contextlib
import gc
import hashlib
import json
import math
import platform
import random
import subprocess
import time
import traceback
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import clip
import numpy as np
import torch
import yaml
from clip.clip import _transform
from domainbed import algorithms, hparams_registry
from domainbed.lib.misc import seed_hash
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import ImageFolder

from .assets import CLIP_SHA, HF_CLIP_SHA, sha256, verify_sha


REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MIB = 1024**2
DATASETS = {
    "VLCS": ("VLCS", 10729, "Caltech101"),
    "PACS": ("PACS", 9991, "art_painting"),
    "OfficeHome": ("office_home", 15588, "Art"),
    "TerraIncognita": ("terra_incognita", 24788, "location_100"),
    "DomainNet": ("domain_net", 586575, "clipart"),
}
METHODS = {
    "DP_cached": ("LPCLIP", 655360),
    "LFA_cached": ("CLIP_LFA", 2490368),
    "DP": ("LPCLIP", 655360),
    "LFA": ("CLIP_LFA", 2490368),
    "DPLCLIP": ("DPLCLIP", 4727808),
    "QLoRA": ("CLIP_QLoRA", 491520),
}


def save_json(path, payload):
    temporary = path.with_suffix(".writing")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class Images(Dataset):
    def __init__(self, assets, dataset):
        directory, expected_count, expected_first = DATASETS[dataset]
        root = assets / "data" / directory
        self.domains = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
        folders = [ImageFolder(root / domain, allow_empty=True) for domain in self.domains]
        self.classes = sorted({label for folder in folders for label in folder.classes})
        labels = {name: index for index, name in enumerate(self.classes)}
        self.rows = []
        self.ranges = []
        fingerprint = hashlib.sha256()
        for folder in folders:
            start = len(self.rows)
            for path, label in folder.samples:
                relative = Path(path).relative_to(root).as_posix()
                category = labels[folder.classes[label]]
                self.rows.append((path, category, relative))
                fingerprint.update(f"{relative}\t{category}\n".encode())
            self.ranges.append(range(start, len(self.rows)))
        if not folders or self.domains[0].lower() != expected_first.lower() or len(self.rows) != expected_count:
            raise ValueError(f"{dataset}: unexpected domains or image count ({self.domains}, {len(self.rows)})")
        self.fingerprint = fingerprint.hexdigest()
        self.transform = _transform(224)
        self.loader = folders[0].loader

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label, relative = self.rows[index]
        return self.transform(self.loader(path)), label, relative


class CachedLP(algorithms.LPCLIP):
    def encode_image(self, features, feature_paths=None):
        return features


class CachedLFA(algorithms.CLIP_LFA):
    def encode_image(self, features, feature_paths=None):
        return features.transpose(0, 1)


def extract(images, output, checkpoint, all_layers, config):
    cache_file, report_file = output / "features.npy", output / "extraction.json"
    inputs = {
        "dataset_sha256": images.fingerprint,
        "checkpoint_sha256": CLIP_SHA,
        "layers": 12 if all_layers else 1,
        "batch_size": config["feature_batch"],
        "workers": config["feature_workers"],
    }
    if cache_file.exists() and report_file.exists():
        report = json.loads(report_file.read_text())
        if report["inputs"] != inputs or report["bytes"] != cache_file.stat().st_size:
            raise ValueError(f"Cache does not match the requested inputs: {output}")
        return cache_file, report

    clip_model, _ = clip.load(str(checkpoint), device="cuda")
    clip_model.float().eval().requires_grad_(False)
    captured = []

    def save_cls(_module, _inputs, residual):
        captured.append(residual[0].clone())

    blocks = clip_model.visual.transformer.resblocks
    hooks = [block.register_forward_hook(save_cls) for block in (list(blocks) if all_layers else [blocks[-1]])]
    temporary = cache_file.with_suffix(".writing")
    shape = (len(images), 12, 768) if all_layers else (len(images), 768)
    features = np.lib.format.open_memmap(temporary, mode="w+", dtype="float32", shape=shape)
    loader = DataLoader(images, batch_size=config["feature_batch"], num_workers=config["feature_workers"], pin_memory=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    cursor = 0
    with torch.no_grad():
        for x, _, _ in loader:
            captured.clear()
            clip_model.encode_image(x.cuda(non_blocking=True))
            cls = torch.stack(captured, dim=1) if all_layers else captured[0]
            batch = clip_model.visual.ln_post(cls).cpu().numpy()
            features[cursor:cursor + len(batch)] = batch
            cursor += len(batch)
    features.flush()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    del features
    for handle in hooks:
        handle.remove()
    if cursor != len(images):
        raise ValueError(f"Extracted {cursor} of {len(images)} images")
    temporary.replace(cache_file)
    report = {"inputs": inputs, "seconds": elapsed, "bytes": cache_file.stat().st_size}
    save_json(report_file, report)
    return cache_file, report


def training_batches(images, features, config, seed):
    size = config["batch_per_domain"]
    selections = []
    for env, rows in enumerate(images.ranges):
        if env == config["test_env"]:
            continue
        rng = np.random.RandomState(seed_hash(seed, env))
        shuffled = rng.permutation(np.asarray(rows))
        source = shuffled[math.floor(config["holdout_fraction"] * len(shuffled)):]
        selections.append(rng.choice(source, (config["steps"], size), replace=True))
    if features is None:
        loaders = [
            DataLoader(Subset(images, rows.flatten().tolist()), batch_size=size,
                       num_workers=config["train_workers_per_domain"], pin_memory=True)
            for rows in selections
        ]
        yield from zip(*loaders)
    else:
        labels = np.asarray([label for _, label, _ in images.rows], dtype=np.int64)
        paths = [path for _, _, path in images.rows]
        for indices in zip(*selections):
            yield [
                (torch.from_numpy(features[rows]), torch.from_numpy(labels[rows]), [paths[index] for index in rows])
                for rows in indices
            ]


def train(dataset, method, seed, images, assets, output, config):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    name, expected_params = METHODS[method]
    checkpoint = assets / "weights/ViT-B-16.pt"
    cached = method.endswith("_cached")
    extraction = features = None
    if cached:
        cache_file, extraction = extract(images, output, checkpoint, method == "LFA_cached", config)
        features = np.load(cache_file, mmap_mode="r")
        torch.manual_seed(seed)
    algorithm = {"DP_cached": CachedLP, "LFA_cached": CachedLFA}.get(method)
    if algorithm is None:
        algorithm = algorithms.get_algorithm_class(name)
    hparams = hparams_registry.default_hparams(name, dataset)
    hparams.update(config["optimizer"],
                   clip_backbone=str(checkpoint), class_names=images.classes, domain_name=images.domains,
                   test_envs=[config["test_env"]], batch_size=config["batch_per_domain"], rank=None,
                   activate_layer_lpclip=-1, feature_store_dir=None,
                   qlora_model=str(assets / "weights/hf-vit-b16"), qlora_attention="sdpa")
    model = algorithm((3, 224, 224), len(images.classes), len(images.domains) - 1, hparams).cuda()
    if cached:
        model.clip_model = None
        model.visual_feature_buffer.clear()
        if method == "LFA_cached" and not config["retain_lfa_text_buffers"]:
            model.textual_feature_buffer.clear()
        for group in model.optimizer.param_groups:
            group["params"] = [p for p in group["params"] if p.requires_grad]
        torch.cuda.empty_cache()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable != expected_params:
        raise ValueError(f"{method}: expected {expected_params} trainable parameters, got {trainable}")

    model.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    resident_bytes = torch.cuda.memory_allocated()
    started = time.perf_counter()
    losses = []
    for step, batch in enumerate(training_batches(images, features, config, seed), 1):
        loss = model.update(batch)["loss"]
        if not math.isfinite(loss):
            raise ValueError(f"Non-finite loss at step {step}: {loss}")
        losses.append(loss)
        if step % 100 == 0 or step == config["steps"]:
            print(f"Step {step}/{config['steps']} loss={loss:.6f}", flush=True)
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - started
    peak_bytes = torch.cuda.max_memory_allocated()
    if len(losses) != config["steps"]:
        raise ValueError(f"Expected {config['steps']} updates, got {len(losses)}")
    buffers = getattr(model, "textual_feature_buffer", [])
    return {
        "hparams": {key: value for key, value in hparams.items() if key not in ("clip_backbone", "qlora_model")},
        "trainable_parameters": trainable,
        "training_seconds": train_seconds,
        "training_resident_mib": resident_bytes / MIB,
        "training_peak_mib": peak_bytes / MIB,
        "text_buffer_mib": sum(t.numel() * t.element_size() for t in buffers) / MIB,
        "extraction": extraction,
        "losses": losses,
    }


def provenance(weights):
    commands = {
        "git_commit": ["git", "rev-parse", "HEAD"],
        "git_status": ["git", "status", "--porcelain"],
        "nvidia_driver": ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
    }
    values = {
        name: subprocess.check_output(command, cwd=REPO, text=True).strip()
        for name, command in commands.items()
    }
    files = list(HERE.glob("*.py")) + [HERE / "run.sh", HERE / "requirements.txt"]
    files += [
        REPO / "domain_generalization/domainbed" / path
        for path in ("algorithms.py", "hparams_registry.py", "lib/misc.py", "misc/domain_net_duplicates.txt")
    ]
    return {
        **values,
        "source_sha256": {path.relative_to(REPO).as_posix(): sha256(path) for path in sorted(files)},
        "weights_sha256": weights,
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "torchvision", "transformers", "peft", "bitsandbytes", "numpy", "Pillow")},
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(),
        "visible_gpus": torch.cuda.device_count(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "config.yaml")
    parser.add_argument("--assets-dir", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    datasets = args.datasets or config["datasets"]
    methods = args.methods or config["methods"]
    seeds = args.seeds or config["seeds"]
    assets = args.assets_dir.resolve()
    work = args.work_dir.resolve()
    weights = {"ViT-B-16.pt": verify_sha(assets / "weights/ViT-B-16.pt", CLIP_SHA)}
    if "QLoRA" in methods:
        weights["hf-vit-b16/pytorch_model.bin"] = verify_sha(assets / "weights/hf-vit-b16/pytorch_model.bin", HF_CLIP_SHA)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    recorded = provenance(weights)
    for dataset in datasets:
        images = Images(assets, dataset)
        for seed in seeds:
            for method in methods:
                output = work / "runs" / dataset / f"seed{seed}" / method
                output.mkdir(parents=True, exist_ok=True)
                result_path = output / "result.json"
                workload = {
                    "dataset": dataset, "seed": seed, "method": method, "config": config,
                    "dataset_sha256": images.fingerprint, "target_domain": images.domains[config["test_env"]],
                    "domain_counts": dict(zip(images.domains, map(len, images.ranges))),
                }
                if result_path.exists():
                    prior = json.loads(result_path.read_text())
                    if (prior["workload"] != workload
                            or prior["provenance"]["source_sha256"] != recorded["source_sha256"]):
                        raise ValueError(f"Existing result uses different settings: {result_path}")
                    print(f"Returning existing result {result_path}", flush=True)
                    continue
                print(f"Starting {dataset} {method} seed={seed}", flush=True)
                # Native CLIP hooks can hold a model in a reference cycle.
                gc.collect()
                torch.cuda.empty_cache()
                with (output / "run.log").open("a", buffering=1) as log:
                    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        print(datetime.now(timezone.utc).isoformat())
                        print(json.dumps(workload, indent=2))
                        print(json.dumps(recorded, indent=2))
                        try:
                            metrics = train(dataset, method, seed, images, assets, output, config)
                        except Exception:
                            traceback.print_exc(file=log)
                            raise
                        print(json.dumps({key: value for key, value in metrics.items() if key != "losses"}, indent=2))
                save_json(result_path, {"workload": workload, "provenance": recorded, **metrics})
                print(f"Saved {result_path}", flush=True)


if __name__ == "__main__":
    main()
