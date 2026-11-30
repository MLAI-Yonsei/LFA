"""Fetch and reuse a pinned upstream source tree for an experiment."""

import fcntl
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path


def checkout_source(name, url, commit):
    cache = Path(__file__).resolve().parents[2] / "work" / "third_party"
    cache.mkdir(parents=True, exist_ok=True)
    checkout = cache / f"{name}-{commit}"

    with (cache / f"{checkout.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not checkout.exists():
            with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=cache) as workspace:
                staging = Path(workspace) / name
                subprocess.run(["git", "init", "--quiet", str(staging)], check=True)
                subprocess.run(
                    ["git", "-C", str(staging), "fetch", "--quiet", "--depth=1", "--no-tags", url, commit],
                    check=True,
                )
                subprocess.run(
                    ["git", "-C", str(staging), "checkout", "--quiet", "--detach", commit],
                    check=True,
                )
                staging.rename(checkout)

        git = ["git", "-C", str(checkout)]
        revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(
            [*git, "status", "--porcelain", "--untracked-files=no"], text=True
        )
        if revision != commit or dirty:
            raise ValueError(f"Expected an unmodified checkout of {commit} at {checkout}")

    return checkout


def load_source_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise
    return module
