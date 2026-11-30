"""Recreate the ten SiM support draws from an ordered, disjoint train/test pool."""
import argparse
from pathlib import Path

import numpy as np

from .io import digest, read_json, validate_manifest, write_json


def make_draws(pool, shots=16, draws=10, base_seed=1):
    if digest(pool['train']) != pool['train_hash'] or digest(pool['test']) != pool['test_order_hash']:
        raise ValueError('Pool hash mismatch')
    labels = np.array([r[1] for r in pool['train']])
    rng = np.random.default_rng(base_seed)
    for draw in range(1, draws + 1):
        shots_seed = int(rng.integers(0, 10000))
        srng = np.random.default_rng(shots_seed)
        indices = np.concatenate([
            np.where(labels == c)[0][srng.choice(int((labels == c).sum()), shots, replace=False)]
            for c in range(len(pool['class_names']))])
        support = [pool['train'][int(i)] for i in indices]
        yield validate_manifest(dict(dataset=pool['dataset'], seed=draw, shots=shots,
                  support=support, support_hash=digest(support), test=pool['test'],
                  test_order_hash=pool['test_order_hash'], class_names=pool['class_names'],
                  shots_seed=shots_seed, base_seed=base_seed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pool', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--shots', type=int, default=16)
    p.add_argument('--draws', type=int, default=10)
    p.add_argument('--base-seed', type=int, default=1)
    a = p.parse_args()
    if min(a.shots, a.draws) < 1:
        p.error('shots and draws must be positive')
    for m in make_draws(read_json(a.pool), a.shots, a.draws, a.base_seed):
        path = a.output / f"sim_support_{m['dataset']}_draw{m['seed']}.json"
        if path.exists() and read_json(path) != m:
            raise ValueError(f'Refusing to replace a different manifest: {path}')
        write_json(path, m)
        print(path)


if __name__ == '__main__':
    main()
