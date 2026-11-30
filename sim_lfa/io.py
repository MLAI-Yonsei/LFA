"""Portable file, split, and RNG utilities."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')


def rng_state():
    n = np.random.get_state()
    return dict(python=random.getstate(), numpy=[n[0], n[1].tolist(), *n[2:]],
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def validate_manifest(m):
    for key, hash_key in [('support', 'support_hash'), ('test', 'test_order_hash')]:
        if digest(m[key]) != m[hash_key]:
            raise ValueError(f'{key} hash mismatch')
        paths = [r[0] for r in m[key]]
        if len(paths) != len(set(paths)):
            raise ValueError(f'Duplicate images in {key}')
        for path, label, _ in m[key]:
            if Path(path).is_absolute() or '..' in Path(path).parts:
                raise ValueError('Image paths must be relative to the data root')
            if not 0 <= label < len(m['class_names']):
                raise ValueError('Invalid class label')
    if {r[0] for r in m['support']} & {r[0] for r in m['test']}:
        raise ValueError('Support/test overlap')
    counts = np.bincount([r[1] for r in m['support']], minlength=len(m['class_names']))
    if not np.all(counts == m['shots']):
        raise ValueError('Support must contain the requested shots for every class')
    return m
