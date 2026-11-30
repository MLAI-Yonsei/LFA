"""Evaluate a saved joint LFA classifier and, optionally, a saved refitted ridge."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .head import CachedLFA
from .text_last import TextLastLFA
from .io import digest, read_json, seed_all, sha256, validate_manifest, write_json


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--ridge', type=Path)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--features', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--variant', choices=['full', 'last', 'text_last'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--trusted-legacy-checkpoint', action='store_true',
                   help='Allow pickle loading only for your own old checkpoints with NumPy RNG state')
    a = p.parse_args()
    if a.batch_size < 1:
        p.error('batch-size must be positive')
    seed_all(1)
    m = validate_manifest(read_json(a.manifest))
    state = torch.load(a.checkpoint, map_location='cpu', weights_only=not a.trusted_legacy_checkpoint)
    ident = state['identity']
    for key, value in [('support_hash', m['support_hash']), ('test_order_hash', m['test_order_hash']),
                       ('variant', a.variant)]:
        if ident[key] != value:
            raise ValueError(f'Checkpoint {key} mismatch')
    rows = read_json(a.features / 'rows.json')
    info = read_json(a.features / 'identity.json')
    if info['rows_hash'] != digest(rows) or ident['feature_sha256'] != info['sha256']:
        raise ValueError('Checkpoint/cache mismatch')
    if ident['source_sha256'] != sha256(a.source):
        raise ValueError('Checkpoint/source mismatch')
    source = torch.load(a.source, map_location='cpu', weights_only=True)
    W = state['model']['W']
    model = (TextLastLFA(source['visual_projection'], source['text_projection'], W)
             if a.variant == 'text_last' else
             CachedLFA(source['visual_projection'], source['text_projection'], W, a.variant))
    model.load_state_dict(state['model'])
    model.to(a.device).eval()
    weights = {'no_refit': model.W}
    if a.ridge:
        refit = torch.load(a.ridge, map_location='cpu', weights_only=True)
        if refit['identity'] != ident:
            raise ValueError('Ridge/checkpoint mismatch')
        weights['with_refit'] = refit['W'].to(a.device)
    text = source['text'].to(a.device).float()
    prepared = model.prepare_text(text)
    index = {r[0]: i for i, r in enumerate(rows)}
    indices = [index[r[0]] for r in m['test']]
    if [rows[i] for i in indices] != m['test']:
        raise ValueError('Cache/test labels mismatch')
    array = np.load(a.features / 'layers.npy', mmap_mode='r')
    predictions = {k: [] for k in weights}
    for offset in range(0, len(indices), a.batch_size):
        x = torch.from_numpy(np.array(array[indices[offset:offset + a.batch_size]], copy=True)).to(a.device)
        r = model.similarities(x, text, prepared)
        for name, w in weights.items():
            predictions[name].append((r @ w).argmax(1).cpu())
    target = np.array([r[1] for r in m['test']])
    predictions = {k: torch.cat(v).numpy() for k, v in predictions.items()}
    a.output.mkdir(parents=True, exist_ok=True)
    if (a.output / 'result.json').exists() or (a.output / 'predictions.npz').exists():
        raise FileExistsError('Use a new evaluation output directory')
    np.savez_compressed(a.output / 'predictions.npz', labels=target, **predictions)
    result = dict(identity=ident, total=len(target), checkpoint_sha256=sha256(a.checkpoint),
                  accuracy={k: float((v == target).mean() * 100) for k, v in predictions.items()})
    write_json(a.output / 'result.json', result)
    print(result)


if __name__ == '__main__':
    main()
