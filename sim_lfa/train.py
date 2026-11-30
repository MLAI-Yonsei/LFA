"""SiM baseline and joint SiM+LFA; optional final ridge is reported separately."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .head import CachedLFA, ridge
from .text_last import TextLastLFA
from .io import (digest, read_json, restore_rng, rng_state, save, seed_all,
                 sha256, validate_manifest, write_json)


def fit_baseline(cache, manifest, device, lambda_reg=.1):
    """Match the historical fp16 CLIP similarities -> CPU fp32 ridge recipe."""
    index = {r[0]: i for i, r in enumerate(cache['rows'])}
    for row in manifest['support'] + manifest['test']:
        if cache['rows'][index[row[0]]] != row:
            raise ValueError('Baseline cache label/order mismatch')
    source = cache['source_weights'].to(device)
    source = (source / source.norm(dim=-1, keepdim=True)).t()
    si = torch.tensor([index[r[0]] for r in manifest['support']])
    h = cache['features_half']
    R = (h[si].to(device) @ source).cpu().float()
    y = torch.tensor([r[1] for r in manifest['support']])
    # The historical plain-SiM script used four CPU threads. The LFA script
    # used two; keep this distinction because the ridge solve is sensitive
    # to fp32 reduction order.
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        W, residual = ridge(R, y, len(manifest['class_names']), lambda_reg)
    finally:
        torch.set_num_threads(previous_threads)
    pred = []
    ti = torch.tensor([index[r[0]] for r in manifest['test']])
    for idx in ti.split(2000):
        # Retain historical operation order/precision (positive factor 100).
        pred.append(((100 * h[idx].to(device) @ source) @ W.half().to(device)).argmax(1).cpu())
    return W, torch.cat(pred).numpy(), residual


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--features', type=Path, help='Directory containing layers.npy and rows.json')
    p.add_argument('--source', type=Path, help='source.pt from sim_lfa.cache')
    initial = p.add_mutually_exclusive_group(required=True)
    initial.add_argument('--sim-features', type=Path, help='Original CLIP final.pt cache; used to initialize ridge')
    initial.add_argument('--baseline', type=Path, help='Alternatively, saved W and support_hash from the same support')
    p.add_argument('--variant', choices=['sim', 'full', 'last', 'text_last'], required=True)
    p.add_argument('--refit', choices=['both', 'none'], default='both')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--limit-epochs', type=int, default=0, help='Train at most this many more epochs, save, then exit')
    p.add_argument('--lr', type=float, default=5e-6)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--eval-batch-size', type=int, default=64)
    p.add_argument('--lambda-reg', type=float, default=.1)
    a = p.parse_args()
    if min(a.epochs, a.batch_size, a.eval_batch_size) < 1 or a.lambda_reg <= 0 or a.lr <= 0 or a.limit_epochs < 0:
        p.error('Invalid training hyperparameters')
    if not (a.baseline or a.sim_features) or (a.variant == 'sim' and not a.sim_features):
        p.error('Provide --sim-features, or --baseline for an LFA run')
    if a.variant != 'sim' and (not a.source or not a.features):
        p.error('LFA requires --features and --source')
    seed_all(1)
    device = torch.device(a.device)
    m = validate_manifest(read_json(a.manifest))
    a.output.mkdir(parents=True, exist_ok=True)
    # One process per output directory. flock also releases on interruption.
    import fcntl
    lock = (a.output / '.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    baseline_id = sha256(a.baseline or a.sim_features)
    if a.baseline:
        base = torch.load(a.baseline, map_location='cpu', weights_only=True)
        if base['support_hash'] != m['support_hash']:
            raise ValueError('Baseline was fitted on different support')
        W = base['W'].float()
    else:
        base_cache = torch.load(a.sim_features, map_location='cpu', weights_only=True)
        W, pred, residual = fit_baseline(base_cache, m, device, a.lambda_reg)
        y = np.array([r[1] for r in m['test']])
        baseline_result = dict(variant='sim', accuracy=float((pred == y).mean() * 100),
                               support_hash=m['support_hash'], test_order_hash=m['test_order_hash'],
                               ridge_residual=residual, feature_sha256=baseline_id)
        if (a.output / 'baseline_result.json').exists() and read_json(a.output / 'baseline_result.json') != baseline_result:
            raise ValueError('Output directory contains a different baseline run')
        write_json(a.output / 'baseline_result.json', baseline_result)
        save(a.output / 'baseline.pt', dict(W=W, support_hash=m['support_hash'], lambda_reg=a.lambda_reg))
        np.savez_compressed(a.output / 'baseline_predictions.npz', predictions=pred, labels=y)
        del base_cache
    if a.variant == 'sim':
        print(json.dumps(baseline_result), flush=True)
        return
    source = torch.load(a.source, map_location='cpu', weights_only=True)
    rows = read_json(a.features / 'rows.json')
    index = {r[0]: i for i, r in enumerate(rows)}
    if len(index) != len(rows):
        raise ValueError('Duplicate cache rows')
    for row in m['support'] + m['test']:
        if rows[index[row[0]]] != row:
            raise ValueError('Layer cache label/order mismatch')
    array = np.load(a.features / 'layers.npy', mmap_mode='r')
    if array.shape != (len(rows), 12, 768) or array.dtype != np.float32:
        raise ValueError('Expected float32 [N,12,768] layer cache')
    if source['text'].shape != (1000, 12, 512) or W.shape != (1000, len(m['class_names'])):
        raise ValueError('This implementation supports ViT-B/16 and 1000 source prompts')
    info = read_json(a.features / 'identity.json')
    if info['rows_hash'] != digest(rows):
        raise ValueError('Cache identity mismatch')
    ident = dict(variant=a.variant, dataset=m['dataset'], draw=m['seed'],
                 support_hash=m['support_hash'], test_order_hash=m['test_order_hash'],
                 feature_sha256=info['sha256'], source_sha256=sha256(a.source),
                 baseline_sha256=baseline_id, epochs=a.epochs, lr=a.lr,
                 batch_size=a.batch_size, lambda_reg=a.lambda_reg, dropout=.2, beta=.9,
                 head_sha256=sha256(Path(__file__).with_name('head.py')),
                 text_last_sha256=sha256(Path(__file__).with_name('text_last.py')))
    identity_path = a.output / 'identity.json'
    if identity_path.exists() and read_json(identity_path) != ident:
        raise ValueError('Output directory belongs to a different run; use a new directory')
    write_json(identity_path, ident)
    si = np.array([index[r[0]] for r in m['support']])
    ti = np.array([index[r[0]] for r in m['test']])
    images = torch.from_numpy(np.array(array[si], copy=True)).to(device)
    text = source['text'].to(device).float()
    labels = torch.tensor([r[1] for r in m['support']], device=device)
    seed_all(m['seed'])
    if a.variant == 'text_last':
        model = TextLastLFA(source['visual_projection'], source['text_projection'], W).to(device)
    else:
        model = CachedLFA(source['visual_projection'], source['text_projection'], W, a.variant).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, betas=(.9, .999), eps=1e-8, weight_decay=0.)
    checkpoint = a.output / 'joint.pt'
    start, history = 0, []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state['identity'] != ident:
            raise ValueError('Checkpoint identity mismatch')
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        restore_rng(state['rng'])
        start, history = state['epoch'], state['history']
    stop = min(a.epochs, start + a.limit_epochs) if a.limit_epochs else a.epochs
    for epoch in range(start, stop):
        model.train()
        order = torch.randperm(len(labels), device='cpu')
        began = time.time()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.int64)
        finite = torch.ones((), device=device, dtype=torch.bool)
        n = 0
        for step in range(0, len(order), a.batch_size):
            idx = order[step:step + a.batch_size].to(device)
            logits = model(images[idx], text)
            loss = F.cross_entropy(logits, labels[idx])
            finite.logical_and_(torch.isfinite(loss.detach()))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum.add_(loss.detach() * len(idx))
            correct.add_((logits.argmax(1) == labels[idx]).sum())
            n += len(idx)
        if n != len(labels) or not bool(finite):
            raise FloatingPointError('Invalid loss or incomplete epoch')
        record = dict(epoch=epoch + 1, loss=loss_sum.item() / n,
                      support_aug_accuracy=100 * correct.item() / n, seconds=time.time() - began)
        history.append(record)
        write_json(a.output / 'epochs.json', history)
        if (epoch + 1) % 5 == 0 or epoch + 1 == stop:
            save(checkpoint, dict(identity=ident, epoch=epoch + 1,
                 model={k: x.detach().cpu().clone() for k, x in model.state_dict().items()},
                 optimizer=opt.state_dict(), rng=rng_state(), history=history))
        print(json.dumps(record), flush=True)
    if a.limit_epochs and stop < a.epochs:
        return
    model.eval()
    with torch.inference_mode():
        prepared = model.prepare_text(text)
        weights = {'no_refit': model.W.detach()}
        if a.refit == 'both':
            R = torch.cat([model.similarities(x, text, prepared).cpu() for x in images.split(a.eval_batch_size)])
            refitted, residual = ridge(R, labels, len(m['class_names']), a.lambda_reg)
            weights['with_refit'] = refitted.to(device)
            save(a.output / 'refitted_ridge.pt', dict(W=refitted, identity=ident, ridge_residual=residual))
        predictions = {k: [] for k in weights}
        for offset in range(0, len(ti), a.eval_batch_size):
            x = torch.from_numpy(np.array(array[ti[offset:offset + a.eval_batch_size]], copy=True)).to(device)
            r = model.similarities(x, text, prepared)
            for key, w in weights.items():
                predictions[key].append((r @ w).argmax(1).cpu())
    predictions = {k: torch.cat(v).numpy() for k, v in predictions.items()}
    target = np.array([r[1] for r in m['test']])
    np.savez_compressed(a.output / 'predictions.npz', labels=target, **predictions)
    result = dict(identity=ident, total=len(target),
                  accuracy={k: float((v == target).mean() * 100) for k, v in predictions.items()},
                  selection='Final epoch; fixed ridge regularization; no test selection',
                  joint_checkpoint_sha256=sha256(checkpoint))
    write_json(a.output / 'result.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
