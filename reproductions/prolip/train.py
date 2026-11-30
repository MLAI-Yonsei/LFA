"""Reproducible ProLIP runner: official model/transforms, LFA/Dassl support sampling."""
import argparse
import fcntl
import copy
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

from few_shot.trainers.upstream import checkout_source, load_source_module
from reproductions.paths import REPO, RUN_ROOT, CHECKPOINT
ROOT = RUN_ROOT / 'prolip'
SOURCE_COMMIT = 'b43e795cbf0b53a9b0aa83cf4f47d9755896ba6f'
import numpy as np
import torch
import torchvision.transforms as T
from torch import nn
from torch.nn import functional as F

CLASSES = {'caltech101': 100, 'oxford_pets': 37, 'stanford_cars': 196,
           'oxford_flowers': 102, 'food101': 101, 'fgvc': 100, 'sun397': 397,
           'dtd': 47, 'eurosat': 10, 'ucf101': 101}

def load_upstream():
    source = checkout_source('ProLIP', 'https://github.com/astra-vision/ProLIP.git', SOURCE_COMMIT)
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

    import clip
    from datasets import build_dataset
    from datasets.utils import build_data_loader
    from utils import clip_classifier

    utilities = load_source_module('_lfa_prolip_utils', source / 'methods' / 'utils.py')
    return clip, build_dataset, build_data_loader, utilities.compute_image_features, clip_classifier

def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp'); tmp.write_text(json.dumps(data, indent=2)); tmp.replace(path)

def atomic_torch(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp'); torch.save(data, tmp); tmp.replace(path)

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def describe(items):
    return [[str(Path(x.impath).relative_to(ROOT / 'data')), x.label, x.classname] for x in items]

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state()}

def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch']); torch.cuda.set_rng_state(state['cuda'])

def train_projection(initial, views, labels, text, epochs=300, lr=1e-5, lmda=1/16, callback=None):
    # Same view cycle, dtype, objective, optimizer and update count as upstream methods/ProLIP.py.
    weight = nn.Parameter(initial.detach().clone())
    anchor = initial.detach().clone()
    optimizer = torch.optim.Adam([weight], lr=lr, eps=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    history = []
    for epoch in range(epochs):
        view = (epoch + 1) % len(views)
        features = F.normalize(views[view] @ weight, dim=-1)
        logits = 100.0 * features @ text
        ce = F.cross_entropy(logits, labels)
        reg = F.mse_loss(weight.reshape(-1), anchor.reshape(-1), reduction='sum')
        loss = ce + lmda * reg
        if not torch.isfinite(loss): raise RuntimeError(f'Non-finite loss at epoch {epoch}')
        optimizer.zero_grad(); loss.backward(); optimizer.step(); scheduler.step()
        history.append({'epoch': epoch + 1, 'view': view, 'ce': ce.item(), 'reg': reg.item(), 'loss': loss.item()})
        if callback and ((epoch + 1) % 50 == 0 or epoch + 1 == epochs): callback(epoch + 1)
    return weight.detach(), history

def main():
    p = argparse.ArgumentParser(); p.add_argument('--dataset', required=True, choices=CLASSES); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--smoke', action='store_true'); args = p.parse_args()
    torch.set_num_threads(4); torch.set_num_interop_threads(2)
    torch.backends.cudnn.benchmark = False
    views_count = 3 if args.smoke else 300
    epochs = 3 if args.smoke else 300
    tag = f'{args.dataset}_seed{args.seed}' + ('_smoke' if args.smoke else '')
    run_lock = open(ROOT / 'manifests' / f'{tag}.lock', 'w')
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    result_path = ROOT / 'results' / f'{tag}.json'
    if result_path.exists() and json.loads(result_path.read_text()).get('state') == 'complete': return
    clip, build_dataset, build_data_loader, compute_image_features, clip_classifier = load_upstream()
    status_path = ROOT / 'manifests' / f'run_{tag}.json'
    start = time.time()
    def status(stage, **kw):
        d = {'dataset': args.dataset, 'seed': args.seed, 'stage': stage, 'pid': os.getpid(),
             'physical_gpu': os.environ.get('CUDA_VISIBLE_DEVICES', 'default'), 'updated': time.time(), 'started': start, **kw}
        atomic_json(status_path, d); print(json.dumps(d), flush=True)
    status('loading')
    seed_all(1)
    _, model, preprocess = clip.load(str(CHECKPOINT))
    model.eval()
    for param in model.parameters(): param.requires_grad_(False)
    dataset = build_dataset(args.dataset, 'all', str(ROOT / 'data'))
    assert dataset.num_classes == CLASSES[args.dataset]
    splits = {'train': describe(dataset.train_x), 'val': describe(dataset.val), 'test': describe(dataset.test)}
    sets = {k: {x[0] for x in items} for k, items in splits.items()}
    assert not sets['train'] & sets['test'] and not sets['val'] & sets['test'] and not sets['train'] & sets['val']
    for items in (dataset.train_x, dataset.val, dataset.test):
        for item in items:
            if not Path(item.impath).is_file(): raise FileNotFoundError(item.impath)
    seed_all(args.seed)
    # LFA/Dassl uses repeat=False, random.sample within classes in input order.
    support = dataset.generate_fewshot_dataset(dataset.train_x, num_shots=16, repeat=False)
    validation = dataset.generate_fewshot_dataset(dataset.val, num_shots=4, repeat=False)
    counts = Counter(x.label for x in support)
    assert len(counts) == dataset.num_classes and min(counts.values()) == max(counts.values()) == 16, counts
    manifest = {'dataset': args.dataset, 'seed': args.seed, 'shots': 16, 'sampling': 'LFA/Dassl random.sample, repeat=False',
                'support': describe(support), 'validation_unused': describe(validation), 'test': splits['test'],
                'split_hashes': {k: digest(v) for k, v in splits.items()}, 'support_hash': digest(describe(support)),
                'class_names': dataset.classnames, 'templates': dataset.template,
                'historical_support_match': 'reconstructed from public split; original run manifests unavailable'}
    expected = json.loads((REPO / 'reproductions/splits' / f'{args.dataset}.json').read_text())
    assert manifest['support'] == expected['seeds'][str(args.seed)]['support'], 'Support sampling changed'
    assert manifest['test'] == expected['test'], 'Test order changed'
    atomic_json(ROOT / 'manifests' / f'support_{args.dataset}_seed{args.seed}.json', manifest)
    _, _, text = clip_classifier(dataset.classnames, dataset.template, model)
    train_transform = T.Compose([T.RandomResizedCrop(size=224, scale=(0.5, 1), interpolation=T.InterpolationMode.BICUBIC),
                                 T.RandomHorizontalFlip(p=0.5), T.ToTensor(),
                                 T.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))])
    loader = build_data_loader(data_source=support, batch_size=16, tfm=train_transform, is_train=True, shuffle=False)
    test_loader = build_data_loader(data_source=dataset.test, batch_size=100, is_train=False, tfm=preprocess, shuffle=False)
    cache = ROOT / 'features' / tag
    cache.mkdir(parents=True, exist_ok=True)
    progress_path = cache / 'progress.pth'
    next_view = 0
    if progress_path.exists():
        state = torch.load(progress_path, map_location='cpu', weights_only=False)
        assert state['support_hash'] == manifest['support_hash'] and state['views_count'] == views_count
        next_view = state['next_view']; restore_rng(state['rng'])
    status('extracting', completed_views=next_view, total_views=views_count)
    for view in range(next_view, views_count):
        features, labels = compute_image_features(model, loader)
        assert features.shape == (len(support), 768) and features.dtype == torch.float16
        assert torch.isfinite(features).all()
        assert labels.cpu().tolist() == [x.label for x in support]
        atomic_torch(cache / f'f{view}.pth', features.cpu())
        if view == 0: atomic_torch(cache / 'labels.pth', labels.cpu())
        atomic_torch(progress_path, {'next_view': view + 1, 'rng': rng_state(), 'support_hash': manifest['support_hash'], 'views_count': views_count})
        del features, labels
        if (view + 1) % 10 == 0 or view + 1 == views_count: status('extracting', completed_views=view + 1, total_views=views_count)
    torch.cuda.empty_cache()
    status('training')
    views = [torch.load(cache / f'f{i}.pth', map_location='cuda', weights_only=True) for i in range(views_count)]
    labels = torch.load(cache / 'labels.pth', map_location='cuda', weights_only=True)
    before = model.visual.proj.detach().clone()
    weight, history = train_projection(before, views, labels, text, epochs=epochs, callback=lambda ep: status('training', epoch=ep, epochs=epochs))
    atomic_torch(ROOT / 'checkpoints' / f'{tag}.pth', {'visual.proj': weight.cpu(), 'support_hash': manifest['support_hash']})
    del views, labels
    torch.cuda.empty_cache()
    status('evaluating')
    with torch.no_grad():
        features, target = compute_image_features(model, test_loader)
        zero_pred = (100.0 * F.normalize(features @ before, dim=-1) @ text).argmax(dim=1)
        logits = 100.0 * F.normalize(features @ weight, dim=-1) @ text
        pred = logits.argmax(dim=1)
        correct = int((pred == target).sum().item()); total = len(target)
        zs_correct = int((zero_pred == target).sum().item())
    atomic_torch(ROOT / 'results' / f'{tag}_predictions.pth', {'labels': target.cpu(), 'predictions': pred.cpu(), 'zero_shot_predictions': zero_pred.cpu()})
    result = {'state': 'complete', 'dataset': args.dataset, 'seed': args.seed, 'smoke': args.smoke, 'accuracy': 100 * correct / total,
              'source_commit': SOURCE_COMMIT,
              'correct': correct, 'total': total, 'zero_shot_accuracy': 100 * zs_correct / total, 'epochs': epochs, 'views': views_count,
              'backbone': 'ViT-B/16', 'shots': 16, 'lr': 1e-5, 'lambda': 1/16, 'optimizer': 'Adam eps=1e-4',
              'schedule': 'CosineAnnealingLR', 'logit_scale': 100, 'precision': 'official CLIP CUDA mixed fp16',
              'support_hash': manifest['support_hash'], 'templates': dataset.template, 'validation_used': False,
              'model_selection': 'final epoch', 'history': history, 'elapsed_seconds': time.time() - start,
              'torch_version': torch.__version__, 'peak_reserved_GiB': torch.cuda.max_memory_reserved()/2**30}
    atomic_json(result_path, result)
    status('complete', accuracy=result['accuracy'], zero_shot_accuracy=result['zero_shot_accuracy'])

if __name__ == '__main__':
    main()
