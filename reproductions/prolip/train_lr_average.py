"""Paper-defined four-LR average using the existing supports and augmented features."""
import argparse
import fcntl
import json
import os
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from . import train as base

ROOT = base.ROOT
RATES = [1e-5, 1e-4, 1e-3, 1e-2]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--dataset', required=True, choices=base.CLASSES)
    args = parser.parse_args()
    clip, build_dataset, build_data_loader, compute_image_features, clip_classifier = base.load_upstream()
    torch.set_num_threads(4); torch.set_num_interop_threads(2)
    torch.backends.cudnn.benchmark = False
    lock = open(ROOT / 'manifests' / f'lr_average_{args.dataset}.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    directory = ROOT / 'results/lr_average'; directory.mkdir(exist_ok=True)
    status_path = ROOT / 'manifests' / f'lr_average_{args.dataset}.json'
    def status(stage, **extra):
        record = {'dataset': args.dataset, 'stage': stage, 'updated': time.time(), 'pid': os.getpid(),
                  'gpu': os.environ.get('CUDA_VISIBLE_DEVICES', 'default'), **extra}
        base.atomic_json(status_path, record); print(json.dumps(record), flush=True)
    status('loading')
    base.seed_all(1)
    _, model, preprocess = clip.load(str(base.CHECKPOINT))
    model.eval()
    for param in model.parameters(): param.requires_grad_(False)
    dataset = build_dataset(args.dataset, 'all', str(ROOT / 'data'))
    _, _, text = clip_classifier(dataset.classnames, dataset.template, model)
    initial = model.visual.proj.detach().clone()
    loader = build_data_loader(data_source=dataset.test, batch_size=100, is_train=False, tfm=preprocess, shuffle=False)
    status('extracting_test_features')
    with torch.no_grad():
        test_features, target = compute_image_features(model, loader)
    results = []
    for seed in [1, 2, 3]:
        tag = f'{args.dataset}_seed{seed}'
        fixed = json.loads((ROOT / 'results' / f'{tag}.json').read_text())
        checkpoint = torch.load(ROOT / 'checkpoints' / f'{tag}.pth', map_location='cuda', weights_only=True)
        with torch.no_grad():
            reproduced = (100.0 * F.normalize(test_features @ checkpoint['visual.proj'], dim=-1) @ text).argmax(dim=1)
        previous = torch.load(ROOT / 'results' / f'{tag}_predictions.pth', map_location='cuda', weights_only=True)
        assert torch.equal(target, previous['labels'])
        assert torch.equal(reproduced, previous['predictions']), 'Fixed-LR predictions failed exact reproduction'
        results.append({'dataset': args.dataset, 'seed': seed, 'lr': 1e-5, 'accuracy': fixed['accuracy'],
                        'support_hash': fixed['support_hash'], 'source': 'completed fixed-LR run; predictions reproduced exactly'})
        status('loading_training_cache', seed=seed)
        cache = ROOT / 'features' / tag
        progress = torch.load(cache / 'progress.pth', map_location='cpu', weights_only=False)
        assert progress['next_view'] == 300 and progress['support_hash'] == fixed['support_hash']
        views = [torch.load(cache / f'f{i}.pth', map_location='cuda', weights_only=True) for i in range(300)]
        labels = torch.load(cache / 'labels.pth', map_location='cuda', weights_only=True)
        for lr in RATES[1:]:
            rate_tag = f'{tag}_lr{lr:.0e}'
            result_path = directory / f'{rate_tag}.json'
            if result_path.exists():
                existing = json.loads(result_path.read_text())
                assert existing['support_hash'] == fixed['support_hash'] and existing['lr'] == lr
                results.append(existing); continue
            status('training', seed=seed, lr=lr)
            weight, history = base.train_projection(initial, views, labels, text, epochs=300, lr=lr, lmda=1/16)
            with torch.no_grad():
                predictions = (100.0 * F.normalize(test_features @ weight, dim=-1) @ text).argmax(dim=1)
                correct = int((predictions == target).sum())
            record = {'state': 'complete', 'dataset': args.dataset, 'seed': seed, 'lr': lr,
                      'lambda': 1/16, 'epochs': 300, 'views': 300, 'shots': 16, 'backbone': 'ViT-B/16',
                      'accuracy': 100*correct/len(target), 'correct': correct, 'total': len(target),
                      'support_hash': fixed['support_hash'], 'validation_used': False,
                      'model_selection': 'final epoch', 'history': history}
            base.atomic_torch(directory / f'{rate_tag}.pth', {
                'visual.proj': weight.cpu(), 'predictions': predictions.cpu(), 'labels': target.cpu(),
                'support_hash': fixed['support_hash']})
            base.atomic_json(result_path, record)
            results.append(record)
            del weight, predictions
        del views, labels, checkpoint, previous, reproduced
        torch.cuda.empty_cache()
    assert len(results) == 12
    mean = sum(row['accuracy'] for row in results)/len(results)
    base.atomic_json(directory / f'{args.dataset}_all_rates.json', {
        'state': 'complete', 'dataset': args.dataset, 'learning_rates': RATES, 'seeds': [1,2,3],
        'source_commit': base.SOURCE_COMMIT,
        'mean_accuracy': mean, 'aggregation': 'arithmetic mean of 4 learning rates x 3 support seeds',
        'fixed_lr_predictions_reproduced_exactly': True,
        'runs': [{k:v for k,v in row.items() if k != 'history'} for row in results]})
    status('complete', mean_accuracy=mean)


if __name__ == '__main__':
    main()
