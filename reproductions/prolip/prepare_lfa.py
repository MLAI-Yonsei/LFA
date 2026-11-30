"""Copy the four saved ProLIP projectors for stage-two LFA initialization."""
import argparse
import json

import torch

from .common import ROOT, OLD_PROLIP, RATES, DATASETS, native, tensor_hash, atomic_torch, rate_tag


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=DATASETS, required=True)
    p.add_argument('--seed', type=int, choices=[1, 2, 3], required=True)
    a = p.parse_args()
    m = native.load_manifest(a.dataset, a.seed)
    for lr in RATES:
        tag = f'{a.dataset}_seed{a.seed}'
        source = (OLD_PROLIP / f'checkpoints/{tag}.pth' if lr == 1e-5 else
                  OLD_PROLIP / f'results/lr_average/{tag}_{rate_tag(lr)}.pth')
        checkpoint = torch.load(source, map_location='cpu', weights_only=True)
        if checkpoint['support_hash'] != m['support_hash']:
            raise ValueError('ProLIP support differs from the LFA support')
        projection = checkpoint['visual.proj']
        target = ROOT / f'projections/{a.dataset}/seed{a.seed}/{rate_tag(lr)}.pt'
        payload = dict(**{'visual.proj': projection}, source_lr=lr,
                       projection_sha256=tensor_hash(projection), support_hash=m['support_hash'],
                       source_sha256=native.file_hash(source), test_order_hash=m['test_order_hash'])
        if target.exists():
            previous = torch.load(target, map_location='cpu', weights_only=True)
            if previous['source_sha256'] != payload['source_sha256']:
                raise ValueError('Existing projection came from a different source checkpoint')
        else:
            atomic_torch(target, payload)
        print(target)


if __name__ == '__main__':
    main()
