"""Original LFA/Dassl training on the previously evaluated ProLIP support lists.

No resampling, validation selection, change in augmentation or core forward pass.
Only trainable tensors and optimizer state are saved; the verified frozen CLIP
checkpoint and class text features are reconstructed by the original builder.
"""
from reproductions.paths import REPO, RUN_ROOT, DATA_ROOT, CHECKPOINT, verify_code
import sys
sys.path[:0] = [str(REPO / "few_shot"), str(REPO / "reproductions/third_party/Dassl.pytorch")]
ROOT = RUN_ROOT / "shared"
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
from yacs.config import CfgNode as CN
from dassl.config import get_cfg_default
from dassl.data.data_manager import build_data_loader
from dassl.data.datasets import Datum
from dassl.data.transforms import build_transform
from dassl.engine.trainer import TrainerBase
from dassl.utils import set_random_seed
from trainers.lfa import LFA, LFA_ABL, LFA_PROMPT
from clip import clip

DATASETS = {
    'caltech101': 'Caltech101', 'oxford_pets': 'OxfordPets',
    'stanford_cars': 'StanfordCars', 'oxford_flowers': 'OxfordFlowers',
    'food101': 'Food101', 'fgvc': 'FGVCAircraft', 'sun397': 'SUN397',
    'dtd': 'DescribableTextures', 'eurosat': 'EuroSAT', 'ucf101': 'UCF101',
}
CLIP_HASH = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'


def atomic_json(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def file_hash(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def validate_source():
    assert file_hash(CHECKPOINT) == CLIP_HASH, 'Wrong OpenAI CLIP checkpoint'


def load_manifest(dataset, seed):
    bundle = json.loads((REPO / 'reproductions/splits' / f'{dataset}.json').read_text())
    m = dict(bundle['seeds'][str(seed)], test=bundle['test'])
    assert m['dataset'] == dataset and m['seed'] == seed and m['shots'] == 16
    assert object_hash(m['support']) == m['support_hash']
    assert set(Counter(r[1] for r in m['support']).values()) == {16}
    assert len(set(r[0] for r in m['support'])) == len(m['support'])
    assert not ({r[0] for r in m['support']} & {r[0] for r in m['test']})
    for split in ('support', 'test'):
        for relative, label, name in m[split]:
            assert name == m['class_names'][label]
            path = (DATA_ROOT / relative).resolve()
            assert path.is_relative_to(DATA_ROOT) and path.is_file(), path
    m['test_order_hash'] = object_hash(m['test'])
    return m


def make_config(dataset, seed):
    cfg = get_cfg_default()
    cfg.TRAINER.LFA = CN({'BASE_MODEL_DIR': '', 'BASE_EPOCH': 0,
                          'CTX_INIT': 'a photo of a', 'PREC': 'fp16'})
    cfg.DATASET.SUBSAMPLE_CLASSES = 'all'
    epochs = 200 if dataset == 'eurosat' else 100
    cfg.merge_from_file(str(REPO / f'few_shot/configs/trainers/LFA/mom_lr2e-3_B32_ep{epochs}.yaml'))
    cfg.DATASET.NAME = DATASETS[dataset]
    cfg.DATASET.ROOT = str(DATA_ROOT)
    cfg.DATASET.NUM_SHOTS = 16
    cfg.SEED = seed
    cfg.TRAINER.NAME = 'LFA'
    assert cfg.OPTIM.MOMENTUM == .1 and cfg.OPTIM.WEIGHT_DECAY == .0005
    assert cfg.OPTIM.LR == .002 and cfg.DATALOADER.TRAIN_X.BATCH_SIZE == 32
    assert cfg.DATALOADER.TRAIN_X.SAMPLER == 'RandomSampler'
    assert cfg.DATALOADER.TEST.SAMPLER == 'SequentialSampler'
    cfg.freeze()
    return cfg


def make_loaders(cfg, m):
    loaders = []
    for split, train in [('support', True), ('test', False)]:
        data = [Datum(str(DATA_ROOT / p), label=y, classname=c) for p, y, c in m[split]]
        loaders.append(build_data_loader(
            cfg, sampler_type='RandomSampler' if train else 'SequentialSampler',
            data_source=data, batch_size=32 if train else 500,
            tfm=build_transform(cfg, is_train=train), is_train=train))
    assert len(loaders[0]) == len(m['support']) // 32
    return loaders


def make_trainer(cfg, m):
    assert LFA_ABL == '' and LFA_PROMPT == ''
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True  # original train.py
    set_random_seed(cfg.SEED)
    clip._download = lambda *args, **kwargs: str(CHECKPOINT)
    trainer = LFA.__new__(LFA)
    TrainerBase.__init__(trainer)
    trainer.cfg = cfg
    trainer.device = torch.device('cuda:0')
    trainer.dm = SimpleNamespace(dataset=SimpleNamespace(classnames=m['class_names']))
    trainer.build_model()
    assert all(p.dtype == torch.float32 for p in trainer.model.parameters())
    assert trainer.model.text_features.dtype == torch.float16
    assert sum(p.numel() for p in trainer.model.parameters() if p.requires_grad) == 2490368
    return trainer


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def head_state(trainer):
    return {n: p.detach().cpu().clone() for n, p in trainer.model.named_parameters() if p.requires_grad}


def save_checkpoint(path, trainer, epoch, identity):
    schedule = trainer.sched.state_dict()
    # Avoid serializing the successor object, which owns the full optimizer/model.
    schedule.pop('successor', None)
    record = {'epoch': epoch, 'identity': identity, 'head': head_state(trainer),
              'optimizer': trainer.optim.state_dict(), 'scheduler': schedule,
              'successor': trainer.sched.successor.state_dict(), 'rng': rng_state()}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(record, tmp)
    assert tmp.stat().st_size < 30 * 1024**2, tmp.stat().st_size
    tmp.replace(path)


def restore_checkpoint(path, trainer, identity):
    # This is our own locally generated checkpoint, including Python/NumPy RNG.
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['identity'] == identity
    names = {n for n, p in trainer.model.named_parameters() if p.requires_grad}
    assert set(state['head']) == names
    result = trainer.model.load_state_dict(state['head'], strict=False)
    assert not result.unexpected_keys and not (set(result.missing_keys) & names)
    trainer.optim.load_state_dict(state['optimizer'])
    trainer.sched.load_state_dict(state['scheduler'])
    trainer.sched.successor.load_state_dict(state['successor'])
    restore_rng(state['rng'])
    return state['epoch']


def train_epoch(trainer, loader, epoch, update=None):
    trainer.set_model_mode('train')
    trainer.num_batches = len(loader)
    started = time.monotonic()
    loss_sum = 0.
    acc_sum = 0.
    for index, batch in enumerate(loader):
        trainer.batch_idx = index
        metrics = trainer.forward_backward(batch)  # original gradient and schedule code
        loss_sum += metrics['loss']
        acc_sum += metrics['acc']
        if update and ((index + 1) % 20 == 0 or index + 1 == len(loader)):
            update({'phase': 'training', 'epoch': epoch + 1, 'batch': index + 1,
                    'batches_per_epoch': len(loader), 'loss': metrics['loss'],
                    'elapsed_epoch_seconds': time.monotonic() - started})
    return {'epoch': epoch + 1, 'loss': loss_sum / len(loader),
            'support_aug_accuracy': acc_sum / len(loader),
            'seconds': time.monotonic() - started,
            'lr_next': trainer.optim.param_groups[0]['lr']}


def evaluate(trainer, loader, m, update=None):
    trainer.set_model_mode('eval')
    predictions, labels, indices = [], [], []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            logits = trainer.model(batch['img'].to(trainer.device))
            assert torch.isfinite(logits).all()
            predictions.append(logits.argmax(1).cpu())
            labels.append(batch['label'])
            indices.append(batch['index'])
            if update:
                update({'phase': 'evaluating', 'batch': index + 1, 'batches': len(loader)})
    pred, target, order = map(torch.cat, (predictions, labels, indices))
    assert torch.equal(order, torch.arange(len(m['test'])))
    assert target.tolist() == [r[1] for r in m['test']]
    correct = int((pred == target).sum())
    return {'predictions': pred.numpy(), 'labels': target.numpy(), 'indices': order.numpy()}, {
        'correct': correct, 'total': len(target), 'accuracy': 100. * correct / len(target)}

