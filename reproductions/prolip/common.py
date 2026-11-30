"""Independent native LFA heads initialized from four existing ProLIP projectors."""
import os
import sys
from pathlib import Path

from reproductions.paths import REPO, RUN_ROOT, verify_code
from reproductions.shared import native
ROOT = RUN_ROOT / 'prolip_lfa'
BASELINE = native.ROOT
OLD_PROLIP = RUN_ROOT / 'prolip'
PYTHON = sys.executable

import copy
import hashlib
import json
import time
import torch
from dassl.engine.trainer import TrainerBase
from dassl.optim import build_optimizer, build_lr_scheduler

DATASETS = list(native.DATASETS)
RATES = [1e-5, 1e-4, 1e-3, 1e-2]
VARIANTS = ['full', 'text_last']


def read(path):
    return json.loads(Path(path).read_text())


def tensor_hash(tensor):
    value = tensor.detach().cpu().contiguous()
    h = hashlib.sha256(str(value.dtype).encode())
    h.update(value.numpy().tobytes())
    return h.hexdigest()


def state_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode()); h.update(tensor_hash(tensor).encode())
    return h.hexdigest()


def rate_tag(lr):
    return f'lr{lr:.0e}'


def head_key(lr, variant):
    return f'{rate_tag(lr)}_{variant}'


def projection_path(dataset, seed, lr):
    return ROOT / f'projections/{dataset}/seed{seed}/{rate_tag(lr)}.pt'


def atomic_torch(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, tmp); tmp.replace(path)


def clone_trainer(prototype):
    # Rebuild the native optimizer/scheduler on the copied parameters. Never copy
    # their references to the prototype's optimizer or learning-rate wrappers.
    trainer = native.LFA.__new__(native.LFA)
    TrainerBase.__init__(trainer)
    trainer.cfg = prototype.cfg; trainer.device = prototype.device; trainer.dm = prototype.dm
    trainer.model = copy.deepcopy(prototype.model)
    trainer.optim = build_optimizer(trainer.model, trainer.cfg.OPTIM)
    trainer.sched = build_lr_scheduler(trainer.optim, trainer.cfg.OPTIM)
    trainer.register_model('layer_aggregation', trainer.model, trainer.optim, trainer.sched)
    trainer.scaler = None
    return trainer


def initialize_head(trainer, projection, variant):
    assert projection.shape == (768, 512) and variant in VARIANTS
    parameter = trainer.model.image_encoder.V.weight
    assert any(parameter is p for group in trainer.optim.param_groups for p in group['params'])
    with torch.no_grad():
        parameter.copy_(projection.to(parameter).t())
    assert torch.equal(parameter.detach().cpu(), projection.float().t())
    assert trainer.model.text_features.shape[1] == 12
    if variant == 'text_last':
        trainer.model.text_features = trainer.model.text_features[:, -1:]
    assert sum(p.numel() for p in trainer.model.parameters() if p.requires_grad) == 2490368


def make_group(dataset, seed):
    cfg = native.make_config(dataset, seed); m = native.load_manifest(dataset, seed)
    loaders = native.make_loaders(cfg, m)
    prototype = native.make_trainer(cfg, m)
    assert not any(isinstance(mod, torch.nn.Dropout) and mod.p != 0
                   for mod in prototype.model.image_encoder.modules())
    heads = {}; initial = {}; projections = {}
    rng = native.rng_state()
    for lr in RATES:
        payload = torch.load(projection_path(dataset, seed, lr), map_location='cpu', weights_only=True)
        assert payload['support_hash'] == m['support_hash'] and payload['source_lr'] == lr
        assert tensor_hash(payload['visual.proj']) == payload['projection_sha256']
        projections[rate_tag(lr)] = payload
        for variant in VARIANTS:
            trainer = clone_trainer(prototype)
            initialize_head(trainer, payload['visual.proj'], variant)
            key = head_key(lr, variant); heads[key] = trainer
            initial[key] = state_hash(native.head_state(trainer))
        assert initial[head_key(lr, 'full')] == initial[head_key(lr, 'text_last')]
    # Cloning/registering optimizers must not change initialization, minibatch or
    # augmentation streams relative to one ordinary native trainer construction.
    assert torch.equal(torch.get_rng_state(), rng['torch'])
    assert all(torch.equal(a, b) for a, b in zip(torch.cuda.get_rng_state_all(), rng['cuda']))
    del prototype
    return cfg, m, loaders, heads, initial, projections


def shared_step(heads, batch, batch_index, num_batches):
    first = next(iter(heads.values()))
    image, target = first.parse_batch_train(batch)
    cuda_before_features = torch.cuda.get_rng_state()
    with torch.no_grad():
        raw = first.model.image_encoder(image)
    assert not raw.requires_grad
    assert torch.equal(cuda_before_features, torch.cuda.get_rng_state())
    common_cuda_rng = torch.cuda.get_rng_state()
    next_rng = None; metrics = {}
    on_device = dict(batch, img=image, label=target)
    for key, trainer in heads.items():
        torch.cuda.set_rng_state(common_cuda_rng)
        original = trainer.model.image_encoder.forward
        trainer.model.image_encoder.forward = lambda images, features=raw: features
        trainer.batch_idx = batch_index; trainer.num_batches = num_batches
        try:
            metrics[key] = trainer.forward_backward(on_device)
            assert all(torch.isfinite(p).all() for p in [torch.as_tensor(metrics[key]['loss'])])
        finally:
            trainer.model.image_encoder.forward = original
        current_rng = torch.cuda.get_rng_state()
        if next_rng is None: next_rng = current_rng
        else: assert torch.equal(next_rng, current_rng), 'Heads consumed different dropout RNG streams'
    return metrics


def schedule_state(trainer):
    scheduler = trainer.sched.state_dict(); scheduler.pop('successor', None)
    return scheduler


def shared_logits(heads, image):
    first = next(iter(heads.values()))
    with torch.no_grad():
        raw = first.model.image_encoder(image)
        result = {}
        for key, trainer in heads.items():
            original = trainer.model.image_encoder.forward
            trainer.model.image_encoder.forward = lambda images, features=raw: features
            try:
                result[key] = trainer.model(image)
            finally:
                trainer.model.image_encoder.forward = original
    return result


def save_group(path, heads, epoch, identity, record):
    payload = {'epoch': epoch, 'identity': identity, 'rng': native.rng_state(), 'epoch_record': record,
               'heads': {key: {'head': native.head_state(trainer), 'optimizer': trainer.optim.state_dict(),
                               'scheduler': schedule_state(trainer), 'successor': trainer.sched.successor.state_dict()}
                         for key, trainer in heads.items()}}
    atomic_torch(path, payload)
    assert Path(path).stat().st_size < 220 * 1024**2


def restore_group(path, heads, identity):
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['identity'] == identity and state['heads'].keys() == heads.keys()
    for key, trainer in heads.items():
        saved = state['heads'][key]
        names = {n for n, p in trainer.model.named_parameters() if p.requires_grad}
        assert set(saved['head']) == names
        result = trainer.model.load_state_dict(saved['head'], strict=False)
        assert not result.unexpected_keys and not (set(result.missing_keys) & names)
        trainer.optim.load_state_dict(saved['optimizer'])
        trainer.sched.load_state_dict(saved['scheduler'])
        trainer.sched.successor.load_state_dict(saved['successor'])
    native.restore_rng(state['rng'])
    return state['epoch'], state['epoch_record']
