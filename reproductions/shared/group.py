from . import native
import copy, hashlib, json, time
from pathlib import Path
from types import MethodType
import torch
from torch import nn
from torch.nn import functional as F
from dassl.engine.trainer import TrainerBase
from dassl.optim import build_optimizer, build_lr_scheduler

def tensor_hash(tensor):
    tensor = tensor.detach().cpu().contiguous()
    value = hashlib.sha256(str(tensor.dtype).encode()); value.update(tensor.numpy().tobytes())
    return value.hexdigest()

def state_hash(state):
    value = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value.update(name.encode()); value.update(tensor_hash(tensor).encode())
    return value.hexdigest()

def atomic_torch(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp'); torch.save(payload, tmp); tmp.replace(path)

def clone_trainer(prototype):
    trainer = native.LFA.__new__(native.LFA); TrainerBase.__init__(trainer)
    trainer.cfg = prototype.cfg; trainer.device = prototype.device; trainer.dm = prototype.dm
    trainer.model = copy.deepcopy(prototype.model)
    trainer.optim = build_optimizer(trainer.model, trainer.cfg.OPTIM)
    trainer.sched = build_lr_scheduler(trainer.optim, trainer.cfg.OPTIM)
    trainer.register_model('layer_aggregation', trainer.model, trainer.optim, trainer.sched)
    trainer.scaler = None
    return trainer

def shared_step(heads, batch, index, batches):
    first = next(iter(heads.values())); image, target = first.parse_batch_train(batch)
    before = torch.cuda.get_rng_state()
    with torch.no_grad(): raw = first.model.image_encoder(image)
    assert not raw.requires_grad and torch.equal(before, torch.cuda.get_rng_state())
    rng = torch.cuda.get_rng_state(); after = None; result = {}
    batch = dict(batch, img=image, label=target)
    for name, trainer in heads.items():
        torch.cuda.set_rng_state(rng)
        original = trainer.model.image_encoder.forward
        trainer.model.image_encoder.forward = lambda images, raw_features=raw: raw_features
        trainer.batch_idx = index; trainer.num_batches = batches
        try:
            result[name] = trainer.forward_backward(batch)
            assert torch.isfinite(torch.tensor(result[name]['loss']))
        finally: trainer.model.image_encoder.forward = original
        if after is None: after = torch.cuda.get_rng_state()
        else: assert torch.equal(after, torch.cuda.get_rng_state())
    return result

def shared_logits(heads, image):
    first = next(iter(heads.values()))
    with torch.no_grad():
        raw = first.model.image_encoder(image); result = {}
        for name, trainer in heads.items():
            original = trainer.model.image_encoder.forward
            trainer.model.image_encoder.forward = lambda images, raw_features=raw: raw_features
            try: result[name] = trainer.model(image)
            finally: trainer.model.image_encoder.forward = original
    return result

def schedule_state(trainer):
    state = trainer.sched.state_dict(); state.pop('successor', None); return state

def save_group(path, heads, epoch, identity, record):
    atomic_torch(path, {'epoch': epoch, 'identity': identity, 'rng': native.rng_state(), 'epoch_record': record,
                       'heads': {key: {'head': native.head_state(trainer), 'optimizer': trainer.optim.state_dict(),
                                       'scheduler': schedule_state(trainer), 'successor': trainer.sched.successor.state_dict()}
                                 for key, trainer in heads.items()}})
    assert Path(path).stat().st_size < 60 * 1024**2

def restore_group(path, heads, identity):
    state = torch.load(path, map_location='cpu', weights_only=False)
    assert state['identity'] == identity and set(state['heads']) == set(heads)
    for name, trainer in heads.items():
        saved = state['heads'][name]; names = {n for n, p in trainer.model.named_parameters() if p.requires_grad}
        assert names == set(saved['head'])
        result = trainer.model.load_state_dict(saved['head'], strict=False)
        assert not result.unexpected_keys and not (set(result.missing_keys) & names)
        trainer.optim.load_state_dict(saved['optimizer']); trainer.sched.load_state_dict(saved['scheduler'])
        trainer.sched.successor.load_state_dict(saved['successor'])
    native.restore_rng(state['rng'])
    return state['epoch'], state['epoch_record']
