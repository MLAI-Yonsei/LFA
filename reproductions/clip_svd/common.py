"""Official CLIP-SVD adaptation on the established paired support manifests."""
import os
import sys
from pathlib import Path

from reproductions.paths import REPO, RUN_ROOT, CHECKPOINT, DATA_ROOT, verify_code
from reproductions.shared.group import (native, torch, nn, F, json, time, copy, hashlib, MethodType,
                    clone_trainer, shared_step, shared_logits, save_group,
                    restore_group, state_hash, tensor_hash, atomic_torch)
ROOT = RUN_ROOT / 'clip_svd'

import contextlib
import importlib.util
import io
from types import SimpleNamespace
import numpy as np
import torchvision.transforms as T

BASELINE = native.ROOT
PYTHON = sys.executable
SOURCE = REPO / 'reproductions/third_party/CLIP-SVD'
DATASETS = list(native.DATASETS)
VARIANTS = ['full', 'text_last']
TOTAL_STEPS = 3200


def test_loader(cfg, manifest):
    transform = T.Compose([T.Resize(224, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                           T.ToTensor(), T.Normalize((.48145466, .4578275, .40821073),
                                                    (.26862954, .26130258, .27577711))])
    data = [native.Datum(str(DATA_ROOT / p), label=y, classname=c) for p, y, c in manifest['test']]
    return native.build_data_loader(cfg, sampler_type='SequentialSampler', data_source=data,
                                   batch_size=64, tfm=transform, is_train=False)


def read(path): return json.loads(Path(path).read_text())


def official_modules():
    name = 'official_svd_clip'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, SOURCE / 'clip/__init__.py',
                            submodule_search_locations=[str(SOURCE / 'clip')])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module; spec.loader.exec_module(module)
    if str(SOURCE) not in sys.path: sys.path.append(str(SOURCE))
    from svf_utils.PlainHeadAttention import PlainMultiHeadAttention
    from svf_utils.svf_torch import resolver
    from svf_utils.utils import set_clip_trainable_parameters
    return sys.modules[name], PlainMultiHeadAttention, resolver, set_clip_trainable_parameters


def svd_config(dataset):
    import yaml
    filename = 'fgvc_aircraft' if dataset == 'fgvc' else dataset
    return yaml.safe_load((SOURCE / f'configs/few_shot/{filename}.yaml').read_text())


def svd_args(dataset):
    return SimpleNamespace(**svd_config(dataset), rank=1., n_iters=200, shots=16)


def prepare_base():
    """One task-independent decomposition, shared by every seed and dataset."""
    import fcntl
    lock = (ROOT / 'state/base.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    path = ROOT / 'checkpoints/svd_initialization.pt'
    clip, Plain, resolver, mark = official_modules()
    if path.exists(): return path
    torch.set_num_threads(4); native.set_random_seed(0)
    assert native.file_hash(CHECKPOINT) == native.CLIP_HASH
    sys.modules['official_svd_clip.clip']._download = lambda *a, **k: str(CHECKPOINT)
    model, _ = clip.load('ViT-B/16', device='cuda', jit=False)
    model = model.float().eval()
    started = time.monotonic()
    for block in model.visual.transformer.resblocks:
        replacement = Plain(); replacement.set_parameters(block.attn); block.attn = replacement
    for block in model.transformer.resblocks:
        replacement = Plain(embed_dim=512, num_heads=8)
        replacement.set_parameters(block.attn); block.attn = replacement
    model = resolver(model.cuda(), global_low_rank_ratio=1.).cuda()
    mark(svd_args('caltech101'), model)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    assert sum(p.numel() for p in trainable.values()) == 92160
    assert all(n.endswith('vector_S') and p.dtype == torch.float32 for n, p in trainable.items())
    model = model.cpu()
    atomic_torch(path, {'model': model, 'clip_sha256': native.CLIP_HASH,
                       'source_commit': 'fd0983746065ffbf5432ab3a3e465ba896f25d87'})
    native.atomic_json(ROOT / 'manifests/svd_initialization.json', {
        'state': 'complete', 'sha256': native.file_hash(path), 'bytes': path.stat().st_size,
        'trainable_parameters': 92160, 'decomposition_seconds': time.monotonic() - started,
        'one_shared_task_independent_basis': True, 'created': time.time()})
    return path


def build_svd(seed, dataset):
    torch.set_num_threads(4); torch.backends.cudnn.benchmark = False
    clip, _, _, mark = official_modules()
    path = ROOT / 'checkpoints/svd_initialization.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['clip_sha256'] == native.CLIP_HASH
    model = saved['model'].cuda(); mark(svd_args(dataset), model)
    native.set_random_seed(seed)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 92160
    return model, clip


def tokens_for(clip, manifest):
    template = svd_config(manifest['dataset'])['template']
    return clip.tokenize([template.format(name.replace('_', ' '))
                          for name in manifest['class_names']]).cuda()


def svd_weights(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def optimizer_for(model, dataset):
    cfg = svd_config(dataset)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'], betas=(.9, .999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, TOTAL_STEPS, eta_min=1e-6)
    return optim, scheduler


def svd_step(model, optim, scheduler, batch, tokens, check_grad=False):
    image = batch['img'].cuda(); target = batch['label'].cuda()
    with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
        text = model.encode_text(tokens); text = text / text.norm(dim=-1, keepdim=True)
        visual = model.encode_image(image); visual = visual / visual.norm(dim=-1, keepdim=True)
        scores = 100. * visual @ text.t()
        loss = F.cross_entropy(scores, target)
    assert torch.isfinite(loss), 'nonfinite loss'
    optim.zero_grad(); loss.backward()
    if check_grad:
        assert torch.stack([torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]).all()
    optim.step(); scheduler.step()
    return {'loss': float(loss.detach()), 'accuracy': 100 * float((scores.detach().argmax(1) == target).float().mean())}


def epoch_loader(dataset, cfg, seed, epoch):
    generator = torch.Generator().manual_seed(500000 + seed + epoch * 100)
    return torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True, num_workers=8,
                                      pin_memory=True, drop_last=False, generator=generator,
                                      persistent_workers=False)


def train_dataset(manifest, cfg):
    # Explicit public CLIP-SVD augmentation; no dataset resampling.
    transform = T.Compose([T.RandomResizedCrop(224, scale=(.08, 1.), interpolation=T.InterpolationMode.BICUBIC),
                           T.RandomHorizontalFlip(.5), T.ToTensor(),
                           T.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))])
    data = [native.Datum(str(DATA_ROOT / p), label=y, classname=c) for p, y, c in manifest['support']]
    loader = native.build_data_loader(cfg, sampler_type='RandomSampler', data_source=data,
                                     batch_size=32, tfm=transform, is_train=True)
    return loader.dataset


def save_svd(path, model, optim, scheduler, step, epoch, next_batch, identity, record):
    atomic_torch(path, {'singular_values': svd_weights(model), 'optimizer': optim.state_dict(),
                       'scheduler': scheduler.state_dict(), 'step': step, 'epoch': epoch,
                       'next_batch': next_batch, 'rng': native.rng_state(), 'identity': identity, 'record': record})
    assert path.stat().st_size < 5 * 1024**2


def restore_svd(path, model, optim, scheduler, identity):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['identity'] == identity
    result = model.load_state_dict(saved['singular_values'], strict=False)
    assert not result.unexpected_keys
    assert set(saved['singular_values']) == {n for n, p in model.named_parameters() if p.requires_grad}
    optim.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler'])
    native.restore_rng(saved['rng'])
    return saved['step'], saved['epoch'], saved['next_batch'], saved['record']


def load_frozen_svd(dataset, seed):
    model, clip = build_svd(seed, dataset)
    path = ROOT / f'checkpoints/svd/{dataset}/seed{seed}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=False)
    assert saved['step'] == TOTAL_STEPS
    model.load_state_dict(saved['singular_values'], strict=False)
    model.eval()
    for p in model.parameters(): p.requires_grad_(False); p.grad = None
    return model, clip, native.file_hash(path), saved['identity']


def capture_text(model, tokens):
    outputs = []; handles = []
    for block in model.transformer.resblocks:
        handles.append(block.register_forward_hook(lambda module, args, output: outputs.append(output.detach().clone())))
    try:
        with torch.no_grad(), torch.amp.autocast(device_type='cuda', dtype=torch.float16):
            encoded = model.encode_text(tokens)
            layers = []
            for hidden in outputs:
                hidden = model.ln_final(hidden.permute(1, 0, 2)).type(model.dtype)
                layers.append(hidden[torch.arange(len(tokens), device='cuda'), tokens.argmax(-1)])
            layers = torch.stack(layers, dim=1).unsqueeze(2)
            assert torch.equal(layers[:, -1, 0].contiguous() @ model.text_projection, encoded)
            text_weights = (encoded / encoded.norm(dim=-1, keepdim=True)).t()
    finally:
        for handle in handles: handle.remove()
    # Match the native LFA CPU text cache precision after extracting source layers.
    return layers.half().cpu(), text_weights


class FrozenVisualLayers(nn.Module):
    def __init__(self, visual, text_weights):
        super().__init__(); self.visual = visual
        self.register_buffer('text_weights', text_weights.detach().clone())
        for p in self.parameters(): p.requires_grad_(False); p.grad = None
        self.train(False)

    def train(self, mode=True):
        super().train(False); return self

    def forward(self, image):
        outputs = []; handles = []
        for block in self.visual.transformer.resblocks:
            handles.append(block.register_forward_hook(lambda module, args, output: outputs.append(output[0].detach().clone())))
        try:
            with torch.no_grad():
                encoded = self.visual(image.type(self.visual.conv1.weight.dtype))
                hidden = torch.stack([self.visual.ln_post(x) for x in outputs])
                assert torch.equal(hidden[-1] @ self.visual.proj, encoded)
        finally:
            for handle in handles: handle.remove()
        self.last_encoded = encoded.detach()
        return hidden.float()

    def source_logits(self):
        visual = self.last_encoded / self.last_encoded.norm(dim=-1, keepdim=True)
        return (100. * visual @ self.text_weights).float()


def adapted_image_forward(self, image): return self.frozen_adapted(image)


def make_svd_lfa_group(dataset, seed, verification_source=None):
    cfg = native.make_config(dataset, seed); manifest = native.load_manifest(dataset, seed)
    loaders = native.make_loaders(cfg, manifest)
    model, clip, source_sha, source_identity = verification_source or load_frozen_svd(dataset, seed)
    text_layers, text_weights = capture_text(model, tokens_for(clip, manifest))
    prototype = native.make_trainer(cfg, manifest); torch.backends.cudnn.benchmark = False
    # LFA V matrices start from the source CLIP projections (SVD leaves them fixed).
    with torch.no_grad():
        assert torch.equal(prototype.model.image_encoder.V.weight, model.visual.proj.t())
        assert torch.equal(prototype.model.text_encoder.V_self.weight, model.text_projection.t())
        assert torch.equal(prototype.model.text_encoder.V_cross.weight, model.text_projection.t())
    prototype.model.text_features = text_layers
    prototype.model.image_encoder.frozen_adapted = FrozenVisualLayers(model.visual, text_weights)
    prototype.model.image_encoder.forward = MethodType(adapted_image_forward, prototype.model.image_encoder)
    heads = {}; initial = {}; frozen = {}; rng = native.rng_state()
    for variant in VARIANTS:
        trainer = clone_trainer(prototype)
        if variant == 'text_last': trainer.model.text_features = trainer.model.text_features[:, -1:]
        assert sum(p.numel() for p in trainer.model.parameters() if p.requires_grad) == 2490368
        heads[variant] = trainer; initial[variant] = state_hash(native.head_state(trainer))
        frozen[variant] = state_hash(trainer.model.image_encoder.frozen_adapted.state_dict())
    assert initial['full'] == initial['text_last'] and frozen['full'] == frozen['text_last']
    native.restore_rng(rng)
    del prototype, model
    return cfg, manifest, loaders, heads, initial, frozen, source_sha, source_identity
