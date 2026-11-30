"""Extract original SiM final features and native LFA layer features separately."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

from .io import digest, read_json, save, seed_all, sha256, validate_manifest, write_json
from .native_encoders import TextEncoder, ImageEncoder

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'few_shot'))
from clip import clip

CLIP_SHA = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'


def build_model(checkpoint, trainer):
    jit = torch.jit.load(str(checkpoint), map_location='cpu').eval()
    model = clip.build_model(jit.state_dict(), dict(trainer=trainer, vision_depth=0,
                             language_depth=0, vision_ctx=0, language_ctx=0))
    return model.requires_grad_(False).eval()


class Images(Dataset):
    def __init__(self, data_root, rows):
        self.root, self.rows = data_root, rows
        self.transform = T.Compose([T.Resize(224, interpolation=InterpolationMode.BICUBIC),
            T.CenterCrop(224), T.ToTensor(), T.Normalize((.48145466, .4578275, .40821073),
                                                     (.26862954, .26130258, .27577711))])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with Image.open(self.root / self.rows[i][0]) as image:
            return self.transform(image.convert('RGB')), i


def cache_rows(manifests):
    manifests = sorted(manifests, key=lambda m: m['seed'])
    first = manifests[0]
    rows, seen = [], {}
    for m in manifests:
        validate_manifest(m)
        if m['dataset'] != first['dataset'] or m['test'] != first['test']:
            raise ValueError('Cache one dataset with an identical test order at a time')
        for r in m['support']:
            if r[0] in seen and seen[r[0]] != r:
                raise ValueError('Inconsistent row labels')
            if r[0] not in seen:
                rows.append(r)
                seen[r[0]] = r
    for r in first['test']:
        if r[0] in seen:
            raise ValueError('Support/test overlap')
        rows.append(r)
        seen[r[0]] = r
    return rows


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True, help='Official OpenAI ViT-B-16.pt')
    p.add_argument('--stage', choices=['source', 'images'], required=True)
    p.add_argument('--output', type=Path, required=True, help='source.pt path, or image cache directory')
    p.add_argument('--manifest', nargs='+', type=Path)
    p.add_argument('--data-root', type=Path)
    p.add_argument('--source', type=Path, help='source.pt; needed for the original SiM cache')
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    if not a.device.startswith('cuda'):
        p.error('Feature extraction requires CUDA to preserve the historical fp16 CLIP path')
    if sha256(a.checkpoint) != CLIP_SHA:
        raise ValueError('Expected the original OpenAI ViT-B/16 checkpoint (see README)')
    if a.stage == 'images' and not (a.manifest and a.data_root and a.source):
        p.error('Image caching requires --manifest, --data-root, and --source')
    seed_all(1)
    device = torch.device(a.device)
    if a.stage == 'source':
        if a.output.exists():
            raise FileExistsError(f'Source cache already exists: {a.output}')
        names = read_json(Path(__file__).parent / 'configs/source_vocabulary.json')
        prompts = ['a photo of a ' + s.replace('_', ' ') + '.' for s in names]
        tokens = clip.tokenize(prompts)
        torch.backends.cudnn.benchmark = True
        model = build_model(a.checkpoint, 'CoOp').to(device)
        source_weights = []
        for token in tokens.split(100):
            f = model.encode_text(token.to(device))
            source_weights.append((f / f.norm(dim=-1, keepdim=True)).cpu())
        del model
        torch.cuda.empty_cache()
        torch.backends.cudnn.benchmark = False
        model = build_model(a.checkpoint, 'LFA')
        projections = dict(visual_projection=model.visual.proj.detach().float().cpu().clone(),
                           text_projection=model.text_projection.detach().float().cpu().clone())
        # Capture native text dtype before float conversion, as in the executed code.
        text = TextEncoder(model, 512, 512).to(device).float().eval().requires_grad_(False)
        features = []
        for token in tokens.split(32):
            token = token.to(device)
            output = text(token)
            features.append(output[:, torch.arange(len(token), device=device), token.argmax(-1)].permute(1, 0, 2).cpu())
        all_text = torch.cat(features)
        if all_text.shape != (1000, 12, 512) or all_text.dtype != torch.float16:
            raise ValueError('Unexpected native text feature precision or shape')
        save(a.output, dict(text=all_text, **projections, prompts=prompts,
                           sim_source_weights=torch.cat(source_weights), clip_sha256=CLIP_SHA))
        print(a.output)
        return
    rows = cache_rows([read_json(path) for path in a.manifest])
    source = torch.load(a.source, map_location='cpu', weights_only=True)
    if source['clip_sha256'] != CLIP_SHA or 'sim_source_weights' not in source:
        raise ValueError('Create source.pt using this cache command first')
    a.output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (a.output / '.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (a.output / 'rows.json').exists() and read_json(a.output / 'rows.json') != rows:
        raise ValueError('Output directory contains a different image list')
    write_json(a.output / 'rows.json', rows)
    def loader(batch):
        return DataLoader(Images(a.data_root, rows), batch_size=batch, shuffle=False,
                          num_workers=a.workers, pin_memory=True,
                          persistent_workers=a.workers > 0)
    final = a.output / 'final.pt'
    if not final.exists():
        torch.backends.cudnn.benchmark = True
        model = build_model(a.checkpoint, 'CoOp').to(device)
        outputs = []
        for x, indices in loader(128):
            raw = model.encode_image(x.to(device, non_blocking=True))
            outputs.append((raw / raw.norm(dim=-1, keepdim=True)).half().cpu())
            print(f'SiM final features: {int(indices[-1]) + 1}/{len(rows)}', flush=True)
        save(final, dict(features_half=torch.cat(outputs), rows=rows, rows_hash=digest(rows),
                         source_weights=source['sim_source_weights'], clip_sha256=CLIP_SHA))
        del model, outputs
        torch.cuda.empty_cache()
    if (a.output / 'identity.json').exists():
        info = read_json(a.output / 'identity.json')
        if info['rows_hash'] != digest(rows) or info['clip_sha256'] != CLIP_SHA:
            raise ValueError('Layer cache identity mismatch')
        print('Cache already complete:', a.output)
        return
    torch.backends.cudnn.benchmark = False
    model = build_model(a.checkpoint, 'LFA')
    # The original cache constructed TextEncoder before ImageEncoder.
    text = TextEncoder(model, 512, 512).to(device).float().eval().requires_grad_(False)
    image = ImageEncoder(model, 768, 512).to(device).float().eval().requires_grad_(False)
    partial = a.output / 'layers.partial.npy'
    array = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float32, shape=(len(rows), 12, 768))
    for x, indices in loader(64):
        f = image(x.to(device, non_blocking=True)).permute(1, 0, 2).cpu().numpy()
        array[int(indices[0]):int(indices[-1]) + 1] = f
        print(f'LFA layer features: {int(indices[-1]) + 1}/{len(rows)}', flush=True)
    array.flush()
    del array
    path = a.output / 'layers.npy'
    partial.replace(path)
    write_json(a.output / 'identity.json', dict(state='complete', rows_hash=digest(rows),
        shape=[len(rows), 12, 768], dtype='float32', clip_sha256=CLIP_SHA, sha256=sha256(path)))


if __name__ == '__main__':
    main()
