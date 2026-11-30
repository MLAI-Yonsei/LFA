"""Bind an output workspace to datasets and the original CLIP checkpoint."""
import argparse
import json
from pathlib import Path

from .paths import REPO, RUN_ROOT, code_hashes, file_hash

CLIP_SHA = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'


def write_once(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text()) != obj:
        raise ValueError(f'Different existing workspace configuration: {path}')
    path.write_text(json.dumps(obj, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    a = p.parse_args()
    data, checkpoint = a.data_root.resolve(), a.checkpoint.resolve()
    if not data.is_dir() or file_hash(checkpoint) != CLIP_SHA:
        raise ValueError('Expected a dataset directory and the original OpenAI ViT-B-16.pt')
    write_once(RUN_ROOT / 'settings.json', dict(data_root=str(data), checkpoint=str(checkpoint)))
    for method in ['prolip', 'prolip_lfa', 'clip_svd', 'shared']:
        for directory in ['state', 'configs', 'results', 'checkpoints', 'manifests', 'features', 'projections']:
            (RUN_ROOT / method / directory).mkdir(parents=True, exist_ok=True)
    link = RUN_ROOT / 'prolip/data'
    if link.exists() or link.is_symlink():
        if link.resolve() != data:
            raise ValueError('ProLIP data link points to a different directory')
    else:
        link.symlink_to(data, target_is_directory=True)
    hashes = code_hashes()
    common = dict(code_hashes=hashes, backbone='ViT-B/16', shots=16,
                  clip_sha256=CLIP_SHA, selection='Fixed final training length; no test selection')
    write_once(RUN_ROOT / 'prolip_lfa/configs/protocol.json', dict(**common,
        method='ProLIP projection initialization followed by native LFA training',
        rates=[1e-5, 1e-4, 1e-3, 1e-2], variants=['full', 'text_last'],
        source_projection_trainable_in_lfa=True))
    # SVD protocols are finalized by clip_svd.prepare after decomposition.
    write_once(RUN_ROOT / 'clip_svd/configs/protocol_base.json', dict(**common,
        source_commit='fd0983746065ffbf5432ab3a3e465ba896f25d87'))
    print('Workspace:', RUN_ROOT)


if __name__ == '__main__':
    main()
