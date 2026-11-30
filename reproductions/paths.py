"""User-configured runtime paths; no machine-specific paths in the source tree."""
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUN_ROOT = Path(os.environ.get('LFA_RUN_ROOT', REPO / 'work/transfer')).expanduser().resolve()
_config = RUN_ROOT / 'settings.json'
SETTINGS = json.loads(_config.read_text()) if _config.exists() else {}
DATA_ROOT = Path(SETTINGS.get('data_root', RUN_ROOT / 'data')).resolve()
CHECKPOINT = Path(SETTINGS.get('checkpoint', RUN_ROOT / 'ViT-B-16.pt')).resolve()


def file_hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def code_hashes():
    paths = [p for p in (REPO / 'reproductions').rglob('*')
             if p.is_file() and p.suffix in ('.py', '.yaml') and '__pycache__' not in p.parts]
    paths += list((REPO / 'few_shot/clip').glob('*.py'))
    paths += [REPO / 'few_shot/trainers/lfa.py', REPO / 'few_shot/trainers/class_chunks.py']
    paths += list((REPO / 'few_shot/configs/trainers/LFA').glob('*.yaml'))
    return {str(p.relative_to(REPO)): file_hash(p) for p in sorted(paths)}


def verify_code(protocol):
    for name, expected in protocol['code_hashes'].items():
        if file_hash(REPO / name) != expected:
            raise ValueError(f'Code changed after workspace setup: {name}; use a new workspace')
