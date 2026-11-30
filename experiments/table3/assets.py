"""Identifiers for the CLIP weights used by the efficiency benchmark."""

import hashlib


CLIP_SHA = "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f"
HF_CLIP_SHA = "ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0"
OPENAI_CLIP = f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA}/ViT-B-16.pt"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path}: expected SHA-256 {expected}, got {actual}")
    return actual
