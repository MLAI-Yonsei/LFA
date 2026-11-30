"""Register the pinned CLIP-Adapter trainer with the local CLIP model loader."""

from functools import cache

from .lfa_clip_adapter import load_clip_to_cpu
from .upstream import checkout_source, load_source_module

SOURCE_URL = "https://github.com/gaopengcuhk/CLIP-Adapter.git"
SOURCE_COMMIT = "08d07f8b2ecafc6f1479fe636b26d464d7a5574e"


@cache
def register_clip_adapter():
    source = checkout_source("CLIP-Adapter", SOURCE_URL, SOURCE_COMMIT)
    module = load_source_module(
        "_lfa_upstream_clip_adapter", source / "clip_adapter.py"
    )
    module.load_clip_to_cpu = load_clip_to_cpu

    # The Table 2 recipe uses the 512-dimensional ViT-B/16 image projection.
    initialize_adapter = module.Adapter.__init__

    def initialize_vit_adapter(self, _width, reduction=4):
        initialize_adapter(self, 512, reduction)

    module.Adapter.__init__ = initialize_vit_adapter
    return module


def __getattr__(name):
    if name in {"Adapter", "CLIP_Adapter", "CUSTOM_TEMPLATES", "CustomCLIP", "TextEncoder"}:
        return getattr(register_clip_adapter(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
