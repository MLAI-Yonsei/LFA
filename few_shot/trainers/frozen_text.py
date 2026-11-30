"""Memoize the constant upstream text graph in the fixed native LFA recipe.

The runner loads its frozen base before the first forward and uses final-step
evaluation. Moving/reloading/unfreezing this model after first use is outside
this diagnostic's supported protocol; construct a fresh model instead.
"""
import torch
from torch import nn


def frozen_text_features(model, prompts, tokenized_prompts, deeper=None):
    assert not torch.is_autocast_enabled() and not torch.is_autocast_cpu_enabled()
    cached = getattr(model, '_frozen_text_layers', None)
    if cached is None:
        upstream = (model.prompt_learner, model.text_encoder.transformer,
                    model.text_encoder.ln_final)
        assert all(not p.requires_grad for module in upstream
                   for p in module.parameters())
        assert not model.text_encoder.positional_embedding.requires_grad
        assert not prompts.requires_grad
        for module in upstream:
            for layer in module.modules():
                assert not isinstance(layer, nn.modules.batchnorm._BatchNorm)
                if isinstance(layer, (nn.Dropout, nn.MultiheadAttention)):
                    assert (layer.p if isinstance(layer, nn.Dropout)
                            else layer.dropout) == 0
        encoded = (model.text_encoder(prompts) if deeper is None else
                   model.text_encoder(prompts, deeper))
        cached = encoded[:, torch.arange(encoded.shape[1]),
                         tokenized_prompts.argmax(dim=-1)]
        cached = cached.type(torch.float32).to(model.device)
        assert not cached.requires_grad
        model._frozen_text_layers = cached
    return cached
