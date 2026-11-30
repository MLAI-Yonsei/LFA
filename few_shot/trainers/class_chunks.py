"""Batch native class-independent attention without changing dropout calls."""
import torch


def class_attention(model, image_query, chunk_size=16):
    cross_classes, self_classes = [], []
    prototypes = model.text_features
    for start in range(0, len(prototypes), chunk_size):
        # Keep the native per-class casts, device transfers, dropout shapes and
        # RNG order. One dropout on the whole chunk would change CUDA masks.
        dropped = []
        for text in prototypes[start:start + chunk_size]:
            text = text.type(torch.float32).to(model.device)
            dropped.append(model.dropout(text))
        count = len(dropped)
        layers, templates, width = dropped[0].shape
        text = torch.stack(dropped).permute(1, 0, 2,
                                            3).reshape(layers,
                                                       count * templates,
                                                       width)
        cross = model.text_encoder.cross_attention(
            text,
            image_query.type(torch.float32).to(model.device))
        self_features = model.text_encoder.self_attention(text)
        # This is the existing native template mean, still after attention and
        # before normalization. Keep all classes, layers and templates.
        cross_classes.append(
            cross.reshape(cross.shape[0], count, templates,
                          cross.shape[-1]).permute(1, 0, 2, 3).mean(2))
        self_classes.append(
            self_features.reshape(count, templates,
                                  self_features.shape[-1]).mean(1))
    return torch.cat(cross_classes), torch.cat(self_classes)
