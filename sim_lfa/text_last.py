"""Executed Text-last-only ablation; only the import path was changed."""
from .head import CachedLFA


class TextLastLFA(CachedLFA):
    def __init__(self,visual_projection,text_projection,W,dropout=.2,beta=.9):
        # Exactly the original Full constructor and RNG order, not a trained head.
        super().__init__(visual_projection,text_projection,W,variant='full',dropout=dropout,beta=beta)
        self.variant='text_last'

    def prepare_text(self,text):
        return super().prepare_text(text[:,-1:])

    def similarities(self,image,text,prepared=None):
        # Restrict text BEFORE text dropout. Image dropout/aggregation keep all 12 layers.
        return super().similarities(image,text[:,-1:],prepared)
