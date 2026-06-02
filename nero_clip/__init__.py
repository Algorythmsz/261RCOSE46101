"""NeRo-CLIP: Negation-Routed adapter for frozen CLIP.

Re-exports from the modules below to make `import nero_clip` ergonomic.
The implementation is unchanged from the code that produced the paper
numbers (train_rank_sweep_joint_paper.py).
"""
from .adapter import TextAdapter
from .router import NEG_PATTERN, is_negated
from .data import (
    load_mcq_split, load_retrieval_split,
    encode_text, encode_images,
)
from .losses import mcq_loss, retrieval_loss
from .inference import eval_mcq_routed, eval_retrieval_routed, eval_mcq_val

__all__ = [
    "TextAdapter",
    "NEG_PATTERN", "is_negated",
    "load_mcq_split", "load_retrieval_split",
    "encode_text", "encode_images",
    "mcq_loss", "retrieval_loss",
    "eval_mcq_routed", "eval_retrieval_routed", "eval_mcq_val",
]
