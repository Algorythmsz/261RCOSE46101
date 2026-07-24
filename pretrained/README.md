# Pretrained NeRo-CLIP adapter

`nero_lam0.75.pt` — a trained rank-8 negation adapter (λ=0.75), ready to load
without retraining.

- State dict: `down.weight` (8×512), `up.weight` (512×8), matching `nero_clip/adapter.py`.
- Trained with the joint MCQ + retrieval objective (paper Sec 3.3).
- **Note:** trained on HuggingFace CLIP `openai/clip-vit-base-patch32` embeddings for
  the CLIP Lab demo (which uses HF CLIP). Reproduced held-out COCO MCQ-Neg:
  CLIP 39.66 → NeRo 54.99 (paper's open_clip result: 54.70).

Load into `TextAdapter(dim=512, rank=8)` via `torch.load`, or with the CLIP Lab
helper `NeRoAdapter.load`.
