"""Inference + evaluation utilities."""
import torch
import torch.nn.functional as F

from .router import is_negated


@torch.no_grad()
def eval_mcq_val(adapter, text_4xN, img, correct):
    """Validation MCQ accuracy — used only for best-epoch selection during training."""
    N, K, D = text_4xN.shape
    z = adapter(text_4xN.reshape(N * K, D)).reshape(N, K, D)
    z = F.normalize(z, dim=-1)
    img_n = F.normalize(img, dim=-1)
    sims = (z * img_n.unsqueeze(1)).sum(-1)
    return (sims.argmax(-1) == correct).float().mean().item() * 100


@torch.no_grad()
def eval_mcq_routed(adapter, text_4xN, img, correct, captions_2d):
    N, K, D = text_4xN.shape
    z_adapted = adapter(text_4xN.reshape(N * K, D)).reshape(N, K, D)
    z_out = text_4xN.clone()
    for i in range(N):
        for j in range(K):
            if is_negated(captions_2d[i][j]):
                z_out[i, j] = z_adapted[i, j]
    z_out = F.normalize(z_out, dim=-1)
    img_n = F.normalize(img, dim=-1)
    sims = (z_out * img_n.unsqueeze(1)).sum(-1)
    return (sims.argmax(-1) == correct).float().mean().item() * 100


@torch.no_grad()
def eval_retrieval_routed(adapter, text, img, captions, text_to_img_idx):
    z_adapted = adapter(text)
    z_out = text.clone()
    for i, cap in enumerate(captions):
        if is_negated(cap):
            z_out[i] = z_adapted[i]
    z_out = F.normalize(z_out, dim=-1)
    img_n = F.normalize(img, dim=-1)
    sims = z_out @ img_n.t()
    pred = sims.argmax(-1)
    gt = torch.tensor(text_to_img_idx, device=pred.device)
    return (pred == gt).float().mean().item() * 100
