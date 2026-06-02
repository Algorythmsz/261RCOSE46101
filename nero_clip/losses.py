"""Joint training losses (paper Sec 3.3).

  L = lam * L_MCQ + (1 - lam) * L_retrieval

L_MCQ:        per-row 4-way softmax cross-entropy over 4 MCQ candidate captions
L_retrieval:  symmetric in-batch InfoNCE
"""
import torch
import torch.nn.functional as F


def mcq_loss(adapter, text_feats, img_feats, correct, tau: float = 50.0):
    """
    text_feats: (N, 4, d) frozen CLIP text embeddings
    img_feats:  (N, d) frozen CLIP image embeddings
    correct:    (N,) indices in {0,1,2,3}
    """
    N, K, D = text_feats.shape
    z = adapter(text_feats.reshape(N * K, D)).reshape(N, K, D)
    z = F.normalize(z, dim=-1)
    img = F.normalize(img_feats, dim=-1)
    logits = tau * (z * img.unsqueeze(1)).sum(-1)        # (N, 4)
    return F.cross_entropy(logits, correct)


def retrieval_loss(adapter, text_feats, img_feats, tau: float = 50.0):
    """Symmetric in-batch InfoNCE."""
    z_t = F.normalize(adapter(text_feats), dim=-1)
    z_i = F.normalize(img_feats, dim=-1)
    logits = tau * z_t @ z_i.t()
    labels = torch.arange(logits.size(0), device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) +
                  F.cross_entropy(logits.t(), labels))
