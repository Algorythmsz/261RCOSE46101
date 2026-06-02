"""Rank-r residual text adapter (paper Sec 3.1).

    g_theta(z) = z + W_up . tanh(W_down . z)

W_up is initialized to zero so g_theta starts as the identity at step 0.
"""
import numpy as np
import torch
import torch.nn as nn


class TextAdapter(nn.Module):
    def __init__(self, dim: int = 512, rank: int = 8):
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up   = nn.Linear(rank, dim, bias=False)
        nn.init.kaiming_normal_(self.down.weight, a=np.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.act = nn.Tanh()

    def forward(self, z):
        return z + self.up(self.act(self.down(z)))
