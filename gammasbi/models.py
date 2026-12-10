"""
models.py -- The compression network of the SBI.

In a module of the library (and not in a script): torch.save records the class by its
module, and a script run directly is called "__main__"; the saved posteriors could
not be read elsewhere.
"""
import torch.nn as nn

LATENT_DIM = 16


class SummaryMLP(nn.Module):
    """Summaries (standardised by sbi) -> LATENT_DIM numbers: the "latent space"."""

    def __init__(self, in_dim, latent_dim=LATENT_DIM, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, latent_dim))

    def forward(self, x):
        return self.net(x)
