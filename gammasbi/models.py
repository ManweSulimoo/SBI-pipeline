"""
models.py -- The compression network of the SBI.

In a module of the library (and not in a script): torch.save records the class by its
module, and a script run directly is called "__main__"; the saved posteriors could
not be read elsewhere.
"""
import torch.nn as nn

LATENT_DIM = 16


class SummaryMLP(nn.Module):
    """Summaries (standardised by sbi) -> LATENT_DIM numbers: the "latent space".

    Three linear layers with GELU activations: in_dim -> hidden -> hidden -> latent_dim.

    Attributes:
        net (nn.Sequential): the layers.
    """

    def __init__(self, in_dim, latent_dim=LATENT_DIM, hidden=256):
        """Builds the layers.

        Args:
            in_dim (int): size of the input vector (160, 184, 336 or 360 depending on the variant).
            latent_dim (int): number of compressed numbers.
            hidden (int): width of the two hidden layers.
        """
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, latent_dim))

    def forward(self, x):
        """Latent vectors (batch, latent_dim) of the standardised summaries x (batch, in_dim)."""
        return self.net(x)
