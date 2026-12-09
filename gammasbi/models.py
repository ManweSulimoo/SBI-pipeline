"""
models.py -- Le réseau de compression de la SBI.

Dans un module de la bibliothèque (et pas dans un script) : torch.save enregistre la classe par
son module, et un script lancé directement s'appelle "__main__" ; les posteriors sauvegardés ne
pourraient pas être relus ailleurs.
"""
import torch.nn as nn

LATENT_DIM = 16


class SummaryMLP(nn.Module):
    """Résumés (centrés-réduits par sbi) -> LATENT_DIM nombres : l'« espace latent »."""

    def __init__(self, in_dim, latent_dim=LATENT_DIM, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, latent_dim))

    def forward(self, x):
        return self.net(x)
