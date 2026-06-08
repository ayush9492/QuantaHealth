"""Classical PyTorch MLP baseline for drug interaction severity classification.

This is the honest comparison point. If a 3-layer MLP on Morgan fingerprints
beats the quantum model (it probably will on a classical simulator), that's a
finding worth reporting.
"""
import torch
import torch.nn as nn

from src.utils.config import CONFIG


class ClassicalMLP(nn.Module):
    """3-layer MLP over PCA-reduced fingerprint features.

    We use PCA features (same as the hybrid model) so the comparison is apples-to-apples
    on the same input representation. A separate full-fingerprint baseline can be added.
    """

    def __init__(self, input_dim: int = None, n_classes: int = 3):
        super().__init__()
        input_dim = input_dim or CONFIG["featurization"]["fingerprint_bits"]  # 1024
        hidden = CONFIG["classical_model"]["hidden_dims"]
        dropout = CONFIG["classical_model"]["dropout"]

        layers = []
        prev = input_dim
        for h in hidden:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_classical(n_classes: int = 3) -> ClassicalMLP:
    """Factory."""
    return ClassicalMLP(n_classes=n_classes)