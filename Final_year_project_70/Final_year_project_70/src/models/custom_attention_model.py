"""JARVIS — Custom Feature-Attention MLP built from scratch in PyTorch for tabular NIDS.

JARVIS is our team's independently implemented and trained neural network
(NOT a pretrained model or LLM wrapper).

Architecture:
    Input Network Features
        -> Feature Normalization (LayerNorm with learnable scale/shift)
        -> Raw Feature Attention Gate (interpretable per-feature weights)
        -> Feature Projection Layer (Linear + optional BatchNorm + Activation)
        -> Feature Attention Module (Squeeze-and-Excitation / gating with residual)
        -> Fully Connected Blocks (configurable hidden_dims, BN, Activation, Dropout)
        -> Binary Classification Head (single logit; sigmoid for probabilities)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


def get_activation(name: str) -> nn.Module:
    """Return a PyTorch activation module by name."""
    key = name.strip().lower()
    if key == "relu":
        return nn.ReLU()
    if key == "leaky_relu":
        return nn.LeakyReLU(negative_slope=0.1)
    if key == "silu" or key == "swish":
        return nn.SiLU()
    if key == "elu":
        return nn.ELU()
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation function: {name}")


class FeatureAttentionModule(nn.Module):
    """Adaptive per-dimension feature gating with residual connection.

    Learns soft attention weights in (0, 1) for each projected feature
    conditioned on the full flow representation, allowing the network to
    emphasize informative intrusion signals and suppress noisy attributes.
    """

    def __init__(self, feature_dim: int, attention_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        bottleneck = max(8, attention_dim)
        self.gate = nn.Sequential(
            nn.Linear(feature_dim, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, feature_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        weights = self.gate(x)
        # Residual modulation preserves gradient flow even if a gate saturates low.
        attended = self.norm(x + x * weights)
        return attended, weights


class FeatureAttentionMLP(nn.Module):
    """Custom PyTorch neural network with Feature Attention for intrusion detection."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Optional[List[int]] = None,
        projection_dim: int = 128,
        attention_dim: int = 64,
        dropout: float = 0.3,
        activation: str = "gelu",
        use_batch_norm: bool = True,
        num_classes: int = 1,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")

        self.input_dim = int(input_dim)
        self.hidden_dims = list(hidden_dims) if hidden_dims else [256, 128, 64]
        self.projection_dim = int(projection_dim)
        self.attention_dim = int(attention_dim)
        self.dropout = float(dropout)
        self.activation_name = activation
        self.use_batch_norm = bool(use_batch_norm)
        self.num_classes = int(num_classes)

        # Stage 1: Input feature normalization
        self.input_norm = nn.LayerNorm(self.input_dim)

        # Stage 2: Feature projection layer
        proj_layers: List[nn.Module] = [nn.Linear(self.input_dim, self.projection_dim)]
        if self.use_batch_norm:
            proj_layers.append(nn.BatchNorm1d(self.projection_dim))
        proj_layers.append(get_activation(self.activation_name))
        proj_layers.append(nn.Dropout(self.dropout * 0.5))
        self.feature_projection = nn.Sequential(*proj_layers)

        # Stage 3: Feature attention module (with optional raw-feature gating for interpretability)
        self.raw_feature_gate = nn.Sequential(
            nn.Linear(self.input_dim, max(8, self.attention_dim // 2)),
            nn.GELU(),
            nn.Linear(max(8, self.attention_dim // 2), self.input_dim),
            nn.Sigmoid(),
        )
        self.feature_attention = FeatureAttentionModule(
            feature_dim=self.projection_dim,
            attention_dim=self.attention_dim,
            dropout=self.dropout * 0.5,
        )

        # Stage 4: Fully connected classification backbone
        blocks: List[nn.Module] = []
        prev_dim = self.projection_dim
        for h_dim in self.hidden_dims:
            blocks.append(nn.Linear(prev_dim, int(h_dim)))
            if self.use_batch_norm:
                blocks.append(nn.BatchNorm1d(int(h_dim)))
            blocks.append(get_activation(self.activation_name))
            blocks.append(nn.Dropout(self.dropout))
            prev_dim = int(h_dim)
        self.backbone = nn.Sequential(*blocks)

        # Stage 5: Classification head (returns raw logits for numerical stability with BCEWithLogitsLoss)
        self.classifier = nn.Linear(prev_dim, self.num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def get_config(self) -> Dict:
        return {
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "projection_dim": self.projection_dim,
            "attention_dim": self.attention_dim,
            "dropout": self.dropout,
            "activation": self.activation_name,
            "use_batch_norm": self.use_batch_norm,
            "num_classes": self.num_classes,
        }

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        x_norm = self.input_norm(x)
        raw_attn = self.raw_feature_gate(x_norm)
        x_gated = x_norm * raw_attn

        projected = self.feature_projection(x_gated)
        attended, proj_attn = self.feature_attention(projected)
        hidden = self.backbone(attended)
        logits = self.classifier(hidden)
        if self.num_classes == 1:
            logits = logits.squeeze(-1)

        if return_attention:
            return logits, {"raw_attention": raw_attn, "projection_attention": proj_attn}
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return class-1 (ATTACK) probabilities in [0, 1]."""
        self.eval()
        logits = self.forward(x)
        if self.num_classes == 1:
            return torch.sigmoid(logits)
        return torch.softmax(logits, dim=-1)

    def save_checkpoint(self, path: Path, extra_metadata: Optional[Dict] = None) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_class": "FeatureAttentionMLP",
            "config": self.get_config(),
            "state_dict": self.state_dict(),
            "metadata": extra_metadata or {},
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load_checkpoint(cls, path: Path, device: str = "cpu") -> Tuple["FeatureAttentionMLP", Dict]:
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls(**payload["config"])
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model, payload.get("metadata", {})
