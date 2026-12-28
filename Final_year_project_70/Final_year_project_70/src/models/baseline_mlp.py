"""Standard baseline MLP (without feature attention) for controlled ablation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.models.custom_attention_model import get_activation


class StandardMLP(nn.Module):
    """Baseline feed-forward MLP mirroring FeatureAttentionMLP without attention gates."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Optional[List[int]] = None,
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
        self.dropout = float(dropout)
        self.activation_name = activation
        self.use_batch_norm = bool(use_batch_norm)
        self.num_classes = int(num_classes)

        self.input_norm = nn.LayerNorm(self.input_dim)

        layers: List[nn.Module] = []
        prev_dim = self.input_dim
        for h_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, int(h_dim)))
            if self.use_batch_norm:
                layers.append(nn.BatchNorm1d(int(h_dim)))
            layers.append(get_activation(self.activation_name))
            layers.append(nn.Dropout(self.dropout))
            prev_dim = int(h_dim)

        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, self.num_classes)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def get_config(self) -> Dict:
        return {
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "activation": self.activation_name,
            "use_batch_norm": self.use_batch_norm,
            "num_classes": self.num_classes,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.input_norm(x)
        hidden = self.backbone(x_norm)
        logits = self.classifier(hidden)
        if self.num_classes == 1:
            logits = logits.squeeze(-1)
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        logits = self.forward(x)
        if self.num_classes == 1:
            return torch.sigmoid(logits)
        return torch.softmax(logits, dim=-1)

    def save_checkpoint(self, path: Path, extra_metadata: Optional[Dict] = None) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_class": "StandardMLP",
            "config": self.get_config(),
            "state_dict": self.state_dict(),
            "metadata": extra_metadata or {},
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load_checkpoint(cls, path: Path, device: str = "cpu") -> Tuple["StandardMLP", Dict]:
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls(**payload["config"])
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model, payload.get("metadata", {})
