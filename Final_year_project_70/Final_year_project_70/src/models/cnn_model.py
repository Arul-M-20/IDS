"""Optional experimental 1D-CNN baseline for tabular network traffic features.

NOTE: Tabular flow feature column ordering is arbitrary, so convolutions capture
local co-occurring feature patterns only as an experimental comparison baseline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class Tabular1DCNN(nn.Module):
    """Lightweight 1D-CNN baseline operating across normalized tabular features."""

    def __init__(
        self,
        input_dim: int,
        channels: Optional[List[int]] = None,
        kernel_size: int = 3,
        fc_dim: int = 64,
        dropout: float = 0.3,
        num_classes: int = 1,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")

        self.input_dim = int(input_dim)
        self.channels = list(channels) if channels else [32, 64]
        self.kernel_size = int(kernel_size)
        self.fc_dim = int(fc_dim)
        self.dropout = float(dropout)
        self.num_classes = int(num_classes)

        pad = self.kernel_size // 2
        conv_layers: List[nn.Module] = []
        in_ch = 1
        for out_ch in self.channels:
            conv_layers.extend(
                [
                    nn.Conv1d(in_ch, int(out_ch), kernel_size=self.kernel_size, padding=pad),
                    nn.BatchNorm1d(int(out_ch)),
                    nn.GELU(),
                    nn.Dropout(self.dropout * 0.5),
                ]
            )
            in_ch = int(out_ch)

        self.conv = nn.Sequential(*conv_layers)
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch * 4, self.fc_dim),
            nn.BatchNorm1d(self.fc_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.fc_dim, self.num_classes),
        )

    def get_config(self) -> Dict:
        return {
            "input_dim": self.input_dim,
            "channels": self.channels,
            "kernel_size": self.kernel_size,
            "fc_dim": self.fc_dim,
            "dropout": self.dropout,
            "num_classes": self.num_classes,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Shape: (batch, features) -> (batch, 1, features)
        feat = self.conv(x.unsqueeze(1))
        pooled = self.pool(feat)
        logits = self.head(pooled)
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
            "model_class": "Tabular1DCNN",
            "config": self.get_config(),
            "state_dict": self.state_dict(),
            "metadata": extra_metadata or {},
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load_checkpoint(cls, path: Path, device: str = "cpu") -> Tuple["Tabular1DCNN", Dict]:
        payload = torch.load(path, map_location=device, weights_only=False)
        model = cls(**payload["config"])
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model, payload.get("metadata", {})
