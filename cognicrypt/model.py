"""
Transformer-Based Path Constraint Classifier — Algorithm 2.

Architecture from Table 2:
  - Token Embedding:     d_model=512      → 15.7M params
  - Positional Encoding: sinusoidal, max_len=2048
  - Transformer Encoder: 6 layers, 8 heads, d_ff=2048 → 18.9M params
  - Classification Head: MLP: 512→256→1   → 131K params
  - Total:               34.7M params
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

from cognicrypt.config import ClassifierConfig
from cognicrypt.classifier.features import FeatureExtractor

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding (Table 2 row 2)."""

    def __init__(self, d_model: int, max_len: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TransformerClassifierModel(nn.Module):
    """
    Transformer encoder classifier (Table 2).

    Input:  Feature sequence of shape (batch, seq_len, d_model)
    Output: Maliciousness logit of shape (batch, 1)
    """

    def __init__(self, config: ClassifierConfig):
        super().__init__()
        self.config = config

        # Token embedding: project feature_dim → d_model
        self.input_projection = nn.Linear(config.feature_dim, config.d_model)

        # CLS token (learnable)
        self.cls_token = nn.Parameter(torch.randn(1, 1, config.d_model))

        # Positional encoding
        self.pos_encoder = PositionalEncoding(
            config.d_model, config.max_seq_len, config.dropout
        )

        # Transformer encoder (Table 2 row 3)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_ff,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=config.n_layers
        )

        # Classification head: MLP 512 → 256 → 1 (Table 2 row 4)
        self.classifier_head = nn.Sequential(
            nn.Linear(config.d_model, config.d_model // 2),  # 512 → 256
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model // 2, 1),  # 256 → 1
        )

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Algorithm 2 implementation.

        Args:
            x: (batch, seq_len, feature_dim) — concatenated features.

        Returns:
            Logit of shape (batch, 1).
        """
        batch_size = x.size(0)

        # Project to d_model
        x = self.input_projection(x)  # (batch, seq_len, d_model)

        # Prepend CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (batch, seq_len+1, d_model)

        # Positional encoding (Algorithm 2, line 8)
        x = self.pos_encoder(x)

        # Transformer encoder (Algorithm 2, line 8)
        h = self.transformer_encoder(x)  # (batch, seq_len+1, d_model)

        # CLS token representation (Algorithm 2, line 9)
        h_cls = h[:, 0]  # (batch, d_model)

        # Classification head (Algorithm 2, lines 10-11)
        z = self.classifier_head(h_cls)  # (batch, 1)
        return z


class VulnerabilityClassifier:
    """
    High-level classifier wrapping the transformer model and feature extractor.

    Handles:
      - Feature extraction (Algorithm 4)
      - Classification (Algorithm 2)
      - Model loading/saving
    """

    def __init__(self, config: ClassifierConfig | None = None, device: str = "cpu"):
        self.config = config or ClassifierConfig()
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.feature_extractor = FeatureExtractor(self.config)
        self.model = TransformerClassifierModel(self.config).to(self.device)
        self.model.eval()
        logger.info(
            "VulnerabilityClassifier initialized: %d params, device=%s",
            sum(p.numel() for p in self.model.parameters()),
            self.device,
        )

    def classify(
        self,
        state: Any,
        concrete_trace: list[Any],
        engine: Any = None,
    ) -> tuple[str, float]:
        """
        Algorithm 2: Classify a path constraint.

        Args:
            state: Symbolic state from concolic engine.
            concrete_trace: Concrete execution trace.
            engine: ConcolicEngine instance.

        Returns:
            (label, score) where label ∈ {"MALICIOUS", "BENIGN"}
            and score ∈ [0, 1].
        """
        # Feature extraction (Algorithm 2, lines 1-4 via Algorithm 4)
        features = self.feature_extractor.extract(state, concrete_trace, engine)

        # Convert to tensor: (1, 1, feature_dim)
        x = torch.tensor(features, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        x = x.to(self.device)

        # Forward pass (Algorithm 2, lines 8-11)
        with torch.no_grad():
            logit = self.model(x)
            score = torch.sigmoid(logit).item()

        # Algorithm 2, line 12: threshold decision
        label = "MALICIOUS" if score >= self.config.threshold else "BENIGN"
        return label, score

    def classify_batch(
        self, features_batch: np.ndarray
    ) -> list[tuple[str, float]]:
        """Classify a batch of pre-extracted feature vectors."""
        x = torch.tensor(features_batch, dtype=torch.float32).unsqueeze(1)
        x = x.to(self.device)

        with torch.no_grad():
            logits = self.model(x)
            scores = torch.sigmoid(logits).squeeze(-1).cpu().numpy()

        results = []
        for score in scores:
            label = "MALICIOUS" if score >= self.config.threshold else "BENIGN"
            results.append((label, float(score)))
        return results

    def save(self, path: str | Path) -> None:
        """Save model weights."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info("Classifier saved to %s", path)

    def load(self, path: str | Path) -> None:
        """Load model weights."""
        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        logger.info("Classifier loaded from %s", path)
