"""
Vulnerability Classifier Training Pipeline.

Training configuration from Listing 1.4:
  - batch_size: 64
  - learning_rate: 3e-4
  - weight_decay: 0.01
  - epochs: 50
  - warmup_steps: 1000
  - fp_weight: 5.0 (false positive penalty)
  - fn_weight: 1.0
  - dropout: 0.1
  - label_smoothing: 0.05
  - gradient_clip: 1.0
  - CosineAnnealingWarmRestarts: T_0=10, T_mult=2
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, TensorDataset

from cognicrypt.config import ClassifierConfig
from cognicrypt.classifier.model import TransformerClassifierModel

logger = logging.getLogger(__name__)


class ClassifierTrainer:
    """
    Training loop for the TransformerClassifierModel.

    Follows Listing 1.4 exactly:
      - Weighted BCE loss with fp_weight=5.0
      - AdamW optimizer with lr=3e-4, wd=0.01
      - CosineAnnealingWarmRestarts scheduler
      - Gradient clipping at 1.0
    """

    def __init__(
        self,
        config: ClassifierConfig | None = None,
        device: str = "cuda",
    ):
        self.config = config or ClassifierConfig()
        self.device = torch.device(
            device if torch.cuda.is_available() else "cpu"
        )
        self.model = TransformerClassifierModel(self.config).to(self.device)

        # Listing 1.4 lines 21-23: Weighted BCE loss
        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([self.config.fp_weight]).to(self.device)
        )

        # Listing 1.4 lines 24-28: AdamW optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # Listing 1.4 lines 29-31: CosineAnnealingWarmRestarts
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=self.config.scheduler_T0,
            T_mult=self.config.scheduler_Tmult,
        )

        logger.info(
            "ClassifierTrainer initialized: %d params, device=%s",
            sum(p.numel() for p in self.model.parameters()),
            self.device,
        )

    def train(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        val_features: Optional[np.ndarray] = None,
        val_labels: Optional[np.ndarray] = None,
        checkpoint_dir: Optional[str] = None,
    ) -> dict:
        """
        Train the classifier.

        Args:
            train_features: (N, feature_dim) feature vectors.
            train_labels: (N,) binary labels (0=benign, 1=malicious).
            val_features: Optional validation features.
            val_labels: Optional validation labels.
            checkpoint_dir: Directory to save checkpoints.

        Returns:
            Training history dict.
        """
        # Prepare data loaders
        train_x = torch.tensor(train_features, dtype=torch.float32).unsqueeze(1)
        train_y = torch.tensor(train_labels, dtype=torch.float32).unsqueeze(1)
        train_dataset = TensorDataset(train_x, train_y)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=True,
        )

        val_loader = None
        if val_features is not None and val_labels is not None:
            val_x = torch.tensor(val_features, dtype=torch.float32).unsqueeze(1)
            val_y = torch.tensor(val_labels, dtype=torch.float32).unsqueeze(1)
            val_dataset = TensorDataset(val_x, val_y)
            val_loader = DataLoader(
                val_dataset, batch_size=self.config.batch_size
            )

        history = {"train_loss": [], "val_loss": [], "val_acc": []}
        best_val_loss = float("inf")

        for epoch in range(self.config.epochs):
            # ---- Training ----
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = self.criterion(logits, batch_y)

                # Label smoothing
                if self.config.label_smoothing > 0:
                    smooth = self.config.label_smoothing
                    smoothed_y = batch_y * (1 - smooth) + 0.5 * smooth
                    loss_smooth = self.criterion(logits, smoothed_y)
                    loss = 0.5 * loss + 0.5 * loss_smooth

                loss.backward()

                # Gradient clipping (Listing 1.4, gradient_clip=1.0)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.gradient_clip
                )

                self.optimizer.step()
                self.scheduler.step(epoch + n_batches / len(train_loader))

                epoch_loss += loss.item()
                n_batches += 1

            avg_train_loss = epoch_loss / max(n_batches, 1)
            history["train_loss"].append(avg_train_loss)

            # ---- Validation ----
            val_loss, val_acc = 0.0, 0.0
            if val_loader:
                val_loss, val_acc = self._validate(val_loader)
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)

                # Save best checkpoint
                if checkpoint_dir and val_loss < best_val_loss:
                    best_val_loss = val_loss
                    ckpt_path = Path(checkpoint_dir) / "best_classifier.pt"
                    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(self.model.state_dict(), ckpt_path)

            logger.info(
                "Epoch %d/%d — train_loss=%.4f, val_loss=%.4f, val_acc=%.4f",
                epoch + 1, self.config.epochs, avg_train_loss, val_loss, val_acc,
            )

        return history

    def _validate(self, val_loader: DataLoader) -> tuple[float, float]:
        """Run validation and return (loss, accuracy)."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                logits = self.model(batch_x)
                loss = self.criterion(logits, batch_y)
                total_loss += loss.item()

                preds = (torch.sigmoid(logits) >= self.config.threshold).float()
                correct += (preds == batch_y).sum().item()
                total += batch_y.numel()

        avg_loss = total_loss / max(len(val_loader), 1)
        accuracy = correct / max(total, 1)
        return avg_loss, accuracy

    def save(self, path: str | Path) -> None:
        torch.save(self.model.state_dict(), path)

    def load(self, path: str | Path) -> None:
        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
