"""
Dataset Generation Pipeline.

Supports:
  1. Feature extraction from real binary samples (EMBER, Malimg, SOREL-20M).
  2. Synthetic feature generation for training/testing the classifier.
  3. AI-Gen-Malware dataset construction (Section 6.1, Table 4):
     - 2,500 LLM-generated samples across 10 categories.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np

from cognicrypt.config import CogniCryptConfig, ClassifierConfig
from cognicrypt.classifier.features import FeatureExtractor

logger = logging.getLogger(__name__)

# AI-Gen-Malware categories from Section 6.1
MALWARE_CATEGORIES = [
    "trojan",
    "ransomware",
    "spyware",
    "worm",
    "rootkit",
    "backdoor",
    "adware",
    "cryptominer",
    "bot",
    "polymorphic_self_modifying",
]


class DatasetGenerator:
    """
    Generate training datasets for the CogniCrypt classifier.

    Modes:
      1. `from_binaries()`: Extract features from real PE binaries.
      2. `synthetic()`: Generate synthetic features for development/testing.
      3. `from_ember()`: Load EMBER dataset features.
    """

    def __init__(self, config: ClassifierConfig | None = None):
        self.config = config or ClassifierConfig()
        self.feature_extractor = FeatureExtractor(self.config)

    def synthetic(
        self,
        n_malicious: int = 1250,
        n_benign: int = 1250,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic training data.

        Malicious samples have elevated values in syscall features
        (especially dangerous syscalls) and higher constraint complexity.

        Args:
            n_malicious: Number of malicious samples.
            n_benign: Number of benign samples.
            seed: Random seed.

        Returns:
            (features, labels) where features: (N, feature_dim), labels: (N,)
        """
        rng = np.random.RandomState(seed)
        dim = self.config.feature_dim
        N = n_malicious + n_benign

        features = np.zeros((N, dim), dtype=np.float32)
        labels = np.zeros(N, dtype=np.float32)

        for i in range(N):
            is_malicious = i < n_malicious
            labels[i] = 1.0 if is_malicious else 0.0

            if is_malicious:
                # Higher constraint complexity
                features[i, 0] = rng.uniform(10, 100)  # symbolic vars
                features[i, 1] = rng.uniform(5, 30)  # AST depth
                features[i, 2] = rng.uniform(0, 15)  # disjunctions
                features[i, 3] = rng.uniform(2, 20)  # bitwise ops

                # Elevated dangerous syscalls
                category = MALWARE_CATEGORIES[i % len(MALWARE_CATEGORIES)]
                features[i] = self._inject_category_features(
                    features[i], category, rng
                )

                # Higher CFG complexity
                features[i, dim - 4] = rng.uniform(50, 500)  # nodes
                features[i, dim - 3] = rng.uniform(60, 700)  # edges
                features[i, dim - 2] = rng.uniform(5, 50)  # cyclomatic
                features[i, dim - 1] = rng.uniform(2, 8)  # loop nesting
            else:
                # Lower constraint complexity
                features[i, 0] = rng.uniform(1, 20)
                features[i, 1] = rng.uniform(1, 10)
                features[i, 2] = rng.uniform(0, 3)
                features[i, 3] = rng.uniform(0, 5)

                # Normal syscall patterns
                for j in range(4, min(4 + 20, dim)):
                    features[i, j] = rng.poisson(2.0)

                # Simpler CFG
                features[i, dim - 4] = rng.uniform(5, 50)
                features[i, dim - 3] = rng.uniform(5, 60)
                features[i, dim - 2] = rng.uniform(1, 10)
                features[i, dim - 1] = rng.uniform(0, 2)

            # Add noise
            noise = rng.normal(0, 0.1, dim).astype(np.float32)
            features[i] += noise

        # Shuffle
        perm = rng.permutation(N)
        return features[perm], labels[perm]

    def _inject_category_features(
        self, features: np.ndarray, category: str, rng: np.random.RandomState
    ) -> np.ndarray:
        """Inject category-specific syscall patterns."""
        # Map categories to elevated syscall indices
        category_syscalls = {
            "trojan": [52, 34, 35, 53],  # execve, socket, connect, exit
            "ransomware": [2, 0, 1, 87],  # open, read, write, rename (via gettimeofday)
            "spyware": [0, 1, 35, 36],  # read, write, connect, sendto
            "worm": [50, 51, 34, 35],  # clone, fork, socket, connect
            "rootkit": [101, 5, 6, 1],  # ptrace, fstat, lstat, write
            "backdoor": [34, 35, 49, 52],  # socket, connect, bind, execve
            "adware": [1, 34, 35, 2],  # write, socket, connect, open
            "cryptominer": [50, 34, 36, 7],  # clone, socket, sendto, poll
            "bot": [34, 35, 36, 37],  # socket, connect, sendto, recvfrom
            "polymorphic_self_modifying": [10, 9, 1, 52],  # mprotect, mmap, write, execve
        }

        syscall_indices = category_syscalls.get(category, [52, 34, 35])
        for idx in syscall_indices:
            feature_idx = 4 + idx  # offset by constraint features
            if feature_idx < len(features):
                features[feature_idx] = rng.uniform(5, 30)

        return features

    def from_binaries(
        self,
        binary_dir: str,
        labels_file: Optional[str] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Extract features from a directory of PE binary files.

        Args:
            binary_dir: Directory containing binary files.
            labels_file: Optional CSV with columns [filename, label].

        Returns:
            (features, labels) arrays.
        """
        from cognicrypt.engine.concolic import ConcolicEngine

        binary_dir = Path(binary_dir)
        files = sorted(binary_dir.glob("*"))

        # Load labels if provided
        file_labels = {}
        if labels_file:
            import csv
            with open(labels_file) as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) >= 2:
                        file_labels[row[0]] = float(row[1])

        features_list = []
        labels_list = []

        for fpath in files:
            if not fpath.is_file():
                continue
            try:
                engine = ConcolicEngine(str(fpath))
                state = engine.get_initial_state()
                feat = self.feature_extractor.extract(state, [], engine)
                features_list.append(feat)

                label = file_labels.get(fpath.name, 0.0)
                labels_list.append(label)
            except Exception as e:
                logger.warning("Failed to process %s: %s", fpath.name, e)

        if not features_list:
            raise ValueError(f"No features extracted from {binary_dir}")

        return np.array(features_list), np.array(labels_list)

    def from_ember(
        self, ember_dir: str, max_samples: int = 10000
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Load features from the EMBER dataset (Table 4).

        Expects the EMBER dataset in the standard format with
        X_train.dat/y_train.dat files.
        """
        ember_dir = Path(ember_dir)

        try:
            import ember
            X, y = ember.read_vectorized_features(str(ember_dir))
            # Filter to labeled samples
            mask = y != -1
            X, y = X[mask][:max_samples], y[mask][:max_samples]

            # Project to our feature dimension
            if X.shape[1] != self.config.feature_dim:
                # Pad or truncate
                dim = self.config.feature_dim
                if X.shape[1] > dim:
                    X = X[:, :dim]
                else:
                    X = np.pad(X, ((0, 0), (0, dim - X.shape[1])))

            return X.astype(np.float32), y.astype(np.float32)
        except ImportError:
            logger.warning("ember package not installed, using synthetic data")
            return self.synthetic(max_samples // 2, max_samples // 2)

    def train_val_split(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        val_ratio: float = 0.2,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split features and labels into train/val sets."""
        rng = np.random.RandomState(seed)
        N = len(features)
        perm = rng.permutation(N)
        split = int(N * (1 - val_ratio))

        train_idx = perm[:split]
        val_idx = perm[split:]

        return (
            features[train_idx],
            labels[train_idx],
            features[val_idx],
            labels[val_idx],
        )
