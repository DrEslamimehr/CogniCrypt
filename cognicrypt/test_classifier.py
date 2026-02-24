"""Tests for the Vulnerability Classifier."""

import numpy as np
import pytest
import torch

from cognicrypt.config import ClassifierConfig
from cognicrypt.classifier.model import (
    TransformerClassifierModel,
    VulnerabilityClassifier,
    PositionalEncoding,
)
from cognicrypt.classifier.features import FeatureExtractor


class TestPositionalEncoding:
    def test_shape(self):
        pe = PositionalEncoding(d_model=512, max_len=2048)
        x = torch.randn(2, 100, 512)
        out = pe(x)
        assert out.shape == (2, 100, 512)

    def test_deterministic(self):
        pe = PositionalEncoding(d_model=512, max_len=2048, dropout=0.0)
        x = torch.zeros(1, 10, 512)
        out = pe(x)
        # Should not be all zeros due to positional encoding
        assert out.abs().sum() > 0


class TestTransformerClassifierModel:
    def test_architecture_params(self):
        """Verify model matches Table 2 (~34.7M params)."""
        config = ClassifierConfig()
        model = TransformerClassifierModel(config)
        total_params = sum(p.numel() for p in model.parameters())
        # Allow some variance but should be in the right ballpark
        assert total_params > 30_000_000
        assert total_params < 40_000_000

    def test_forward_shape(self):
        config = ClassifierConfig()
        model = TransformerClassifierModel(config)
        x = torch.randn(4, 1, config.feature_dim)  # batch=4, seq=1
        out = model(x)
        assert out.shape == (4, 1)

    def test_output_range(self):
        config = ClassifierConfig()
        model = TransformerClassifierModel(config)
        x = torch.randn(2, 1, config.feature_dim)
        with torch.no_grad():
            logit = model(x)
            score = torch.sigmoid(logit)
        assert (score >= 0).all()
        assert (score <= 1).all()


class TestFeatureExtractor:
    def test_output_dim(self):
        config = ClassifierConfig(feature_dim=512)
        extractor = FeatureExtractor(config)
        # Create a mock state-like object
        class MockState:
            class solver:
                constraints = []
        features = extractor.extract(MockState(), [], None)
        assert features.shape == (512,)
        assert features.dtype == np.float32

    def test_syscall_encoding(self):
        extractor = FeatureExtractor()
        bag = extractor._bag_of_syscalls(["read", "write", "execve", "read"])
        assert bag[0] == 2.0  # read appears twice
        assert bag[1] == 1.0  # write once
        assert bag[52] == 1.0  # execve


class TestVulnerabilityClassifier:
    def test_classify_returns_correct_format(self):
        classifier = VulnerabilityClassifier(device="cpu")
        class MockState:
            class solver:
                constraints = []
        label, score = classifier.classify(MockState(), [])
        assert label in ("MALICIOUS", "BENIGN")
        assert 0.0 <= score <= 1.0

    def test_save_load(self, tmp_path):
        config = ClassifierConfig()
        c1 = VulnerabilityClassifier(config, device="cpu")
        path = tmp_path / "model.pt"
        c1.save(path)
        assert path.exists()

        c2 = VulnerabilityClassifier(config, device="cpu")
        c2.load(path)

    def test_batch_classify(self):
        classifier = VulnerabilityClassifier(device="cpu")
        features = np.random.randn(8, 512).astype(np.float32)
        results = classifier.classify_batch(features)
        assert len(results) == 8
        for label, score in results:
            assert label in ("MALICIOUS", "BENIGN")
            assert 0.0 <= score <= 1.0
