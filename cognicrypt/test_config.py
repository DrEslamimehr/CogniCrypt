"""Tests for the CogniCrypt configuration module."""

import tempfile
from pathlib import Path

import pytest
import yaml

from cognicrypt.config import (
    CogniCryptConfig,
    ConcolicConfig,
    ClassifierConfig,
    LLMConfig,
    RLConfig,
    Z3Config,
)


class TestZ3Config:
    def test_defaults(self):
        cfg = Z3Config()
        assert cfg.timeout_ms == 30_000
        assert cfg.parallel_threads_max == 16

    def test_custom(self):
        cfg = Z3Config(timeout_ms=60_000, parallel_threads_max=32)
        assert cfg.timeout_ms == 60_000


class TestClassifierConfig:
    def test_paper_hyperparameters(self):
        """Verify defaults match Listing 1.4 and Table 2."""
        cfg = ClassifierConfig()
        assert cfg.d_model == 512
        assert cfg.n_heads == 8
        assert cfg.n_layers == 6
        assert cfg.d_ff == 2048
        assert cfg.batch_size == 64
        assert cfg.learning_rate == 3e-4
        assert cfg.fp_weight == 5.0
        assert cfg.dropout == 0.1
        assert cfg.label_smoothing == 0.05
        assert cfg.gradient_clip == 1.0


class TestRLConfig:
    def test_paper_ppo_hyperparameters(self):
        """Verify defaults match Listing 1.5."""
        cfg = RLConfig()
        assert cfg.learning_rate == 1.41e-5
        assert cfg.batch_size == 16
        assert cfg.mini_batch_size == 4
        assert cfg.gradient_accumulation_steps == 4
        assert cfg.ppo_epochs == 4
        assert cfg.cliprange == 0.2
        assert cfg.target_kl == 0.02


class TestCogniCryptConfig:
    def test_from_yaml(self):
        data = {
            "log_level": "DEBUG",
            "device": "cpu",
            "llm": {"backend": "mock", "temperature": 0.2},
            "classifier": {"batch_size": 32},
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(data, f)
            f.flush()
            cfg = CogniCryptConfig.from_yaml(f.name)

        assert cfg.log_level == "DEBUG"
        assert cfg.device == "cpu"
        assert cfg.llm.backend == "mock"
        assert cfg.llm.temperature == 0.2
        assert cfg.classifier.batch_size == 32
        # Unchanged defaults
        assert cfg.classifier.d_model == 512

    def test_to_dict(self):
        cfg = CogniCryptConfig()
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert "concolic" in d
        assert "classifier" in d
        assert d["classifier"]["d_model"] == 512
