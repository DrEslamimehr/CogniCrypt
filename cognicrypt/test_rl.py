"""Tests for the RL Feedback Module."""

import numpy as np
import pytest

from cognicrypt.config import RLConfig
from cognicrypt.rl.rewards import DetectionRecord, compute_rewards
from cognicrypt.rl.feedback import (
    RLFeedbackModule,
    LightweightPolicyNet,
    LightweightRLModule,
)


class TestComputeRewards:
    def test_malicious_reward(self):
        history = [
            DetectionRecord(path_constraint=None, label="MALICIOUS", confidence=0.9),
        ]
        rewards = compute_rewards(history)
        assert rewards[0] == pytest.approx(1.0 * 0.9)

    def test_benign_penalty(self):
        history = [
            DetectionRecord(path_constraint=None, label="BENIGN", confidence=0.8),
        ]
        rewards = compute_rewards(history)
        assert rewards[0] == pytest.approx(-0.1 * 0.8)

    def test_mixed(self):
        history = [
            DetectionRecord(None, "MALICIOUS", 0.95),
            DetectionRecord(None, "BENIGN", 0.3),
            DetectionRecord(None, "MALICIOUS", 0.7),
        ]
        rewards = compute_rewards(history)
        assert len(rewards) == 3
        assert rewards[0] > 0
        assert rewards[1] < 0
        assert rewards[2] > 0

    def test_custom_config(self):
        config = RLConfig(reward_malicious=2.0, penalty_benign=-0.5)
        history = [
            DetectionRecord(None, "MALICIOUS", 0.8),
        ]
        rewards = compute_rewards(history, config)
        assert rewards[0] == pytest.approx(2.0 * 0.8)


class TestLightweightPolicyNet:
    def test_forward_shape(self):
        import torch
        net = LightweightPolicyNet(input_dim=512, hidden_dim=256)
        x = torch.randn(4, 512)
        out = net(x)
        assert out.shape == (4, 1)
        assert (out >= 0).all() and (out <= 1).all()


class TestLightweightRLModule:
    def test_update(self):
        config = RLConfig(lightweight=True)
        module = LightweightRLModule(config)
        features = np.random.randn(8, 512).astype(np.float32)
        rewards = [0.5, -0.1, 0.8, -0.05, 0.3, 0.7, -0.1, 0.9]
        old_scores = [0.6, 0.3, 0.9, 0.2, 0.5, 0.8, 0.1, 0.95]
        loss = module.update(features, rewards, old_scores)
        assert isinstance(loss, float)

    def test_predict(self):
        config = RLConfig(lightweight=True)
        module = LightweightRLModule(config)
        features = np.random.randn(4, 512).astype(np.float32)
        scores = module.predict(features)
        assert scores.shape == (4,)
        assert (scores >= 0).all() and (scores <= 1).all()


class TestRLFeedbackModule:
    def test_disabled(self):
        config = RLConfig(enabled=False)
        module = RLFeedbackModule(config)
        result = module.update()
        assert result == 0.0

    def test_lightweight_record_and_update(self):
        config = RLConfig(enabled=True, lightweight=True)
        module = RLFeedbackModule(config)

        # Record some detection outcomes
        module.record(None, "MALICIOUS", 0.9)
        module.record(None, "BENIGN", 0.3)
        module.record(None, "MALICIOUS", 0.7)

        assert len(module.history) == 3

        features = np.random.randn(3, 512).astype(np.float32)
        loss = module.update(features)
        assert isinstance(loss, float)
        assert len(module.history) == 0  # Cleared after update

    def test_predict_after_training(self):
        config = RLConfig(enabled=True, lightweight=True)
        module = RLFeedbackModule(config)
        features = np.random.randn(5, 512).astype(np.float32)
        scores = module.predict(features)
        assert scores is not None
        assert len(scores) == 5
