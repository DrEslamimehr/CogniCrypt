"""
RL-Based LLM Policy Refinement — Algorithm 3.

Two modes:
  1. Full mode:        Uses trl PPOTrainer to fine-tune an LLM (requires 4×A100).
                       Listing 1.5 PPO configuration.
  2. Lightweight mode: Trains a small MLP scorer as a proxy policy.
                       Suitable for testing on consumer hardware.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

from cognicrypt.config import RLConfig
from cognicrypt.rl.rewards import DetectionRecord, compute_rewards

logger = logging.getLogger(__name__)


# ─────────────────────────── Lightweight Policy ───────────────────────────


class LightweightPolicyNet(nn.Module):
    """
    Small MLP policy for lightweight RL mode.
    Maps path features → maliciousness score.
    """

    def __init__(self, input_dim: int = 512, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LightweightRLModule:
    """
    Lightweight RL refinement using a small MLP + REINFORCE.
    No LLM fine-tuning required — suitable for development/testing.
    """

    def __init__(self, config: RLConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = LightweightPolicyNet(
            input_dim=512,
            hidden_dim=config.lightweight_hidden_dim,
        ).to(self.device)
        self.optimizer = Adam(
            self.policy.parameters(), lr=config.lightweight_lr
        )
        logger.info(
            "Lightweight RL module initialized: %d params",
            sum(p.numel() for p in self.policy.parameters()),
        )

    def update(
        self,
        features: np.ndarray,
        rewards: list[float],
        old_scores: list[float],
    ) -> float:
        """
        Policy gradient update using REINFORCE.

        Args:
            features: (N, feature_dim) path feature vectors.
            rewards: Computed rewards from detection outcomes.
            old_scores: Original ω scores from the LLM.

        Returns:
            Average loss.
        """
        self.policy.train()

        x = torch.tensor(features, dtype=torch.float32).to(self.device)
        r = torch.tensor(rewards, dtype=torch.float32).to(self.device)

        # Normalize rewards
        if r.std() > 0:
            r = (r - r.mean()) / (r.std() + 1e-8)

        # Forward pass
        scores = self.policy(x).squeeze(-1)

        # REINFORCE loss: -r * log(score)
        log_probs = torch.log(scores + 1e-8)
        loss = -(r * log_probs).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
        self.optimizer.step()

        return loss.item()

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict scores for given features."""
        self.policy.eval()
        with torch.no_grad():
            x = torch.tensor(features, dtype=torch.float32).to(self.device)
            scores = self.policy(x).squeeze(-1).cpu().numpy()
        return scores


# ──────────────────────────── Full PPO Module ────────────────────────────


class FullPPORLModule:
    """
    Full PPO-based policy refinement using trl (Listing 1.5).

    Requires:
      - 4× NVIDIA A100 80GB (Table 3)
      - trl>=0.7.11 and transformers>=4.38
    """

    def __init__(self, config: RLConfig):
        self.config = config
        try:
            from trl import PPOTrainer, PPOConfig
            from transformers import AutoTokenizer, AutoModelForCausalLM
        except ImportError:
            raise ImportError(
                "Full RL mode requires: pip install trl>=0.7.11 transformers>=4.38"
            )

        logger.info("Loading model for PPO: %s", config.model_name)

        # Listing 1.5: PPO Configuration
        self.ppo_config = PPOConfig(
            model_name=config.model_name,
            learning_rate=config.learning_rate,
            batch_size=config.batch_size,
            mini_batch_size=config.mini_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            ppo_epochs=config.ppo_epochs,
            max_grad_norm=config.max_grad_norm,
            target_kl=config.target_kl,
            init_kl_coef=config.init_kl_coef,
            adap_kl_ctrl=config.adap_kl_ctrl,
            cliprange=config.cliprange,
            vf_coef=config.vf_coef,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name, padding_side="left"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            config.model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

        self.ppo_trainer = PPOTrainer(
            config=self.ppo_config,
            model=self.model,
            tokenizer=self.tokenizer,
        )

        logger.info("Full PPO RL module initialized")

    def update(
        self,
        prompts: list[str],
        responses: list[str],
        rewards: list[float],
    ) -> dict:
        """
        Algorithm 3, lines 8-10: Policy gradient update via PPO.

        Args:
            prompts: Encoded path constraint prompts.
            responses: LLM responses (score texts).
            rewards: Computed rewards.

        Returns:
            Training stats dict.
        """
        # Tokenize
        query_tensors = [
            self.tokenizer.encode(p, return_tensors="pt").squeeze()
            for p in prompts
        ]
        response_tensors = [
            self.tokenizer.encode(r, return_tensors="pt").squeeze()
            for r in responses
        ]
        reward_tensors = [torch.tensor(r) for r in rewards]

        # PPO step
        stats = self.ppo_trainer.step(query_tensors, response_tensors, reward_tensors)
        logger.info("PPO step completed: %s", {k: f"{v:.4f}" for k, v in stats.items() if isinstance(v, float)})
        return stats


# ─────────────────────────── Unified Interface ───────────────────────────


class RLFeedbackModule:
    """
    Unified RL Feedback Module — Algorithm 3.

    Automatically selects full PPO or lightweight mode based on config.
    """

    def __init__(self, config: RLConfig | None = None):
        self.config = config or RLConfig()
        self.history: list[DetectionRecord] = []

        if not self.config.enabled:
            self._module = None
            logger.info("RL feedback module disabled")
            return

        if self.config.lightweight:
            self._module = LightweightRLModule(self.config)
        else:
            self._module = FullPPORLModule(self.config)

    def record(self, path_constraint: Any, label: str, confidence: float) -> None:
        """Record a detection outcome for later RL update."""
        self.history.append(
            DetectionRecord(
                path_constraint=path_constraint,
                label=label,
                confidence=confidence,
            )
        )

    def update(self, features: np.ndarray | None = None) -> float | dict:
        """
        Run an RL update step using accumulated history.

        Args:
            features: Required for lightweight mode — (N, feature_dim) array.

        Returns:
            Loss (lightweight) or stats dict (full PPO).
        """
        if not self.config.enabled or self._module is None:
            return 0.0

        rewards = compute_rewards(self.history, self.config)

        if isinstance(self._module, LightweightRLModule):
            if features is None:
                logger.warning("Lightweight RL update requires features array")
                return 0.0
            old_scores = [r.confidence for r in self.history]
            loss = self._module.update(features, rewards, old_scores)
            self.history.clear()
            return loss
        elif isinstance(self._module, FullPPORLModule):
            # For full PPO, we need prompts and responses
            prompts = [str(r.path_constraint)[:2048] for r in self.history]
            responses = [str(r.confidence) for r in self.history]
            stats = self._module.update(prompts, responses, rewards)
            self.history.clear()
            return stats

        return 0.0

    def predict(self, features: np.ndarray) -> np.ndarray | None:
        """Get refined scores from the lightweight policy (if available)."""
        if isinstance(self._module, LightweightRLModule):
            return self._module.predict(features)
        return None
