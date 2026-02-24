"""
Reward Computation for RL Policy Refinement — Algorithm 3, lines 1-7.

Reward shaping:
  - Malicious detection: r_i = +1.0 * ω_i
  - False alarm (benign): r_i = -0.1 * ω_i
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from cognicrypt.config import RLConfig


@dataclass
class DetectionRecord:
    """A single detection outcome for RL training."""
    path_constraint: Any  # π_i
    label: str  # y_i: "MALICIOUS" or "BENIGN"
    confidence: float  # ω_i: LLM's predicted score


def compute_rewards(
    history: list[DetectionRecord],
    config: RLConfig | None = None,
) -> list[float]:
    """
    Algorithm 3, lines 1-7: Compute rewards from detection history.

    Args:
        history: List of (π_i, y_i, ω_i) detection records.
        config: RL configuration for reward/penalty magnitudes.

    Returns:
        List of reward values r_i.
    """
    cfg = config or RLConfig()
    rewards = []
    for record in history:
        if record.label == "MALICIOUS":
            # Line 3: r_i ← +1.0 · ω_i
            r = cfg.reward_malicious * record.confidence
        else:
            # Line 5: r_i ← −0.1 · ω_i
            r = cfg.penalty_benign * record.confidence
        rewards.append(r)
    return rewards
