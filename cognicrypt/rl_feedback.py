"""Reinforcement learning feedback for CogniCrypt.

The CogniCrypt framework incorporates a reinforcement learning (RL)
component that uses detection outcomes to refine the LLM path
prioritisation policy (Algorithm 3)【948279467055932†L552-L577】.  In the
original implementation a PPO trainer from the `trl` library is used
to fine‑tune the language model.  In this simplified version we
implement a lightweight feedback mechanism that nudges the scoring
function of the :class:`LLMPathPrioritizer` based on previous
detections.

Specifically, we keep a small dictionary mapping hashed constraint
contexts to score offsets.  After each detection run, we compute
rewards for each explored path: positive rewards for correctly
identified malicious paths and negative rewards for benign paths.  We
then adjust the offset for each context by a fraction of the reward.
When the prioritiser scores a new path it adds any stored offset to
the base score.  This approach mimics the policy gradient update
outlined in Algorithm 3【948279467055932†L552-L577】 but avoids the complexity of
training a large model.
"""

from __future__ import annotations

import hashlib
from typing import Dict, Iterable, Tuple


class RLFeedbackModule:
    """Adjust path priority scores based on detection feedback.

    Parameters
    ----------
    prioritizer : LLMPathPrioritizer
        The path prioritiser whose scoring function will be adjusted.
    learning_rate : float, optional
        The step size for updating the offset table.  Defaults to
        ``0.1``.
    """

    def __init__(self, prioritizer: "cognicrypt.llm_prioritizer.LLMPathPrioritizer", learning_rate: float = 0.1) -> None:
        self.prioritizer = prioritizer
        self.learning_rate = learning_rate
        # Offsets keyed by SHA256 hash of constraint+disasm context
        self.offsets: Dict[str, float] = {}

    def _context_key(self, constraint_str: str, disasm_str: str) -> str:
        h = hashlib.sha256()
        h.update(constraint_str.encode("utf-8", errors="ignore"))
        h.update(b"||")
        h.update(disasm_str.encode("utf-8", errors="ignore"))
        return h.hexdigest()

    def score(self, constraint_str: str, disasm_str: str) -> float:
        """Return the adjusted score for a path.

        The base score is obtained from the prioritiser.  If an offset
        exists for the context, it is added and clamped to the
        interval [0,1].
        """
        base = self.prioritizer.predict(constraint_str, disasm_str)
        key = self._context_key(constraint_str, disasm_str)
        offset = self.offsets.get(key, 0.0)
        score = base + offset
        return max(0.0, min(1.0, score))

    def update(self, history: Iterable[Tuple[str, str, float]], alpha: float = None) -> None:
        """Update the offset table based on detection history.

        Parameters
        ----------
        history : iterable of (constraint_key, label, weight)
            A sequence of tuples recorded during detection.  Each
            tuple contains the unique context key returned by
            :meth:`_context_key`, the detection label (``"MALICIOUS"``
            or ``"BENIGN"``) and the score assigned by the prioritiser
            when the path was explored.  The label corresponds to
            ``y_i`` and the weight to ``ω_i`` in Algorithm 3【948279467055932†L552-L577】.
        alpha : float, optional
            Learning rate override.  Defaults to the module's
            ``learning_rate``.

        For each context we compute a reward ``r_i``: +1 * weight for
        malicious detections and −0.1 * weight for benign ones.  The
        offset is then incremented by ``alpha * r_i / N`` where ``N`` is
        the number of entries in the history.  Offsets are capped to
        keep scores in [−1,1]; subsequent calls to :meth:`score` will
        clamp the result back into [0,1].
        """
        lr = alpha if alpha is not None else self.learning_rate
        hist_list = list(history)
        n = max(len(hist_list), 1)
        for context_key, label, weight in hist_list:
            reward = weight if label == "MALICIOUS" else -0.1 * weight
            delta = lr * reward / n
            self.offsets[context_key] = max(-1.0, min(1.0, self.offsets.get(context_key, 0.0) + delta))