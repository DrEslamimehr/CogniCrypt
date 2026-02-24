"""
Base LLM Prioritizer Interface.

All LLM adapters implement this interface for path prioritization
(Definition 8: Path Priority Function).
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from typing import Optional

from cognicrypt.config import LLMConfig

logger = logging.getLogger(__name__)


class BaseLLMPrioritizer(ABC):
    """
    Abstract base class for LLM path prioritizers.

    ω(π) = M_LLM(Encode(π, C(π)))  — Equation (3)
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self.prompt_template = config.prompt_template

    @abstractmethod
    def predict(self, constraint_str: str, disasm_str: str) -> float:
        """
        Predict maliciousness score for a path.

        Args:
            constraint_str: Textual encoding of path constraint π.
            disasm_str: Disassembled instructions along the path C(π).

        Returns:
            Score ω ∈ [0, 1].
        """
        ...

    def predict_from_context(self, context: str) -> float:
        """
        Predict from a pre-encoded context string (Algorithm 1, line 23).
        """
        # Parse context into constraint and disasm parts
        parts = context.split("\n\nDisassembly:\n", 1)
        if len(parts) == 2:
            constraint = parts[0].replace("Path Constraint:\n", "")
            disasm = parts[1]
        else:
            constraint = context
            disasm = ""
        return self.predict(constraint, disasm)

    def format_prompt(self, constraint_str: str, disasm_str: str) -> str:
        """Format the scoring prompt using the template (Listing 1.3)."""
        return self.prompt_template.format(
            constraint=constraint_str[:2048],
            disasm=disasm_str[:2048],
        )

    @staticmethod
    def parse_score(text: str) -> float:
        """
        Extract a float score from LLM output.
        Robust parsing handles various response formats.
        """
        text = text.strip()
        # Try direct float parse
        try:
            score = float(text)
            return max(0.0, min(1.0, score))
        except ValueError:
            pass

        # Search for float pattern
        match = re.search(r"(\d+\.?\d*)", text)
        if match:
            try:
                score = float(match.group(1))
                return max(0.0, min(1.0, score))
            except ValueError:
                pass

        logger.warning("Could not parse score from LLM output: %s", text[:100])
        return 0.5  # Default middle score
