"""
Anthropic Claude 3 Opus LLM Adapter.

Table 1: Claude 3 Opus — 137B params (est.), 200K context, Anthropic API v0.18.
"""

from __future__ import annotations

import logging
from cognicrypt.config import LLMConfig
from cognicrypt.llm.base import BaseLLMPrioritizer

logger = logging.getLogger(__name__)


class AnthropicLLMPrioritizer(BaseLLMPrioritizer):
    """Claude 3 Opus path prioritizer via Anthropic API."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        if not config.anthropic_api_key:
            raise ValueError(
                "Anthropic API key required. Set ANTHROPIC_API_KEY env var or "
                "pass anthropic_api_key in LLMConfig."
            )
        try:
            import anthropic
        except ImportError:
            raise ImportError("pip install anthropic>=0.18")

        self.client = anthropic.Anthropic(api_key=config.anthropic_api_key)
        self.model = config.model_name or "claude-3-opus-20240229"
        logger.info("Anthropic adapter initialized: model=%s", self.model)

    def predict(self, constraint_str: str, disasm_str: str) -> float:
        prompt = self.format_prompt(constraint_str, disasm_str)
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=10,
                temperature=self.config.temperature,
                system=(
                    "You are a malware analysis expert. Given a symbolic execution "
                    "path constraint and disassembly, output ONLY a single float "
                    "between 0.0 and 1.0 representing the likelihood the path leads "
                    "to malicious behavior. Output nothing else."
                ),
                messages=[{"role": "user", "content": prompt}],
            )
            text = response.content[0].text
            return self.parse_score(text)
        except Exception as e:
            logger.warning("Anthropic API call failed: %s", e)
            return 0.5
