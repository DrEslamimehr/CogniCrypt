"""
OpenAI GPT-4 LLM Adapter.

Table 1: GPT-4 — 1.76T params (est.), 128K context, OpenAI API v1.12.
"""

from __future__ import annotations

import logging
from cognicrypt.config import LLMConfig
from cognicrypt.llm.base import BaseLLMPrioritizer

logger = logging.getLogger(__name__)


class OpenAILLMPrioritizer(BaseLLMPrioritizer):
    """GPT-4 path prioritizer via OpenAI API."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        if not config.openai_api_key:
            raise ValueError(
                "OpenAI API key required. Set OPENAI_API_KEY env var or "
                "pass openai_api_key in LLMConfig."
            )
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("pip install openai>=1.12")

        self.client = OpenAI(api_key=config.openai_api_key)
        self.model = config.model_name or "gpt-4-turbo-preview"
        logger.info("OpenAI adapter initialized: model=%s", self.model)

    def predict(self, constraint_str: str, disasm_str: str) -> float:
        prompt = self.format_prompt(constraint_str, disasm_str)
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a malware analysis expert. Given a symbolic execution "
                            "path constraint and disassembly, output ONLY a single float "
                            "between 0.0 and 1.0 representing the likelihood the path leads "
                            "to malicious behavior. Output nothing else."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=10,
                temperature=self.config.temperature,
            )
            text = response.choices[0].message.content
            return self.parse_score(text)
        except Exception as e:
            logger.warning("OpenAI API call failed: %s", e)
            return 0.5
