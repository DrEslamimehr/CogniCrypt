"""
Google Gemini 1.5 Pro LLM Adapter.

Table 1: Gemini 1.5 Pro — 1.56T params (est.), 1M context, Google GenAI v0.4.
"""

from __future__ import annotations

import logging
from cognicrypt.config import LLMConfig
from cognicrypt.llm.base import BaseLLMPrioritizer

logger = logging.getLogger(__name__)


class GoogleLLMPrioritizer(BaseLLMPrioritizer):
    """Gemini 1.5 Pro path prioritizer via Google Generative AI API."""

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        if not config.google_api_key:
            raise ValueError(
                "Google API key required. Set GOOGLE_API_KEY env var or "
                "pass google_api_key in LLMConfig."
            )
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError("pip install google-generativeai>=0.4")

        genai.configure(api_key=config.google_api_key)
        model_name = config.model_name or "gemini-1.5-pro"
        self.model = genai.GenerativeModel(model_name)
        logger.info("Google adapter initialized: model=%s", model_name)

    def predict(self, constraint_str: str, disasm_str: str) -> float:
        prompt = (
            "You are a malware analysis expert. Given a symbolic execution "
            "path constraint and disassembly, output ONLY a single float "
            "between 0.0 and 1.0 representing the likelihood the path leads "
            "to malicious behavior. Output nothing else.\n\n"
            + self.format_prompt(constraint_str, disasm_str)
        )
        try:
            response = self.model.generate_content(
                prompt,
                generation_config={
                    "max_output_tokens": 10,
                    "temperature": self.config.temperature,
                },
            )
            return self.parse_score(response.text)
        except Exception as e:
            logger.warning("Google GenAI API call failed: %s", e)
            return 0.5
