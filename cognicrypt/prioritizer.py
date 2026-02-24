"""
LLM Path Prioritizer Factory.

Supports all 5 backends from Table 1 with graceful fallback to mock
when API keys are missing or imports fail.
"""

from __future__ import annotations

import logging
from cognicrypt.config import LLMConfig
from cognicrypt.llm.base import BaseLLMPrioritizer

logger = logging.getLogger(__name__)

# Backend registry
BACKEND_MAP = {
    "gpt4": ("cognicrypt.llm.openai_adapter", "OpenAILLMPrioritizer"),
    "openai": ("cognicrypt.llm.openai_adapter", "OpenAILLMPrioritizer"),
    "claude3": ("cognicrypt.llm.anthropic_adapter", "AnthropicLLMPrioritizer"),
    "anthropic": ("cognicrypt.llm.anthropic_adapter", "AnthropicLLMPrioritizer"),
    "gemini15": ("cognicrypt.llm.google_adapter", "GoogleLLMPrioritizer"),
    "google": ("cognicrypt.llm.google_adapter", "GoogleLLMPrioritizer"),
    "llama3": ("cognicrypt.llm.hf_adapter", "HuggingFaceLLMPrioritizer"),
    "mixtral": ("cognicrypt.llm.hf_adapter", "HuggingFaceLLMPrioritizer"),
    "huggingface": ("cognicrypt.llm.hf_adapter", "HuggingFaceLLMPrioritizer"),
    "mock": ("cognicrypt.llm.mock_adapter", "MockLLMPrioritizer"),
}


def get_prioritizer(config: LLMConfig) -> BaseLLMPrioritizer:
    """
    Instantiate the appropriate LLM prioritizer with graceful fallback.

    If the requested backend fails (missing API key, import error),
    falls back to the mock adapter with a warning.
    """
    backend = config.backend.lower().strip()

    if backend not in BACKEND_MAP:
        logger.warning(
            "Unknown LLM backend '%s'. Available: %s. Falling back to mock.",
            backend, list(BACKEND_MAP.keys()),
        )
        backend = "mock"

    module_path, class_name = BACKEND_MAP[backend]

    # Set default model names for HF backends
    if backend == "llama3" and (not config.model_name or config.model_name == "mock"):
        config.model_name = "llama3"
    elif backend == "mixtral" and (not config.model_name or config.model_name == "mock"):
        config.model_name = "mixtral"

    try:
        import importlib
        module = importlib.import_module(module_path)
        cls = getattr(module, class_name)
        prioritizer = cls(config)
        logger.info("LLM backend '%s' initialized successfully", backend)
        return prioritizer
    except (ImportError, ValueError, RuntimeError) as e:
        if backend == "mock":
            raise  # Don't fallback from mock
        logger.warning(
            "Failed to initialize '%s' backend: %s. Falling back to mock.",
            backend, e,
        )
        from cognicrypt.llm.mock_adapter import MockLLMPrioritizer
        return MockLLMPrioritizer(config)
