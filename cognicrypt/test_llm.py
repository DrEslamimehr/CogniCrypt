"""Tests for the LLM Path Prioritizer module."""

import pytest

from cognicrypt.config import LLMConfig
from cognicrypt.llm.base import BaseLLMPrioritizer
from cognicrypt.llm.mock_adapter import MockLLMPrioritizer
from cognicrypt.llm.prioritizer import get_prioritizer


class TestBaseLLMPrioritizer:
    def test_parse_score_valid(self):
        assert BaseLLMPrioritizer.parse_score("0.85") == 0.85
        assert BaseLLMPrioritizer.parse_score("  0.42  ") == 0.42
        assert BaseLLMPrioritizer.parse_score("Score: 0.91") == 0.91

    def test_parse_score_clamping(self):
        assert BaseLLMPrioritizer.parse_score("1.5") == 1.0
        assert BaseLLMPrioritizer.parse_score("-0.3") == 0.0

    def test_parse_score_fallback(self):
        assert BaseLLMPrioritizer.parse_score("no number here") == 0.5


class TestMockLLMPrioritizer:
    def test_predict_benign(self):
        config = LLMConfig(backend="mock")
        mock = MockLLMPrioritizer(config)
        score = mock.predict("x > 5", "mov eax, 1\nret")
        assert 0.0 <= score <= 1.0

    def test_predict_suspicious(self):
        config = LLMConfig(backend="mock")
        mock = MockLLMPrioritizer(config)
        # Suspicious content should score higher
        score = mock.predict(
            "x > 5 AND execve",
            "syscall\ncall rax\nxor rax, rax\n/bin/sh\n/etc/shadow",
        )
        assert score > 0.1

    def test_predict_from_context(self):
        config = LLMConfig(backend="mock")
        mock = MockLLMPrioritizer(config)
        ctx = "Path Constraint:\nx > 5\n\nDisassembly:\nmov eax, 1"
        score = mock.predict_from_context(ctx)
        assert 0.0 <= score <= 1.0

    def test_deterministic(self):
        config = LLMConfig(backend="mock")
        mock = MockLLMPrioritizer(config)
        s1 = mock.predict("x > 5", "nop")
        s2 = mock.predict("x > 5", "nop")
        assert s1 == s2


class TestGetPrioritizer:
    def test_mock_backend(self):
        config = LLMConfig(backend="mock")
        p = get_prioritizer(config)
        assert isinstance(p, MockLLMPrioritizer)

    def test_unknown_backend_falls_back_to_mock(self):
        config = LLMConfig(backend="nonexistent_model")
        p = get_prioritizer(config)
        assert isinstance(p, MockLLMPrioritizer)

    def test_gpt4_without_key_falls_back(self):
        config = LLMConfig(backend="gpt4", openai_api_key=None)
        # Should fall back to mock since no API key
        import os
        old = os.environ.pop("OPENAI_API_KEY", None)
        try:
            p = get_prioritizer(config)
            assert isinstance(p, MockLLMPrioritizer)
        finally:
            if old:
                os.environ["OPENAI_API_KEY"] = old

    def test_claude3_without_key_falls_back(self):
        config = LLMConfig(backend="claude3", anthropic_api_key=None)
        import os
        old = os.environ.pop("ANTHROPIC_API_KEY", None)
        try:
            p = get_prioritizer(config)
            assert isinstance(p, MockLLMPrioritizer)
        finally:
            if old:
                os.environ["ANTHROPIC_API_KEY"] = old
