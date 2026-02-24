"""
Mock LLM Prioritizer — lightweight heuristic-based scorer for testing.

Returns scores based on simple keyword analysis of path constraints
and disassembly, emulating LLM behavior without requiring any model.
"""

from __future__ import annotations

import hashlib
import logging
import re

from cognicrypt.config import LLMConfig
from cognicrypt.llm.base import BaseLLMPrioritizer

logger = logging.getLogger(__name__)

# Suspicious patterns that correlate with malicious behavior
SUSPICIOUS_SYSCALLS = {
    "execve", "mprotect", "ptrace", "fork", "clone", "connect",
    "sendto", "recvfrom", "socket", "bind", "listen", "accept",
    "open", "write", "unlink", "chmod", "chown", "mount",
    "kill", "mmap",
}

SUSPICIOUS_INSTRUCTIONS = {
    "int 0x80", "syscall", "sysenter", "call rax", "call rdx",
    "jmp rax", "push rbp", "xor", "rol", "ror", "shr", "shl",
}

SUSPICIOUS_STRINGS = {
    "/etc/shadow", "/etc/passwd", "/bin/sh", "/tmp/",
    "cmd.exe", "powershell", "wget", "curl", "base64",
    "encrypt", "decrypt", "ransom", "exfil", "keylog",
    "rootkit", "backdoor", "reverse_shell", "bind_shell",
    "C2", "beacon", "payload", "shellcode",
}


class MockLLMPrioritizer(BaseLLMPrioritizer):
    """
    Lightweight mock prioritizer using keyword heuristics.
    Suitable for testing and development without LLM access.
    """

    def __init__(self, config: LLMConfig):
        super().__init__(config)
        logger.info("MockLLMPrioritizer initialized (no model required)")

    def predict(self, constraint_str: str, disasm_str: str) -> float:
        """
        Score a path using keyword-based heuristics.

        Checks for suspicious syscalls, instructions, and strings
        in both the constraint and disassembly text.
        """
        combined = (constraint_str + " " + disasm_str).lower()

        score = 0.0
        total_checks = 0

        # Syscall analysis
        for syscall in SUSPICIOUS_SYSCALLS:
            total_checks += 1
            if syscall in combined:
                score += 0.15

        # Instruction pattern analysis
        for insn in SUSPICIOUS_INSTRUCTIONS:
            total_checks += 1
            if insn in combined:
                score += 0.1

        # String / keyword analysis
        for s in SUSPICIOUS_STRINGS:
            total_checks += 1
            if s.lower() in combined:
                score += 0.2

        # Constraint complexity bonus: more complex constraints ≈ deeper paths
        constraint_complexity = len(constraint_str.split("\n"))
        if constraint_complexity > 10:
            score += 0.05
        if constraint_complexity > 50:
            score += 0.1

        # XOR-heavy code is suspicious (common in encryption/obfuscation)
        xor_count = combined.count("xor")
        if xor_count > 3:
            score += 0.15

        # Deterministic jitter based on content hash (adds variety)
        content_hash = int(hashlib.md5(combined.encode()).hexdigest()[:8], 16)
        jitter = (content_hash % 100) / 1000.0  # 0.000 to 0.099
        score += jitter

        return max(0.0, min(1.0, score))
