"""
LLM-Guided Concolic Exploration — Algorithm 1.

Implements the main detection loop from Section 4.1:
  Input:  Program binary P, Malicious specification Φ_mal, Budget B, LLM M
  Output: (MALICIOUS, π*, τ*) or BENIGN
"""

from __future__ import annotations

import heapq
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from cognicrypt.config import CogniCryptConfig
from cognicrypt.engine.concolic import ConcolicEngine
from cognicrypt.classifier import VulnerabilityClassifier
from cognicrypt.llm import get_prioritizer

logger = logging.getLogger(__name__)


@dataclass(order=True)
class PriorityItem:
    """Priority queue item: higher ω explored first (negate for min-heap)."""
    priority: float
    state: Any = field(compare=False)
    constraint_str: str = field(compare=False, default="")


@dataclass
class DetectionResult:
    """Result of the CogniCrypt detection pipeline."""
    verdict: str  # "MALICIOUS" or "BENIGN"
    path_constraint: Any = None
    concrete_trace: Any = None
    confidence: float = 0.0
    paths_explored: int = 0
    elapsed_seconds: float = 0.0
    malicious_path_rank: int = -1


class LLMGuidedExplorer:
    """
    Algorithm 1: CogniCrypt LLM-Guided Concolic Exploration.

    Orchestrates the concolic engine, LLM prioritizer, and vulnerability
    classifier into a unified detection pipeline.
    """

    def __init__(self, binary_path: str, config: CogniCryptConfig | None = None):
        self.config = config or CogniCryptConfig()
        self.binary_path = binary_path

        # 1. E ← InitConcolicEngine(P)
        self.engine = ConcolicEngine(binary_path, self.config.concolic)

        # 2. C ← InitClassifier(Φ_mal)
        self.classifier = VulnerabilityClassifier(self.config.classifier)

        # LLM prioritizer M
        self.prioritizer = get_prioritizer(self.config.llm)

        logger.info(
            "LLMGuidedExplorer initialized: budget=%d, llm=%s",
            self.config.concolic.exploration_budget,
            self.config.llm.backend,
        )

    def detect(self, budget: int | None = None) -> DetectionResult:
        """
        Run Algorithm 1: LLM-Guided Concolic Exploration.

        Args:
            budget: Max paths to explore (overrides config).

        Returns:
            DetectionResult with verdict, path constraint, trace, etc.
        """
        B = budget or self.config.concolic.exploration_budget
        start_time = time.time()

        # 3. Q ← PriorityQueue()
        Q: list[PriorityItem] = []

        # 4-5. σ₀ ← E.getInitialState(); Q.push(σ₀, ω=1.0)
        sigma0 = self.engine.get_initial_state()
        heapq.heappush(Q, PriorityItem(priority=-1.0, state=sigma0))

        # 6. n ← 0
        n = 0

        # 7. while Q ≠ ∅ and n < B do
        while Q and n < B:
            # 8. (σ̂, ω_cur) ← Q.pop()
            item = heapq.heappop(Q)
            current_state = item.state
            omega_cur = -item.priority

            logger.debug("Exploring path %d/%d (ω=%.4f)", n + 1, B, omega_cur)

            # 9. (τ, π, B_branches) ← E.explore(σ̂)
            try:
                result = self.engine.explore(current_state)
            except Exception as e:
                logger.warning("Exploration failed at path %d: %s", n, e)
                n += 1
                continue

            # 10. n ← n + 1
            n += 1

            # 11. if Z3.check(π) = SAT then
            sat, concrete_input = self.engine.check_satisfiability(current_state)
            if not sat:
                logger.debug("Path %d: constraint UNSAT, skipping", n)
                continue

            # 12-13. c ← Z3.model(π); τ_c ← E.concreteExecute(P, c)
            concrete_trace = []
            if concrete_input:
                try:
                    concrete_trace = self.engine.concrete_execute(concrete_input)
                except Exception as e:
                    logger.debug("Concrete execution failed: %s", e)

            # 14. (y, s) ← C.classify(π, τ_c)
            try:
                label, score = self.classifier.classify(
                    current_state, concrete_trace, self.engine
                )
            except Exception as e:
                logger.debug("Classification failed: %s", e)
                label, score = "BENIGN", 0.0

            # 15-16. if y = MALICIOUS then return (MALICIOUS, π, τ_c)
            if label == "MALICIOUS":
                elapsed = time.time() - start_time
                logger.info(
                    "MALICIOUS detected at path %d (score=%.4f, %.2fs)",
                    n, score, elapsed,
                )
                return DetectionResult(
                    verdict="MALICIOUS",
                    path_constraint=current_state.solver.constraints,
                    concrete_trace=concrete_trace,
                    confidence=score,
                    paths_explored=n,
                    elapsed_seconds=elapsed,
                    malicious_path_rank=n,
                )

            # 18-26. foreach branch b ∈ B do ... generate new paths
            for branch_state in result.branch_points:
                try:
                    # 20. if Z3.check(π') = SAT then
                    branch_sat, _ = self.engine.check_satisfiability(branch_state)
                    if not branch_sat:
                        continue

                    # 22. ctx ← Encode(π', E.disasm(σ̂'))
                    ctx = self.engine.encode_path(branch_state)

                    # 23. ω' ← M.predict(ctx)
                    omega_prime = self.prioritizer.predict_from_context(ctx)

                    # 24. Q.push(σ̂', ω')
                    heapq.heappush(
                        Q,
                        PriorityItem(
                            priority=-omega_prime,
                            state=branch_state,
                            constraint_str=ctx[:200],
                        ),
                    )
                except Exception as e:
                    logger.debug("Branch processing failed: %s", e)

        # 29. return BENIGN
        elapsed = time.time() - start_time
        logger.info("BENIGN after exploring %d paths (%.2fs)", n, elapsed)
        return DetectionResult(
            verdict="BENIGN",
            paths_explored=n,
            elapsed_seconds=elapsed,
        )

    def detect_batch(
        self, binary_paths: list[str], budget: int | None = None
    ) -> list[DetectionResult]:
        """Run detection on multiple binaries."""
        results = []
        for path in binary_paths:
            try:
                self.binary_path = path
                self.engine = ConcolicEngine(path, self.config.concolic)
                results.append(self.detect(budget))
            except Exception as e:
                logger.error("Failed to analyze %s: %s", path, e)
                results.append(
                    DetectionResult(verdict="ERROR", confidence=0.0)
                )
        return results
