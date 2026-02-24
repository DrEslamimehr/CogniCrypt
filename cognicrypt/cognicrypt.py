"""High‑level detection loop for CogniCrypt.

This module stitches together the components of the simplified
CogniCrypt implementation to perform malware detection on a
user‑supplied program.  It implements Algorithm 1 (LLM‑Guided
Concolic Exploration) from the paper【948279467055932†L465-L521】.

Users typically call the :func:`detect` function, which returns a
:class:`DetectionResult` describing whether the program was
classified as malicious or benign, along with the path and trace
responsible for the classification.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Tuple

from .engine import ConcolicEngine, SymbolicState
from .llm_prioritizer import LLMPathPrioritizer
from .classifier import VulnerabilityClassifier
from .rl_feedback import RLFeedbackModule


@dataclass
class DetectionResult:
    """Result of a malware detection run.

    Attributes
    ----------
    label : str
        Either ``"MALICIOUS"`` or ``"BENIGN"``.
    path_constraint : list of str
        The symbolic constraint of the path on which the decision was
        made.  Empty if no satisfying path was found.
    concrete_trace : list of str
        The concrete execution trace corresponding to the satisfying
        assignment.  Empty if no satisfying path was found.
    """

    label: str
    path_constraint: List[str]
    concrete_trace: List[str]


def detect(
    program: Callable[[Any], Any],
    budget: int = 50,
    threshold: float = 0.5,
    prioritizer: Optional[LLMPathPrioritizer] = None,
    classifier: Optional[VulnerabilityClassifier] = None,
    rl_module: Optional[RLFeedbackModule] = None,
) -> DetectionResult:
    """Run the CogniCrypt detection loop on a program.

    Parameters
    ----------
    program : callable
        A Python function representing the program or binary to
        analyse.  It should accept a single argument and return a
        value.  In practice this could be a wrapper around a system
        command or loaded binary.
    budget : int, optional
        Maximum number of path explorations to perform.  Defaults to
        50.  This corresponds to ``B`` in Algorithm 1【948279467055932†L465-L521】.
    threshold : float, optional
        Decision threshold for the vulnerability classifier.  Defaults
        to 0.5.
    prioritizer : LLMPathPrioritizer, optional
        A path prioritiser instance.  If ``None``, a default
        hash‑based prioritiser will be created.
    classifier : VulnerabilityClassifier, optional
        A vulnerability classifier instance.  If ``None``, a default
        classifier will be created with the given threshold.
    rl_module : RLFeedbackModule, optional
        A reinforcement learning feedback module.  If provided, the
        history of explored paths and their scores will be passed to
        :meth:`RLFeedbackModule.update` at the end of detection.

    Returns
    -------
    DetectionResult
        A dataclass containing the classification outcome and
        associated path and trace.
    """
    # Initialise components
    engine = ConcolicEngine(program)
    classifier = classifier or VulnerabilityClassifier(threshold=threshold)
    prioritizer = prioritizer or LLMPathPrioritizer()
    rl_module = rl_module or RLFeedbackModule(prioritizer)

    # Priority queue storing (−score, state) so that the highest
    # score is popped first.  The queue holds tuples where the first
    # element is the negated weight ω as in Algorithm 1【948279467055932†L465-L521】.
    pq: List[Tuple[float, SymbolicState]] = []
    initial_state = engine.get_initial_state()
    # Use a default weight of 1.0 for the initial state
    heapq.heappush(pq, (-1.0, initial_state))

    # Detection history for RL update: list of (context_key, label, weight)
    history: List[Tuple[str, str, float]] = []
    n = 0

    while pq and n < budget:
        # Pop state with highest predicted weight
        neg_score, state = heapq.heappop(pq)
        weight = -neg_score
        # Explore one path
        trace, path_constraint, branch_points = engine.explore(state)
        n += 1
        # We do not have an SMT solver; assume path is satisfiable
        # and obtain a concrete model by reusing the state's input
        model_input = state.concrete_input if state.concrete_input is not None else b""
        concrete_trace = engine.concrete_execute(program, model_input)
        # Classify the path
        label, score = classifier.classify(path_constraint, concrete_trace)
        # Record for RL feedback
        context_str = " && ".join(path_constraint)
        disasm_str = engine.disasm(state)
        context_key = rl_module._context_key(context_str, disasm_str)  # type: ignore[attr-defined]
        history.append((context_key, label, weight))
        if label == "MALICIOUS":
            # Positive detection: update RL and return
            rl_module.update(history)
            return DetectionResult(label, path_constraint, concrete_trace)
        # Generate new paths from branch points
        for b in branch_points:
            # Negate the constraint at branch point b
            if b < len(path_constraint):
                original = path_constraint[b]
            else:
                original = "True"
            negated = f"not ({original})"
            new_state = engine.fork_state(state, negated)
            # Score the new context
            new_context = " && ".join(new_state.constraints)
            disasm_context = engine.disasm(new_state)
            new_weight = rl_module.score(new_context, disasm_context)
            heapq.heappush(pq, (-new_weight, new_state))
    # No malicious paths found within budget; update RL with history
    rl_module.update(history)
    return DetectionResult("BENIGN", [], [])