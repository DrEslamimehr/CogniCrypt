"""Top‑level package for the CogniCrypt prototype.

This package exposes a simple API for running the CogniCrypt malware
detection pipeline described in the paper *CogniCrypt: Synergistic
Directed Execution and LLM‑Driven Analysis for Zero‑Day AI‑Generated
Malware Detection* by George Edwards and Mahdi Eslamimehr.  The
implementation provided here follows the high level structure and
algorithms defined in the paper, but simplifies some of the heavy
dependencies (angr, z3, transformers, etc.) so that it can run in
resource‑constrained environments.

The primary entry point is the :func:`cognicrypt.detect` function,
which implements Algorithm 1 (LLM‑Guided Concolic Exploration).  See
the individual submodules for details on the concolic engine, LLM
prioritizer, vulnerability classifier, reinforcement learning
feedback and signature synthesis components.

To reproduce the full CogniCrypt system described in the paper,
including the concolic execution built on angr and the LLM‑powered
path prioritizer, additional optional dependencies such as `angr`,
`z3‑solver`, `transformers` and `trl` must be installed.  This
package checks for those dependencies at import time and falls back to
minimal implementations when they are unavailable.

Example:

>>> from cognicrypt import detect
>>> result = detect("/path/to/binary")
>>> print(result.label, result.score)

Note that this simplified implementation is not intended to provide
state‑of‑the‑art malware detection out of the box; rather it
demonstrates how the pieces described in the CogniCrypt paper can be
assembled into an executable program.  Users interested in real
analysis should swap in production implementations of the individual
components.
"""

from .engine import ConcolicEngine
from .llm_prioritizer import LLMPathPrioritizer
from .classifier import VulnerabilityClassifier
from .rl_feedback import RLFeedbackModule
from .signature import SignatureSynthesizer
from .cognicrypt import detect, DetectionResult

__all__ = [
    "ConcolicEngine",
    "LLMPathPrioritizer",
    "VulnerabilityClassifier",
    "RLFeedbackModule",
    "SignatureSynthesizer",
    "detect",
    "DetectionResult",
]