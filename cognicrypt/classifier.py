"""Vulnerability classifier for CogniCrypt.

CogniCrypt uses a transformer‑based classifier to map symbolic path
constraints and concrete execution traces to a malicious/benign label
and confidence score (Algorithm 2)【948279467055932†L524-L549】.  In this
simplified implementation we extract a small set of numerical
features from the path constraint and trace, then feed them into a
lightweight neural network or logistic regression to obtain a
maliciousness probability.  When PyTorch is available we use an MLP
to compute the score; otherwise we compute a logistic function
manually.

The classifier accepts arbitrary constraints and traces represented
as lists of strings.  It makes no assumptions about the underlying
analysis engine and can be used independently of the concolic
execution component.
"""

from __future__ import annotations

import math
import re
import logging
from typing import Dict, Iterable, List, Tuple

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore


def extract_symbolic_features(constraints: Iterable[str]) -> List[float]:
    """Extract simple numerical features from symbolic path constraints.

    This function implements a subset of the symbolic feature extraction
    described in Algorithm 4【948279467055932†L581-L600】.  Since we lack
    access to an AST for the constraints, we approximate the features
    using textual statistics:

    * ``num_vars``: number of distinct variable identifiers (``x\d+``)
    * ``max_depth``: maximum nesting depth of parentheses
    * ``num_disjunctions``: count of logical ORs (``||`` or ``or``)
    * ``num_bitwise``: count of bitwise operators (&, |, ^, <<, >>)

    Parameters
    ----------
    constraints : iterable of str
        A sequence of constraint strings collected along a path.

    Returns
    -------
    list of float
        A fixed‑length list of four feature values.
    """
    text = " ".join(constraints)
    # Distinct variables matching x0, x1, etc.
    vars_found = set(re.findall(r"x\d+", text))
    num_vars = float(len(vars_found))
    # Parentheses depth: track max depth by scanning characters
    depth = 0
    max_depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            max_depth = max(max_depth, depth)
        elif ch == ")":
            depth = max(depth - 1, 0)
    max_depth = float(max_depth)
    # Disjunctions: count '||' or 'or'
    num_disjunctions = float(len(re.findall(r"\|\||\bor\b", text)))
    # Bitwise operations: &, |, ^, <<, >>
    num_bitwise = float(len(re.findall(r"(&|\||\^|<<|>>)", text)))
    return [num_vars, max_depth, num_disjunctions, num_bitwise]


def extract_trace_features(trace: Iterable[str], bag_size: int = 16) -> Tuple[List[float], List[float]]:
    """Extract API call sequence and CFG features from a trace.

    The trace is expected to be a sequence of strings representing
    executed instructions or API calls (e.g. ``"syscall:open"`` or
    ``"program_return:0"``).  We approximate Algorithm 4 by
    computing:

    * A fixed‑size bag‑of‑calls vector.  Each call name is hashed
      modulo ``bag_size`` and incremented.  This yields a vector
      representing the call multiset.
    * Four simple control‑flow features: number of nodes (trace
      length), number of edges (trace length minus one), an
      approximate cyclomatic complexity (max(1, num_edges - num_nodes + 2))
      and maximum loop nesting (estimated as the maximum count of any
      call in the trace).

    Parameters
    ----------
    trace : iterable of str
        A sequence of trace entries.
    bag_size : int, optional
        Size of the bag‑of‑calls vector.  Defaults to 16.

    Returns
    -------
    (list of float, list of float)
        A tuple containing the call histogram vector of length
        ``bag_size`` and the four control‑flow features.
    """
    call_hist = [0.0] * bag_size
    # Split each trace entry into a call type/name when possible
    calls: List[str] = []
    for entry in trace:
        # Extract substring after colon if present
        if ":" in entry:
            _, name = entry.split(":", 1)
        else:
            name = entry
        name = name.strip()
        calls.append(name)
        # Hash the call into a bin
        bucket = hash(name) % bag_size
        call_hist[bucket] += 1.0
    # Control flow features
    num_nodes = float(len(calls))
    num_edges = float(max(len(calls) - 1, 0))
    cyclomatic = float(max(num_edges - num_nodes + 2, 1.0))
    # Approximate max loop nesting as the maximum frequency of any call
    max_loop_nesting = float(max((calls.count(c) for c in set(calls)), default=1))
    cfg_features = [num_nodes, num_edges, cyclomatic, max_loop_nesting]
    return call_hist, cfg_features


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


class LogisticClassifier:
    """A simple logistic regression model for binary classification.

    The model stores a weight vector and bias term.  Given an
    input feature vector it computes a score via the sigmoid
    logistic function.  No learning is performed—weights are
    initialised randomly or can be supplied explicitly.
    """

    def __init__(self, num_features: int, weights: Optional[List[float]] = None, bias: float = -1.0) -> None:
        self.num_features = num_features
        if weights is None:
            # Initialise small random weights for demonstration
            random = math.sin  # deterministic pseudo‑random function
            self.weights = [random(i + 1) * 0.1 for i in range(num_features)]
        else:
            if len(weights) != num_features:
                raise ValueError("weights must match number of features")
            self.weights = weights
        # Apply a negative bias by default to bias the classifier towards BENIGN
        self.bias = bias

    def predict_score(self, x: List[float]) -> float:
        if len(x) != self.num_features:
            raise ValueError("input feature length mismatch")
        z = sum(w * xi for w, xi in zip(self.weights, x)) + self.bias
        return sigmoid(z)

    def classify(self, x: List[float], threshold: float = 0.5) -> Tuple[str, float]:
        score = self.predict_score(x)
        label = "MALICIOUS" if score >= threshold else "BENIGN"
        return label, score


class MLPClassifier(nn.Module):  # type: ignore[misc]
    """A small multilayer perceptron for feature classification.

    This network is intentionally light‑weight compared to the
    transformer described in the paper【948279467055932†L864-L880】.  It has two
    hidden layers and a single output neuron.  It can be trained
    offline and loaded into this classifier if desired.
    """

    def __init__(self, input_dim: int, hidden_dims: Tuple[int, int] = (64, 32), dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return self.net(x).squeeze(-1)


class VulnerabilityClassifier:
    """High‑level interface for vulnerability classification.

    This class wraps either a simple logistic regression or a PyTorch
    MLP, depending on whether PyTorch is available.  It exposes a
    :meth:`classify` method that accepts a path constraint and concrete
    trace and returns a label (``"MALICIOUS"`` or ``"BENIGN"``) and a
    confidence score in [0,1].

    The classifier roughly follows Algorithm 2 in the paper【948279467055932†L524-L549】.
    """

    def __init__(self, threshold: float = 0.5, bag_size: int = 16, use_torch: Optional[bool] = False) -> None:
        self.threshold = threshold
        self.bag_size = bag_size
        # Determine feature dimension: symbolic (4) + call histogram (bag_size) + CFG features (4)
        input_dim = 4 + bag_size + 4
        # Only use a torch MLP when explicitly requested and PyTorch is available.
        # By default the classifier falls back to a simple logistic model to avoid
        # random predictions from an untrained neural network.
        if use_torch and torch is not None and nn is not None:
            self.use_torch = True
            self.model = MLPClassifier(input_dim)
        else:
            self.use_torch = False
            self.model = LogisticClassifier(input_dim)

    def extract_features(self, constraint: Iterable[str], trace: Iterable[str]) -> List[float]:
        sym_features = extract_symbolic_features(constraint)
        call_hist, cfg_features = extract_trace_features(trace, bag_size=self.bag_size)
        return sym_features + call_hist + cfg_features

    def classify(self, path_constraint: List[str], concrete_trace: List[str]) -> Tuple[str, float]:
        """Classify a path as malicious or benign.

        Parameters
        ----------
        path_constraint : list of str
            The symbolic path constraint collected during exploration.
        concrete_trace : list of str
            A concrete trace obtained by executing the program with a model.

        Returns
        -------
        (str, float)
            A tuple containing the label and confidence score.
        """
        features = self.extract_features(path_constraint, concrete_trace)
        if self.use_torch and isinstance(self.model, MLPClassifier):
            with torch.no_grad():  # type: ignore[union-attr]
                tensor = torch.tensor(features, dtype=torch.float32)
                logits = self.model(tensor)  # type: ignore[arg-type]
                score = float(torch.sigmoid(logits))
        else:
            assert isinstance(self.model, LogisticClassifier)
            score = self.model.predict_score(features)
        label = "MALICIOUS" if score >= self.threshold else "BENIGN"
        return label, score