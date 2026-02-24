"""Malware signature synthesis for CogniCrypt.

Algorithm 5 in the CogniCrypt paper proposes synthesising
generalised malware signatures from sets of detected malicious paths
【948279467055932†L603-L621】.  This involves clustering path embeddings,
computing Craig interpolants for the path constraints within each
cluster and inferring behavioural invariants from the corresponding
traces.  The result is a set of signature pairs ``(π_gen, φ_k)`` that
characterise a family of malicious behaviours.

In this simplified implementation we use scikit‑learn's DBSCAN to
cluster path constraints based on TF–IDF vectorisation.  For each
cluster, we derive a generalised constraint by intersecting the
individual constraint clauses that appear in every member.  The
behavioural specification is a set of common trace tokens observed
across the cluster.  These serve as a rough analogue of the LTL
specifications mentioned in the paper【948279467055932†L603-L621】.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Tuple

from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer


def _flatten_constraint(constraint: Sequence[str]) -> str:
    """Concatenate a list of constraint strings into a single string."""
    return " && ".join(constraint)


class SignatureSynthesizer:
    """Synthesise malware signatures from malicious paths.

    Parameters
    ----------
    eps : float, optional
        The maximum distance between two samples for them to be
        considered neighbours in DBSCAN.  Defaults to ``0.5``.
    min_samples : int, optional
        The number of samples in a neighbourhood for a point to be
        considered a core point in DBSCAN.  Defaults to ``2``.
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 2) -> None:
        self.eps = eps
        self.min_samples = min_samples
        self.vectorizer = TfidfVectorizer(token_pattern=r"[^\s]+")

    def synthesise(self, paths: Iterable[Tuple[Sequence[str], Sequence[str]]]) -> List[Tuple[str, str]]:
        """Cluster malicious paths and derive generalised signatures.

        Parameters
        ----------
        paths : iterable of (constraint, trace)
            A collection of malicious paths, each represented by a
            list of constraint strings and a list of trace entries.

        Returns
        -------
        list of (str, str)
            A list of signature tuples ``(π_gen, φ)``.  ``π_gen`` is a
            generalised constraint string representing the cluster and
            ``φ`` is a behavioural specification summarising the
            traces.
        """
        constraint_texts = [_flatten_constraint(c) for c, _ in paths]
        if not constraint_texts:
            return []
        # Vectorise the constraint strings.  We use a simple whitespace
        # tokeniser to approximate embedding as in Algorithm 5【948279467055932†L603-L621】.
        X = self.vectorizer.fit_transform(constraint_texts)
        # Cluster with DBSCAN
        clustering = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit(X)
        labels = clustering.labels_
        clusters: List[List[int]] = []
        # Build cluster index lists; ignore noise points (label = -1)
        label_to_indices: dict[int, List[int]] = {}
        for idx, label in enumerate(labels):
            if label == -1:
                continue
            label_to_indices.setdefault(int(label), []).append(idx)
        # For each cluster derive a signature
        signatures: List[Tuple[str, str]] = []
        for cluster_indices in label_to_indices.values():
            # Gather constraints and traces for this cluster
            cluster_constraints = [paths[i][0] for i in cluster_indices]
            cluster_traces = [paths[i][1] for i in cluster_indices]
            # Compute generalised constraint by intersecting clauses
            # Split each constraint string on logical ANDs
            clause_sets: List[set[str]] = []
            for constraint in cluster_constraints:
                clauses: List[str] = []
                for elem in constraint:
                    # Split on && or || for approximate clause boundaries
                    clauses.extend(re.split(r"\s*(?:&&|\|\|)\s*", elem))
                clause_sets.append(set(clause.strip() for clause in clauses if clause.strip()))
            if clause_sets:
                intersected = set.intersection(*clause_sets)
            else:
                intersected = set()
            generalised_constraint = " && ".join(sorted(intersected)) if intersected else "True"
            # Behavioural specification: find tokens common to all traces
            trace_token_sets: List[set[str]] = []
            for trace in cluster_traces:
                tokens = set()
                for entry in trace:
                    # Extract call name after colon
                    if ":" in entry:
                        _, name = entry.split(":", 1)
                    else:
                        name = entry
                    tokens.add(name.strip())
                trace_token_sets.append(tokens)
            if trace_token_sets:
                common_tokens = set.intersection(*trace_token_sets)
            else:
                common_tokens = set()
            behavioural_spec = ", ".join(sorted(common_tokens)) if common_tokens else ""
            signatures.append((generalised_constraint, behavioural_spec))
        return signatures