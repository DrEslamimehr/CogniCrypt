"""
AI-Malware Signature Synthesis — Algorithm 5.

Generates generalized signatures from detected malicious paths:
  1. DBSCAN clustering of path embeddings
  2. Craig interpolation for generalized constraints
  3. LTL specification inference for behavioral invariants
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN

from cognicrypt.config import SignatureConfig

logger = logging.getLogger(__name__)


@dataclass
class MaliciousPath:
    """A detected malicious path with its constraint and trace."""
    constraint: Any  # π_i
    trace: list[Any]  # τ_i
    features: np.ndarray | None = None  # Pre-computed embedding


@dataclass
class GeneralizedSignature:
    """A cluster-derived generalized signature (π_gen, φ_k)."""
    generalized_constraint: str  # π_gen via Craig interpolation
    behavioral_invariant: str  # φ_k: inferred LTL spec
    cluster_id: int = -1
    member_count: int = 0


class SignatureSynthesizer:
    """
    Algorithm 5: AI-Malware Signature Synthesis.

    Input:  Set of detected malicious paths P_mal = {(π_i, τ_i)}
    Output: Generalized signature Ψ
    """

    def __init__(self, config: SignatureConfig | None = None):
        self.config = config or SignatureConfig()

    def synthesize(
        self, malicious_paths: list[MaliciousPath]
    ) -> list[GeneralizedSignature]:
        """
        Run Algorithm 5 to produce generalized signatures.

        Args:
            malicious_paths: Detected malicious paths with constraints and traces.

        Returns:
            List of generalized signatures.
        """
        if not malicious_paths:
            return []

        # Step 1: Compute embeddings (Algorithm 5, line 1)
        embeddings = self._embed_paths(malicious_paths)

        # Step 1: K ← DBSCAN({Embed(π_i)}, ε, minPts)
        clustering = DBSCAN(
            eps=self.config.dbscan_eps,
            min_samples=self.config.dbscan_min_pts,
        ).fit(embeddings)

        labels = clustering.labels_
        unique_labels = set(labels) - {-1}  # Exclude noise

        logger.info(
            "DBSCAN found %d clusters from %d paths (%d noise points)",
            len(unique_labels), len(malicious_paths),
            (labels == -1).sum(),
        )

        # Step 2-7: Process each cluster
        signatures: list[GeneralizedSignature] = []
        for cluster_id in sorted(unique_labels):
            cluster_mask = labels == cluster_id
            cluster_paths = [
                p for p, m in zip(malicious_paths, cluster_mask) if m
            ]

            # Step 4: π_gen ← CraigInterpolant({π_i : i ∈ C_k})
            generalized_constraint = self._craig_interpolant(cluster_paths)

            # Step 5: φ_k ← InferLTLSpec({τ_i : i ∈ C_k})
            behavioral_invariant = self._infer_ltl_spec(cluster_paths)

            # Step 6: Ψ ← Ψ ∪ {(π_gen, φ_k)}
            sig = GeneralizedSignature(
                generalized_constraint=generalized_constraint,
                behavioral_invariant=behavioral_invariant,
                cluster_id=int(cluster_id),
                member_count=len(cluster_paths),
            )
            signatures.append(sig)
            logger.info(
                "Signature for cluster %d (%d members): %s",
                cluster_id, len(cluster_paths), behavioral_invariant[:100],
            )

        return signatures

    def _embed_paths(self, paths: list[MaliciousPath]) -> np.ndarray:
        """
        Embed path constraints into a fixed-dimensional vector space.
        Uses pre-computed features if available, otherwise computes
        a simple hash-based embedding.
        """
        dim = self.config.embedding_dim
        embeddings = []

        for path in paths:
            if path.features is not None:
                # Use pre-computed features, project to embedding dim
                feat = path.features
                if len(feat) > dim:
                    feat = feat[:dim]
                elif len(feat) < dim:
                    feat = np.pad(feat, (0, dim - len(feat)))
                embeddings.append(feat)
            else:
                # Simple constraint-based embedding
                emb = self._constraint_to_embedding(path.constraint, dim)
                embeddings.append(emb)

        return np.array(embeddings, dtype=np.float32)

    def _constraint_to_embedding(self, constraint: Any, dim: int) -> np.ndarray:
        """Hash-based embedding of a path constraint."""
        constraint_str = str(constraint)
        # Use character n-gram hashing
        emb = np.zeros(dim, dtype=np.float32)
        for i in range(len(constraint_str) - 2):
            trigram = constraint_str[i : i + 3]
            idx = hash(trigram) % dim
            emb[idx] += 1.0
        # L2 normalize
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb /= norm
        return emb

    def _craig_interpolant(self, cluster_paths: list[MaliciousPath]) -> str:
        """
        Compute a Craig interpolant over cluster constraints
        (Algorithm 5, line 4).

        This is a simplified version that finds common constraint patterns.
        A full implementation would use Z3's interpolation engine.
        """
        if not cluster_paths:
            return "true"

        # Collect all constraint strings
        constraint_strs = []
        for path in cluster_paths:
            if hasattr(path.constraint, "__iter__"):
                for c in path.constraint:
                    constraint_strs.append(str(c))
            else:
                constraint_strs.append(str(path.constraint))

        # Find common subexpressions
        if not constraint_strs:
            return "true"

        # Frequency-based common pattern extraction
        from collections import Counter
        token_counts = Counter()
        for cs in constraint_strs:
            tokens = set(cs.split())
            token_counts.update(tokens)

        # Tokens appearing in >50% of constraints
        threshold = len(cluster_paths) * 0.5
        common_tokens = {
            t for t, c in token_counts.items()
            if c >= threshold and len(t) > 3
        }

        if common_tokens:
            return f"∧({', '.join(sorted(common_tokens)[:10])})"
        return "generalized_constraint"

    def _infer_ltl_spec(self, cluster_paths: list[MaliciousPath]) -> str:
        """
        Infer an LTL specification from cluster traces
        (Algorithm 5, line 5).

        Identifies common behavioral patterns:
          - System call sequences
          - Resource access patterns
          - Control flow patterns
        """
        # Collect behavioral patterns from traces
        patterns = {
            "syscalls": set(),
            "file_access": set(),
            "network": set(),
            "privilege": set(),
        }

        for path in cluster_paths:
            for state in path.trace:
                state_str = str(state).lower()
                # Detect syscall patterns
                if "execve" in state_str:
                    patterns["syscalls"].add("execve")
                if "mprotect" in state_str:
                    patterns["syscalls"].add("mprotect")
                if "ptrace" in state_str:
                    patterns["syscalls"].add("ptrace")
                # File access
                if any(f in state_str for f in ["/etc/shadow", "/etc/passwd"]):
                    patterns["file_access"].add("sensitive_file_read")
                # Network
                if any(n in state_str for n in ["socket", "connect", "sendto"]):
                    patterns["network"].add("network_comm")
                # Privilege
                if "setuid" in state_str or "setgid" in state_str:
                    patterns["privilege"].add("privilege_change")

        # Build LTL formula from patterns (Definition 5)
        ltl_parts = []
        if patterns["file_access"]:
            ltl_parts.append("F(read(f_sensitive))")
        if patterns["network"]:
            ltl_parts.append("F(send(socket, data))")
        if patterns["privilege"]:
            ltl_parts.append("F(uid(σ) ≠ 0 ∧ X(uid(σ) = 0))")
        if "mprotect" in patterns["syscalls"]:
            ltl_parts.append("F(mprotect(σ, RWX) ∧ F(write(σ, .text)))")
        if "execve" in patterns["syscalls"]:
            ltl_parts.append("F(execve(σ, cmd))")

        if ltl_parts:
            return " ∧ ".join(ltl_parts)
        return "F(malicious_behavior)"
