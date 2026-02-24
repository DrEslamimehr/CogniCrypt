"""
Symbolic Feature Extraction — Algorithm 4.

Extracts feature vectors from path constraints and concrete traces for
the vulnerability classifier:
  - Constraint complexity features (lines 2-5)
  - System call features (lines 6-7)
  - Control flow features (lines 8-12)
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np

from cognicrypt.config import ClassifierConfig

logger = logging.getLogger(__name__)

# Standard Linux x86-64 syscall names for bag-of-syscalls encoding
SYSCALL_NAMES = [
    "read", "write", "open", "close", "stat", "fstat", "lstat", "poll",
    "lseek", "mmap", "mprotect", "munmap", "brk", "ioctl", "access",
    "pipe", "select", "sched_yield", "mremap", "msync", "mincore",
    "madvise", "shmget", "shmat", "shmctl", "dup", "dup2", "pause",
    "nanosleep", "getitimer", "alarm", "setitimer", "getpid", "sendfile",
    "socket", "connect", "accept", "sendto", "recvfrom", "sendmsg",
    "recvmsg", "shutdown", "bind", "listen", "getsockname", "getpeername",
    "socketpair", "setsockopt", "getsockopt", "clone", "fork", "vfork",
    "execve", "exit", "wait4", "kill", "uname", "semget", "semop",
    "semctl", "shmdt", "msgget", "msgsnd", "msgrcv", "msgctl", "fcntl",
    "flock", "fsync", "fdatasync", "truncate", "ftruncate", "getdents",
    "getcwd", "chdir", "fchdir", "rename", "mkdir", "rmdir", "creat",
    "link", "unlink", "symlink", "readlink", "chmod", "fchmod", "chown",
    "fchown", "lchown", "umask", "gettimeofday", "getrlimit", "getrusage",
    "sysinfo", "times", "ptrace", "getuid", "syslog", "getgid", "setuid",
    "setgid", "geteuid", "getegid",
]


class FeatureExtractor:
    """
    Extracts feature vectors from path constraints and traces.

    Implements Algorithm 4 with four feature groups:
      1. Constraint complexity (4 features)
      2. System call bag (num_syscall_types features)
      3. Reserved padding
      4. Control flow graph metrics (4 features)
    """

    def __init__(self, config: ClassifierConfig | None = None):
        self.config = config or ClassifierConfig()
        self.feature_dim = self.config.feature_dim
        self.syscall_index = {name: i for i, name in enumerate(SYSCALL_NAMES)}

    def extract(
        self,
        state: Any,
        concrete_trace: list[Any],
        engine: Any = None,
    ) -> np.ndarray:
        """
        Algorithm 4: Extract feature vector f ∈ R^d.

        Args:
            state: angr symbolic state with solver.constraints.
            concrete_trace: List of concrete execution states.
            engine: ConcolicEngine instance for helper methods.

        Returns:
            Feature vector as numpy array of shape (feature_dim,).
        """
        f = np.zeros(self.feature_dim, dtype=np.float32)

        # ---- Constraint complexity features (Algorithm 4, lines 2-5) ----
        constraints = []
        if hasattr(state, "solver"):
            constraints = state.solver.constraints

        # f[0] ← |Vars(π)|: number of symbolic variables
        f[0] = self._count_symbolic_vars(constraints)

        # f[1] ← Depth(AST(π)): AST depth of constraint
        f[1] = self._ast_depth(constraints)

        # f[2] ← |{c ∈ π : c is a disjunction}|
        f[2] = self._count_disjunctions(constraints)

        # f[3] ← |{c ∈ π : c involves bitwise ops}|
        f[3] = self._count_bitwise_ops(constraints)

        # ---- System call features (Algorithm 4, lines 6-7) ----
        syscalls = []
        if engine:
            syscalls = engine.get_syscalls(concrete_trace)
        f[4:4 + len(SYSCALL_NAMES)] = self._bag_of_syscalls(syscalls)

        # ---- Control flow features (Algorithm 4, lines 8-12) ----
        cfg_data = {"num_nodes": 0, "num_edges": 0, "cyclomatic_complexity": 1}
        if engine and concrete_trace:
            cfg_data = engine.get_cfg(concrete_trace)

        d = self.feature_dim
        # f[d-4] ← |V(G)|: number of basic blocks
        f[d - 4] = cfg_data.get("num_nodes", 0)
        # f[d-3] ← |E(G)|: number of edges
        f[d - 3] = cfg_data.get("num_edges", 0)
        # f[d-2] ← CyclomaticComplexity(G)
        f[d - 2] = cfg_data.get("cyclomatic_complexity", 1)
        # f[d-1] ← MaxLoopNesting(G)
        f[d - 1] = self._estimate_loop_nesting(cfg_data)

        return f

    def _count_symbolic_vars(self, constraints: list) -> float:
        """Count unique symbolic variables in the path constraint."""
        variables = set()
        for c in constraints:
            if hasattr(c, "variables"):
                variables.update(c.variables)
        return float(len(variables))

    def _ast_depth(self, constraints: list) -> float:
        """Compute maximum AST depth of the path constraint."""
        max_depth = 0
        for c in constraints:
            max_depth = max(max_depth, self._node_depth(c))
        return float(max_depth)

    def _node_depth(self, node: Any, current: int = 0) -> int:
        """Recursively compute AST depth of a claripy node."""
        if not hasattr(node, "args") or not node.args:
            return current
        return max(
            self._node_depth(arg, current + 1)
            for arg in node.args
            if hasattr(arg, "args")
        ) if any(hasattr(a, "args") for a in node.args) else current + 1

    def _count_disjunctions(self, constraints: list) -> float:
        """Count disjunctions (Or nodes) in the constraint AST."""
        count = 0
        for c in constraints:
            count += self._count_op(c, "Or")
        return float(count)

    def _count_bitwise_ops(self, constraints: list) -> float:
        """Count bitwise operations in the constraint AST."""
        bitwise_ops = {"__and__", "__or__", "__xor__", "__lshift__", "__rshift__",
                       "LShR", "RotateLeft", "RotateRight"}
        count = 0
        for c in constraints:
            count += sum(self._count_op(c, op) for op in bitwise_ops)
        return float(count)

    def _count_op(self, node: Any, op_name: str) -> int:
        """Count occurrences of a specific operation in an AST."""
        count = 0
        if hasattr(node, "op") and node.op == op_name:
            count += 1
        if hasattr(node, "args"):
            for arg in node.args:
                if hasattr(arg, "op"):
                    count += self._count_op(arg, op_name)
        return count

    def _bag_of_syscalls(self, syscalls: list[str]) -> np.ndarray:
        """
        Bag-of-syscalls encoding (Algorithm 4, line 7).
        Returns a vector where each element is the count of that syscall.
        """
        bag = np.zeros(len(SYSCALL_NAMES), dtype=np.float32)
        for sc in syscalls:
            sc_lower = sc.lower().strip()
            if sc_lower in self.syscall_index:
                bag[self.syscall_index[sc_lower]] += 1.0
            else:
                # Try to match by syscall number
                try:
                    idx = int(sc_lower)
                    if 0 <= idx < len(SYSCALL_NAMES):
                        bag[idx] += 1.0
                except ValueError:
                    pass
        return bag

    def _estimate_loop_nesting(self, cfg_data: dict) -> float:
        """
        Estimate max loop nesting depth from CFG metrics.
        Heuristic: uses ratio of back edges to forward edges.
        """
        edges = cfg_data.get("num_edges", 0)
        nodes = cfg_data.get("num_nodes", 0)
        if nodes <= 1:
            return 0.0
        back_edges = max(0, edges - nodes + 1)
        return float(min(back_edges, 10))
