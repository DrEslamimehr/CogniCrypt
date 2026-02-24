"""
Concolic Execution Engine — angr 9.2 + Z3 4.12.

Implements Section 5.2 of the paper:
  - Listing 1.1: Concolic Engine Initialization
  - Listing 1.2: Z3 Solver Configuration
  - Definition 7: Concolic Execution
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import angr
import claripy
from z3 import Solver, set_param

from cognicrypt.config import ConcolicConfig

logger = logging.getLogger(__name__)


@dataclass
class ExplorationResult:
    """Result of exploring a single symbolic state."""
    trace: list[Any]
    path_constraint: Any  # claripy AST
    branch_points: list[Any]
    disassembly: str
    concrete_input: Optional[bytes] = None
    feasible: bool = True


class ConcolicEngine:
    """
    Concolic execution engine built on angr 9.2.

    Wraps angr's simulation manager and claripy symbolic backend
    to provide concolic exploration of binary programs.
    """

    def __init__(self, binary_path: str, config: ConcolicConfig | None = None):
        self.binary_path = binary_path
        self.config = config or ConcolicConfig()
        self.project: angr.Project | None = None
        self.simgr: angr.SimulationManager | None = None
        self.sym_input: Any = None
        self._configure_z3()
        self._init_engine()

    def _configure_z3(self) -> None:
        """Configure Z3 solver parameters (Listing 1.2)."""
        z3cfg = self.config.z3
        set_param("parallel.enable", z3cfg.parallel_enable)
        set_param("parallel.threads.max", z3cfg.parallel_threads_max)
        logger.info(
            "Z3 configured: timeout=%dms, threads=%d",
            z3cfg.timeout_ms, z3cfg.parallel_threads_max,
        )

    def _init_engine(self) -> None:
        """Initialize angr project and simulation manager (Listing 1.1)."""
        self.project = angr.Project(
            self.binary_path,
            auto_load_libs=self.config.auto_load_libs,
            use_sim_procedures=self.config.use_sim_procedures,
        )

        # Create symbolic bitvectors for input
        self.sym_input = claripy.BVS(
            "input", 8 * self.config.max_input_size
        )

        state = self.project.factory.full_init_state(
            args=[self.binary_path],
            stdin=angr.SimFileStream(
                name="stdin",
                content=self.sym_input,
                has_end=True,
            ),
            add_options={
                angr.options.SYMBOLIC_WRITE_ADDRESSES,
                angr.options.ZERO_FILL_UNCONSTRAINED_MEMORY,
                angr.options.ZERO_FILL_UNCONSTRAINED_REGISTERS,
            },
        )

        self.simgr = self.project.factory.simulation_manager(state)
        logger.info("Concolic engine initialized for %s", self.binary_path)

    def get_initial_state(self) -> Any:
        """Return the initial symbolic state."""
        if self.simgr and self.simgr.active:
            return self.simgr.active[0]
        raise RuntimeError("No active states in simulation manager")

    def explore(self, state: Any) -> ExplorationResult:
        """
        Explore from a given symbolic state, executing one step
        and collecting branch points (Definition 7, Algorithm 1 lines 9-10).
        """
        # Create a new simulation manager from the given state
        simgr = self.project.factory.simulation_manager(state.copy())

        # Step one basic block
        simgr.step()

        # Collect results
        trace = []
        branch_points = []
        path_constraint = state.solver.constraints

        # Gather all successor states (active + deadended)
        successors = list(simgr.active) + list(simgr.deadended)

        for succ in successors:
            trace.append(succ)
            # Each successor with different constraints is a branch point
            if succ.solver.constraints != path_constraint:
                branch_points.append(succ)

        # Get disassembly at current address
        disasm = self._disassemble(state)

        # Build the combined path constraint
        combined_constraint = state.solver.constraints
        if simgr.active:
            combined_constraint = simgr.active[0].solver.constraints

        return ExplorationResult(
            trace=trace,
            path_constraint=combined_constraint,
            branch_points=branch_points,
            disassembly=disasm,
        )

    def concrete_execute(self, concrete_input: bytes) -> list[Any]:
        """
        Execute the binary with concrete input and record the trace
        (Algorithm 1, line 13).
        """
        state = self.project.factory.full_init_state(
            args=[self.binary_path],
            stdin=angr.SimFileStream(
                name="stdin",
                content=claripy.BVV(concrete_input),
                has_end=True,
            ),
        )
        simgr = self.project.factory.simulation_manager(state)

        trace = []
        while simgr.active:
            simgr.step()
            for s in simgr.active:
                trace.append(s)

        return trace

    def fork_state(self, state: Any, new_constraint: Any) -> Any:
        """
        Fork a state with a negated branch constraint
        (Algorithm 1, line 21).
        """
        forked = state.copy()
        forked.solver.add(new_constraint)
        return forked

    def check_satisfiability(self, state_or_constraints: Any) -> tuple[bool, Optional[bytes]]:
        """
        Check path constraint satisfiability using Z3
        (Algorithm 1, lines 11-12).

        Returns (is_sat, concrete_model_or_None).
        """
        if hasattr(state_or_constraints, "solver"):
            solver = state_or_constraints.solver
            if solver.satisfiable():
                try:
                    concrete = solver.eval(self.sym_input, cast_to=bytes)
                    return True, concrete
                except Exception:
                    return True, None
            return False, None

        # Raw claripy constraints
        solver = claripy.Solver()
        for c in state_or_constraints:
            solver.add(c)
        if solver.satisfiable():
            try:
                concrete = solver.eval(self.sym_input, cast_to=bytes)
                return True, concrete
            except Exception:
                return True, None
        return False, None

    def _disassemble(self, state: Any, num_insns: int = 20) -> str:
        """Disassemble instructions at the current state's program counter."""
        try:
            block = self.project.factory.block(state.addr)
            return "\n".join(
                f"  0x{insn.address:x}: {insn.mnemonic} {insn.op_str}"
                for insn in block.capstone.insns[:num_insns]
            )
        except Exception as e:
            logger.debug("Disassembly failed at 0x%x: %s", state.addr, e)
            return f"<disassembly unavailable at 0x{state.addr:x}>"

    def get_syscalls(self, trace: list[Any]) -> list[str]:
        """Extract system call sequence from a concrete trace (Algorithm 4, line 6)."""
        syscalls = []
        for state in trace:
            history = state.history
            if hasattr(history, "jumpkind") and history.jumpkind == "Ijk_Sys_syscall":
                try:
                    syscall_num = state.regs.eax if self.project.arch.bits == 32 else state.regs.rax
                    syscalls.append(str(state.solver.eval(syscall_num)))
                except Exception:
                    syscalls.append("unknown")
        return syscalls

    def get_cfg(self, trace: list[Any]) -> dict:
        """
        Build a control flow graph from the trace (Algorithm 4, lines 8-12).
        Returns dict with nodes, edges, and metrics.
        """
        nodes = set()
        edges = set()
        prev_addr = None

        for state in trace:
            addr = state.addr
            nodes.add(addr)
            if prev_addr is not None:
                edges.add((prev_addr, addr))
            prev_addr = addr

        # Compute cyclomatic complexity: M = E - N + 2P (P=1 for single component)
        cyclomatic = len(edges) - len(nodes) + 2

        return {
            "nodes": list(nodes),
            "edges": list(edges),
            "num_nodes": len(nodes),
            "num_edges": len(edges),
            "cyclomatic_complexity": max(1, cyclomatic),
        }

    def encode_path(self, state: Any) -> str:
        """
        Encode a path constraint and disassembly context for LLM consumption
        (Algorithm 1, line 22).
        """
        constraint_str = "\n".join(str(c) for c in state.solver.constraints[-10:])
        disasm_str = self._disassemble(state)
        return f"Path Constraint:\n{constraint_str}\n\nDisassembly:\n{disasm_str}"
