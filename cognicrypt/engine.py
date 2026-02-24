"""Concolic execution engine for CogniCrypt.

The CogniCrypt paper proposes a concolic execution engine built on
angr and Z3 to explore program paths while maintaining both
concrete and symbolic state.  In this simplified version we do not
depend on angr or Z3; instead, we provide a light‑weight abstraction
around a user‑supplied callable (the *program*) and generate mock
path constraints and traces.  When `angr` and `z3` are available
they will be used automatically to perform real symbolic execution.

Classes:
    SymbolicState: A container for the symbolic and concrete state
        of the program under test.
    ConcolicEngine: Encapsulates the core functionality of the
        concolic engine—initialising the program, exploring a single
        path, forking new states and running concrete execution.

This module corresponds to the concolic engine described in Section 5.2
of the paper【948279467055932†L668-L731】.  Listing 1.1 shows an example
implementation using angr; here we substitute a simplified version that
should run in environments lacking those heavy dependencies.  When
possible, the engine will attempt to import and use angr; otherwise it
falls back to a stub that records the call history and treats every
branch as symbolic.
"""

from __future__ import annotations

import inspect
import logging
import random
from collections import namedtuple
from typing import Any, Callable, List, Optional, Tuple

try:
    import angr  # type: ignore
    import claripy  # type: ignore
except ImportError:
    angr = None  # type: ignore
    claripy = None  # type: ignore

# A simple data structure representing the outcome of exploring a
# single path.  `trace` is a list of executed instructions or API
# calls (represented as strings).  `path_constraint` is a list of
# symbolic constraints describing the branch predicates taken along
# the path.  `branch_points` is a list of indices into `path_constraint`
# where alternative branches may be explored.  This mirrors the
# `(τ, π, B)` tuple returned in Algorithm 1【948279467055932†L465-L521】.
ExplorationResult = namedtuple(
    "ExplorationResult",
    ["trace", "path_constraint", "branch_points"],
)


class SymbolicState:
    """Represents a single symbolic program state.

    In the absence of a true symbolic execution engine, we record
    a concrete input to the program, a list of constraints collected
    along the path, and a call trace.  When angr is available we
    store the underlying `angr.SimState` object here as well.
    """

    def __init__(
        self,
        concrete_input: Optional[Any] = None,
        constraints: Optional[List[str]] = None,
        trace: Optional[List[str]] = None,
        sim_state: Optional[Any] = None,
    ) -> None:
        self.concrete_input = concrete_input
        self.constraints = constraints or []
        self.trace = trace or []
        self.sim_state = sim_state

    def copy(self) -> "SymbolicState":
        """Create a shallow copy of this symbolic state."""
        return SymbolicState(
            concrete_input=self.concrete_input,
            constraints=list(self.constraints),
            trace=list(self.trace),
            sim_state=self.sim_state,
        )

    def add_constraint(self, constraint: str) -> None:
        self.constraints.append(constraint)

    def add_trace_entry(self, entry: str) -> None:
        self.trace.append(entry)


class ConcolicEngine:
    """A simplified concolic execution engine.

    Parameters
    ----------
    program : Callable[[Any], Any]
        A Python callable representing the program to be analysed.  It
        should accept a single argument (the input) and return a
        boolean or numeric value.  For real use cases this would be
        replaced by loading a binary into angr【948279467055932†L668-L731】.
    max_input_size : int, optional
        Maximum input size in bytes when creating symbolic bitvectors.
        Ignored in the stub implementation.
    use_angr : bool, optional
        If set to True and angr is available, will use angr to
        initialise a project and simulation manager as in Listing 1.1
        of the paper【948279467055932†L668-L731】.
    """

    def __init__(
        self,
        program: Callable[[Any], Any],
        max_input_size: int = 256,
        use_angr: bool = True,
    ) -> None:
        self.program = program
        self.max_input_size = max_input_size
        self.use_angr = use_angr and angr is not None and claripy is not None
        self.project = None
        self.simgr = None
        self.symbolic_input = None
        if self.use_angr:
            try:
                self._init_angr(project_path=inspect.getsourcefile(program))
            except Exception as exc:
                logging.warning(
                    "Failed to initialise angr (%s); falling back to stub implementation",
                    exc,
                )
                self.use_angr = False

    def _init_angr(self, project_path: str) -> None:
        """Initialise angr project and simulation manager.

        When angr and claripy are available, we follow the initialisation
        procedure from Listing 1.1【948279467055932†L668-L731】.  This creates a
        symbolic bitvector for the program input and a simulation manager
        from which execution states can be forked.
        """
        project = angr.Project(
            project_path,
            auto_load_libs=False,
            use_sim_procedures=True,
        )
        # Create an unconstrained symbolic input bitvector
        sym_input = claripy.BVS("input", 8 * self.max_input_size)
        state = project.factory.full_init_state(
            args=[project_path],
            stdin=angr.SimFileStream(
                name="stdin",
                content=sym_input,
                has_end=True,
            ),
            add_options={
                angr.options.SYMBOLIC_WRITE_ADDRESSES,
                angr.options.ZERO_FILL_UNCONSTRAINED_MEMORY,
                angr.options.ZERO_FILL_UNCONSTRAINED_REGISTERS,
            },
        )
        simgr = project.factory.simulation_manager(state)
        self.project = project
        self.simgr = simgr
        self.symbolic_input = sym_input

    def get_initial_state(self) -> SymbolicState:
        """Return the initial symbolic state.

        If angr is being used, returns a wrapper around the initial
        `angr.SimState`.  Otherwise returns a state with no
        constraints and a default concrete input (here a random byte
        string).  The initial input corresponds to σ₀ in Algorithm 1
        【948279467055932†L465-L521】.
        """
        if self.use_angr and self.simgr is not None:
            state = self.simgr.active[0]
            return SymbolicState(sim_state=state)
        # In the stub implementation we pick a random concrete input of
        # appropriate size.  Users can override this by passing a
        # deterministic input to the `program` when they create their
        # own state.
        concrete_input = bytes(random.getrandbits(8) for _ in range(self.max_input_size))
        return SymbolicState(concrete_input=concrete_input)

    def explore(self, state: SymbolicState) -> ExplorationResult:
        """Explore one path from the given symbolic state.

        When using angr this method will step the simulation manager
        one instruction and collect the trace, path constraint and
        branch points.  In the stub version we simply execute the
        user‑provided program on the concrete input recorded in the
        state.  We simulate a single branch by generating a dummy
        constraint and a single branch point at index 0.  This
        corresponds to line 9 of Algorithm 1 where the engine explores
        one path and returns (τ, π, B)【948279467055932†L465-L521】.

        Returns
        -------
        ExplorationResult
            A named tuple containing the trace, path constraint and
            branch point indices.
        """
        if self.use_angr and state.sim_state is not None:
            # Real symbolic execution path exploration
            # Step the simulation manager until either a branch or termination
            simgr = self.simgr
            simgr.step(num_inst=1)
            # Collect active states
            active_states = simgr.active
            # For simplicity we only explore one active state; path
            # constraints and branch points would need to be extracted
            # from the state's history.  Here we approximate them.
            if active_states:
                active_state = active_states[0]
                trace = ["angr_step"]
                # Extract the path constraints from the solver
                try:
                    path_constraints = [str(c) for c in active_state.solver.constraints]
                except Exception:
                    path_constraints = []
                branch_points: List[int] = []  # unknown
                return ExplorationResult(trace, path_constraints, branch_points)
        # Stub implementation: simulate a single branch
        trace: List[str] = []
        path_constraint: List[str] = []
        branch_points: List[int] = []
        if state.concrete_input is not None:
            try:
                result = self.program(state.concrete_input)
                trace.append(f"program_return:{result}")
            except Exception as exc:
                trace.append(f"program_error:{exc}")
        # Add a dummy symbolic constraint to indicate a branch.  In a
        # real symbolic execution engine this would be a boolean
        # expression over symbolic variables.
        dummy_constraint = "x0 > 0"
        path_constraint.append(dummy_constraint)
        branch_points.append(0)
        return ExplorationResult(trace, path_constraint, branch_points)

    def fork_state(self, state: SymbolicState, new_constraint: str) -> SymbolicState:
        """Fork a new symbolic state with an additional constraint.

        In a full concolic engine this would create a copy of the
        underlying `angr.SimState` with the new path constraint
        applied via the solver.  The stub version simply copies the
        state and appends the constraint to its internal list.
        """
        new_state = state.copy()
        new_state.add_constraint(new_constraint)
        return new_state

    def concrete_execute(self, program: Callable[[Any], Any], model: Any) -> List[str]:
        """Execute the program with a concrete model of the inputs.

        This corresponds to line 13 of Algorithm 1 where the path
        constraint model is used to produce a concrete trace τ_c by
        executing the program with the satisfying assignment【948279467055932†L465-L521】.  In the
        stub version the concrete model is simply passed into the
        program and we record the return value as a single trace entry.

        Parameters
        ----------
        program : callable
            The program to execute.
        model : Any
            Concrete input model (e.g., bytes) to pass to the program.

        Returns
        -------
        list
            A list of trace entries produced by the program.
        """
        try:
            result = program(model)
            return [f"program_return:{result}"]
        except Exception as exc:
            return [f"program_error:{exc}"]

    def disasm(self, state: SymbolicState) -> str:
        """Return a disassembly string for the current state.

        The LLM path prioritizer in the paper uses a disassembly
        representation along with the symbolic constraint as context for
        the LLM【948279467055932†L745-L819】.  In a real implementation this would
        involve decoding machine instructions using Capstone.  Here we
        return a placeholder string that contains the program's source
        code when available.
        """
        try:
            source = inspect.getsource(self.program)
            return source
        except Exception:
            return "(disassembly unavailable)"