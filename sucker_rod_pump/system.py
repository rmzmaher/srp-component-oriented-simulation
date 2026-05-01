# -*- coding: utf-8 -*-
import time
from sympy import solve as sym_solve, Tuple, lambdify
import scipy.optimize
from sucker_rod_pump.utils import by_name


class System:
    """Assembles component equations and solves them statically or step-by-step."""

    def __init__(self, components, connection_eqs):
        self.els = components
        self.elsd = {e.name: e for e in components}
        self.eqs = []
        for e in components:
            self.eqs += e.eqs
        self.eqs += connection_eqs

    def solve(self, ics):
        """Static solve: substitute ics, call scipy root on remaining unknowns."""
        eqs = [e.subs(ics) for e in self.eqs]
        eqs = [e for e in eqs if e not in (True, False)]

        unknowns = set()
        for e in eqs:
            for a in (e.lhs - e.rhs).atoms():
                if a.is_Symbol:
                    unknowns.add(a)
        unknowns = list(unknowns)

        f = lambdify([unknowns], [e.lhs - e.rhs for e in eqs], 'numpy')
        sol = scipy.optimize.root(f, [0.0] * len(unknowns), method='lm')
        if not sol.success:
            raise RuntimeError(f"Static solve failed: {sol.message}")
        result = dict(zip(unknowns, sol.x))
        result.update(ics)
        return result

    def prepare(self, boundary_fn):
        """Pre-compile fast lambda for one Euler step."""
        all_syms = Tuple(*self.eqs).atoms()
        vrs_bc = set(boundary_fn.vrs)
        # unknowns: symbols without trailing 'p', not in boundary conditions
        unknowns = {s for s in all_syms if s.is_Symbol and repr(s)[-1] != 'p'} - vrs_bc
        # known at each step: symbols with trailing 'p' plus boundary vars
        known = {s for s in all_syms if s.is_Symbol and repr(s)[-1] == 'p'} | vrs_bc

        print("Compiling symbolic solution (this may take a moment)...")
        t0 = time.time()
        exprs = sym_solve(self.eqs, unknowns)
        print(f"Compiled in {time.time()-t0:.1f}s")

        self._known_vars = list(known)
        self._unknown_vars = list(exprs.keys())
        self._step_fn = lambdify(self._known_vars, list(exprs.values()), 'numpy')

    def step(self, state):
        """Evaluate one Euler step using the pre-compiled lambda."""
        args = [state[k] for k in self._known_vars]
        results = self._step_fn(*args)
        for sym, val in zip(self._unknown_vars, results):
            state[sym] = float(val)
        return state
