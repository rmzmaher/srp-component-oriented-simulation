# -*- coding: utf-8 -*-
from sucker_rod_pump.components import dt
from sucker_rod_pump.utils import by_name


def euler_integrate(system, initial_state, time_end, boundary_fn):
    """
    Euler time integration over a System.

    Args:
        system:        assembled System instance (prepare() will be called here)
        initial_state: dict {symbol: float} from static solve
        time_end:      simulation end time [s]
        boundary_fn:   callable(state, t) -> dict; must have .vrs attribute

    Returns:
        (times, states) — list of floats, list of state dicts
    """
    system.prepare(boundary_fn)

    state = initial_state.copy()
    times = []
    states = []
    t = 0.0

    while t < time_end:
        # advance previous-value registers: xp <- x, x1p <- x1, etc.
        for k in list(state.keys()):
            k_name = repr(k)
            if k_name.endswith('p'):
                current_val = by_name(state, k_name[:-1])
                if current_val is not None:
                    state[k] = current_val

        # inject boundary conditions
        state.update(boundary_fn(state, t))

        # solve current step
        state = system.step(state)

        times.append(t)
        states.append(state.copy())
        t += dt

    return times, states
