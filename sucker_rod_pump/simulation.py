# -*- coding: utf-8 -*-
import math
from sucker_rod_pump.components import SpringDamper, Mass, Force
from sucker_rod_pump.system import System
from sucker_rod_pump.solver import euler_integrate

# Physical parameters — two-section rod string
FS = (-18494.0, -16193.0)   # section weights [N]
FR = -18499.0                # fluid weight above plunger [N]

# Surface motion parameters
_A = 2.1 / 2        # amplitude [m]
_N = 6.4 / 60       # frequency [Hz]


def _motion(t):
    """Harmonic displacement of the surface point."""
    return _A * math.sin(2 * math.pi * _N * t)


def _plunger_force(v):
    """Nonlinear force on pump plunger depending on velocity direction."""
    F = FS[1]
    if v > 0:
        F += FR
    return F * math.tanh(abs(v) / 0.01)


def run():
    """
    Build the two-section rod string, run static + dynamic simulation.

    Returns:
        times  — list of time values [s]
        states — list of state dicts per time step
        refs   — dict with component references needed for plotting:
                 {'s1': s1, 'm2': m2, 'fs': FS}
    """
    # --- components ---
    s1 = SpringDamper(name='s1', c=114926.0, d=5458.0)
    m1 = Mass(name='m1', m=2112.0)
    f1 = Force(name='f1', f=FS[0])
    s2 = SpringDamper(name='s2', c=73021.0,  d=3468.0)
    m2 = Mass(name='m2', m=1850.0)
    f2 = Force(name='f2')   # force value set dynamically by boundary_fn

    # --- topology: [s1]---[m1]-+-[s2]---[m2]-+
    #                           |             |
    #                          [f1]          [f2]
    peqs  = s1.pinEqs(1, [m1.pins[0]])
    peqs += m1.pinEqs(1, [s2.pins[0], f1.pins[0]])
    peqs += s2.pinEqs(1, [m2.pins[0]])
    peqs += m2.pinEqs(1, [f2.pins[0]])

    system = System([s1, m1, f1, s2, m2, f2], peqs)

    # --- static solve (zero velocity/acceleration, full static load) ---
    ics = {
        m1.v: 0.0, m1.a: 0.0,
        m2.v: 0.0, m2.a: 0.0,
        s1.x1: 0.0, s1.x1p: 0.0,
        f2.f: FS[1] + FR,
    }
    static_state = system.solve(ics)

    # --- boundary conditions ---
    def boundary_fn(state, t):
        return {
            s1.x1:  _motion(t),
            f2.f:   _plunger_force(state[m2.v]),
        }
    boundary_fn.vrs = (s1.x1, f2.f)

    # --- dynamic simulation: 2 full cycles ---
    time_end = 2 * 60 / 6.4
    times, states = euler_integrate(system, static_state, time_end, boundary_fn)

    return times, states, {'s1': s1, 'm2': m2, 'fs': FS}


def step_generator():
    """
    Yield (t, state) one Euler step at a time for animation use.
    First yield is (None, refs) so the caller can get component references.
    Loops continuously after time_end.
    """
    from sucker_rod_pump.components import dt
    from sucker_rod_pump.utils import by_name

    # --- identical model setup as run() ---
    s1 = SpringDamper(name='s1', c=114926.0, d=5458.0)
    m1 = Mass(name='m1', m=2112.0)
    f1 = Force(name='f1', f=FS[0])
    s2 = SpringDamper(name='s2', c=73021.0, d=3468.0)
    m2 = Mass(name='m2', m=1850.0)
    f2 = Force(name='f2')

    peqs  = s1.pinEqs(1, [m1.pins[0]])
    peqs += m1.pinEqs(1, [s2.pins[0], f1.pins[0]])
    peqs += s2.pinEqs(1, [m2.pins[0]])
    peqs += m2.pinEqs(1, [f2.pins[0]])

    system = System([s1, m1, f1, s2, m2, f2], peqs)

    ics = {
        m1.v: 0.0, m1.a: 0.0,
        m2.v: 0.0, m2.a: 0.0,
        s1.x1: 0.0, s1.x1p: 0.0,
        f2.f: FS[1] + FR,
    }
    state = system.solve(ics)

    def boundary_fn(st, t):
        return {s1.x1: _motion(t), f2.f: _plunger_force(st[m2.v])}
    boundary_fn.vrs = (s1.x1, f2.f)

    system.prepare(boundary_fn)

    refs = {'s1': s1, 'm2': m2, 'fs': FS}
    yield (None, refs)   # first yield: hand refs to caller

    t = 0.0
    time_end = 2 * 60 / 6.4

    while True:
        # advance previous-value registers
        for k in list(state.keys()):
            k_name = repr(k)
            if k_name.endswith('p'):
                current_val = by_name(state, k_name[:-1])
                if current_val is not None:
                    state[k] = current_val

        state.update(boundary_fn(state, t))
        state = system.step(state)

        yield (t, state.copy())

        t += dt
        if t >= time_end:
            t = 0.0   # loop back for continuous animation
