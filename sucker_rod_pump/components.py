# -*- coding: utf-8 -*-
from sympy import Symbol, Number, Eq

dt = 0.1  # Euler time step [s]


class Translational1D:
    """Base class for 1D mechanical components with translational motion."""

    def __init__(self, name, args):
        self.name = name
        self.eqs = []
        self.pins = []
        for k, v in args.items():
            if k in ('name', 'self'):
                continue
            if v is None:
                setattr(self, k, Symbol(name + '_' + k))
            elif isinstance(v, (int, float)):
                setattr(self, k, Number(v))
            else:
                raise TypeError(f"{name}.{k}: expected float or None, got {type(v).__name__}")

    def pinEqs(self, pindex, pins):
        """Return equations enforcing position equality and force balance."""
        eqs = []
        f_sum = Number(0)
        for pin in pins:
            eqs.append(Eq(self.pins[pindex]['x'],  pin['x']))
            eqs.append(Eq(self.pins[pindex]['xp'], pin['xp']))
            f_sum += pin['f']
        eqs.append(Eq(self.pins[pindex]['f'], -f_sum))
        return eqs


class Mass(Translational1D):
    """Point mass with translational motion (Newton's 2nd law, Euler discretization)."""

    def __init__(self, name, m=1.0, x=None, xp=None, v=None, vp=None,
                 a=None, f1=None, f2=None):
        Translational1D.__init__(self, name, locals())
        self.eqs = [
            Eq(self.m * self.a, self.f1 + self.f2),
            Eq(self.a, (self.v - self.vp) / dt),
            Eq(self.v, (self.x - self.xp) / dt),
        ]
        self.pins = [
            {'x': self.x, 'xp': self.xp, 'f': self.f1},
            {'x': self.x, 'xp': self.xp, 'f': self.f2},
        ]


class SpringDamper(Translational1D):
    """Parallel spring-damper element."""

    def __init__(self, name, c=1.0, d=0.1, x1=None, x2=None, x1p=None,
                 x2p=None, vrel=None, f1=None, f2=None):
        Translational1D.__init__(self, name, locals())
        self.eqs = [
            Eq(self.c * (self.x2 - self.x1) + self.d * self.vrel, self.f2),
            Eq(-self.f2, self.f1),
            Eq(self.vrel, (self.x2 - self.x2p) / dt - (self.x1 - self.x1p) / dt),
        ]
        self.pins = [
            {'x': self.x1, 'xp': self.x1p, 'f': self.f1},
            {'x': self.x2, 'xp': self.x2p, 'f': self.f2},
        ]


class Force(Translational1D):
    """Applied force whose point of application has translational motion."""

    def __init__(self, name, f=None, x=None, xp=None):
        Translational1D.__init__(self, name, locals())
        self.pins = [
            {'x': self.x, 'xp': self.xp, 'f': -self.f},
        ]
