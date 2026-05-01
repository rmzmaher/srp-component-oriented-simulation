# -*- coding: utf-8 -*-

def by_name(d, name):
    """Return the value from dict d whose key repr matches name."""
    for k in d:
        if repr(k) == name:
            return d[k]
