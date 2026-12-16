import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad
from functools import lru_cache


@lru_cache(None)
def truth(a, b, angle, gap, tol):

    def speed(u):
        return np.hypot(a * np.sin(u), b * np.cos(u))

    if angle == 0:
        if tol <= gap:
            return 0.0
        end = np.arccos(1 - (tol - gap) / a)
    else:
        theta = np.deg2rad(angle / 2)
        if a == b:
            return angle + np.degrees(4 * np.arcsin(tol / (2 * a)))
        u0 = np.arctan2(a * np.sin(theta), b * np.cos(theta))
        direction = np.array([np.cos(theta), np.sin(theta)])

        def offset(u):
            delta = np.array([a * (np.cos(u) - np.cos(u0)), b * (np.sin(u) - np.sin(u0))])
            return np.linalg.norm(delta - np.clip(delta @ direction, 0, 6) * direction) - tol

        end = brentq(offset, u0, np.pi) if tol else u0
    ratio = quad(speed, 0, end, epsabs=1e-11)[0] / quad(speed, 0, np.pi, epsabs=1e-11)[0]
    return 180.0 if abs(ratio - 0.5) < 1e-12 else 360 * ratio


@lru_cache(None)
def projected_reference(a, b, angle, tol):

    if a == b:
        return truth(a, b, angle, 0.0, tol)
    end = np.deg2rad(angle / 2)
    p = np.array([a * np.cos(end), b * np.sin(end)])

    def dist(u):
        delta = np.array([a * np.cos(u), b * np.sin(u)]) - p
        return (
            np.linalg.norm(delta - np.clip((delta @ p) / (p @ p), 0.0, 6 / min(a, b)) * p) - tol
        )

    if tol:
        end = brentq(dist, end, np.pi)

    def ds(u):
        return np.hypot(a * np.sin(u), b * np.cos(u))

    return 360 * quad(ds, 0, end)[0] / quad(ds, 0, np.pi)[0]
