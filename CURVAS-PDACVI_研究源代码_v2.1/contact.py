from itertools import product

import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from skimage.measure import find_contours

PHASES = tuple(product((0.125, 0.375, 0.625, 0.875), repeat=2))
TOLS = np.array([0.0, 0.25, 0.5, 1.0])
N = 2048


def grade(angle):
    if not np.isfinite(angle) or not 0 <= angle <= 360:
        raise ValueError("invalid angle")
    return int(angle > 0) + int(angle > 180)


def discordance(grades):
    g = np.asarray(grades)
    if g.ndim != 1 or len(g) < 2 or not np.isin(g, [0, 1, 2]).all():
        raise ValueError("invalid grade vector")
    count = np.bincount(g, minlength=3)
    return 1 - (count @ (count - 1)) / (len(g) * (len(g) - 1))


def sdf(m, spacing):
    assert m.dtype == bool and m.any() and not m.all()
    return distance_transform_edt(~m, sampling=spacing) - distance_transform_edt(
        m, sampling=spacing
    )


def target_coords(shape, origin, spacing, shift, step=1.0):

    axes = []
    for size, start, h, offset in zip(shape, origin, spacing, shift):
        lo = int(np.ceil(start * h / step - offset))
        hi = int(np.floor((start + size - 1) * h / step - offset))
        axes.append((np.arange(lo, hi + 1) + offset) * step / h - start)
    return np.array(np.meshgrid(*axes, indexing="ij"))


def project(mask, field, coords, method, pixel=1.0):
    if method == "native":
        return field
    if method == "C":
        return map_coordinates(field, coords, order=1, mode="nearest")
    assert method in ("A", "B")
    sampled = (
        map_coordinates(mask, coords, output=float, order=int(method == "B"), mode="nearest")
        >= 0.5
    )
    return sdf(sampled, pixel) if sampled.any() else None


def arc_points(vfield, spacing, n=N):
    if vfield is None or vfield.min() >= 0:
        return None, "vessel_lost"
    contours = find_contours(vfield, 0)
    if len(contours) != 1:
        return None, f"rings_{len(contours)}"
    c = contours[0]
    if len(c) < 4 or not np.array_equal(c[0], c[-1]):
        return None, "invalid_loop"
    arc = np.r_[0.0, np.linalg.norm(np.diff(c, axis=0) * spacing, axis=1).cumsum()]
    q = np.linspace(0.0, arc[-1], n, endpoint=False)
    return np.array([np.interp(q, arc, a) for a in c.T]), ""


def distances(points, tfield):
    d = map_coordinates(tfield, points, order=1, cval=np.nan)
    if not np.isfinite(d).all():
        raise ValueError("nonfinite contour distances")
    return d


def angles(d):
    return 360 * (d[:, None] <= TOLS).mean(axis=0)
