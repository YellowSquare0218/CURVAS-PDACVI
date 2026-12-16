import ctypes as ct
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import find_contours

N = 2048
EPS_MM = 1e-9
lib = ct.CDLL(str(Path(__file__).resolve().with_name("segments.so")))
ptr = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
lib.signed_mm.argtypes = [ptr, ct.c_size_t, ptr, ct.c_size_t, ptr]
lib.signed_mm.restype = None


def loops(field, h):

    pad = bool(np.any(field[[0, -1], :] <= 0) or np.any(field[:, [0, -1]] <= 0))
    if pad:
        field = np.pad(field, 1, constant_values=1.0)
    return [(c - int(pad)) * np.asarray(h) for c in find_contours(field, 0)]


def hard(mask):
    return 0.5 - mask.astype(np.float64)


def signed(points, contours):
    pts = np.ascontiguousarray(points, dtype=np.float64)
    assert pts.ndim == 2 and pts.shape[1] == 2 and contours
    assert all(np.array_equal(c[0], c[-1]) for c in contours)
    edges = np.ascontiguousarray(
        np.concatenate([np.column_stack((c[:-1], c[1:])) for c in contours]), dtype=np.float64
    )
    out = np.empty(len(pts))
    lib.signed_mm(pts, len(pts), edges, len(edges), out)
    assert np.isfinite(out).all()
    return out


def calibrated(mask, h):

    assert np.ndim(h) == 0 and mask.dtype == bool and mask.any()
    contours = loops(hard(mask), h)
    sites = np.concatenate([np.vstack((c[:-1], (c[:-1] + c[1:]) / 2)) for c in contours])
    grid = np.indices(mask.shape).reshape(2, -1).T * h
    d = cKDTree(sites).query(grid)[0].reshape(mask.shape)
    return np.where(mask, -d, d)


def sample(field, h, n=N):
    if field is None or field.min() >= 0:
        return None, "empty"
    contours = loops(field, h)
    if len(contours) != 1:
        return None, "multi"
    c = contours[0]
    if len(c) < 4 or not np.array_equal(c[0], c[-1]):
        return None, "open"
    length = np.r_[0.0, np.linalg.norm(np.diff(c, axis=0), axis=1).cumsum()]
    q = np.arange(n) * length[-1] / n
    return np.column_stack([np.interp(q, length, v) for v in c.T]), ""


def measure(points, field, h):
    if field is None or field.min() >= 0:
        return np.zeros(2)
    d = signed(points, loops(field, h))
    return 360 * (d[:, None] <= np.array([0.0, 0.5]) + EPS_MM).mean(axis=0)
