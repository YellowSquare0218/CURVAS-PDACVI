import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys
import numpy as np
from patients import Volume, DZ, PHASES
from phantoms import WEDGES
from refs import truth, projected_reference
from geometry import sample, measure


def run(job):
    tilt, rot = job
    h, dz, r = 0.7, 1.0, 4.0
    c, s = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))

    u, v, z = np.ogrid[-52:53, -32:33, -12:13]
    x, y = u * h * c - z * dz * s, v * h
    radius = np.hypot(x, y)
    phi = np.abs(np.arctan2(y, x) if rot == 0 else np.arctan2(-x, y))
    vessel = Volume(radius <= r, h, dz)
    configs = [("native", dz, 0.0)] + list(product(("B", "C"), DZ, PHASES))
    points = []
    for method, d, p in configs:
        mm = 12 * dz + (p if p < 0.5 else p - 1) * d
        q, issue = sample(vessel.evaluate(method, mm, d), h)
        assert not issue
        points.append((method, d, p, mm, q))
    rows = []
    for w in (*WEDGES, 360):
        if rot and w == 360:
            continue
        t = (radius > r) & (radius <= r + (12 if w == 360 else 6))
        if w < 360:
            t &= phi < np.deg2rad(w / 2)
        tumor = Volume(t, h, dz)
        for method, d, p, mm, q in points:
            tf = tumor.evaluate(method, mm, d)
            assert tf is not None
            vals = measure(q + (vessel.origin - tumor.origin) * h, tf, h)
            a, b = (r / c, r) if rot == 0 else (r, r / c)
            for tol, val in zip([0.0, 0.5], vals):
                ref = truth(r, r, w, 0, tol) if w < 360 else 360.0
                axial = projected_reference(a, b, w, tol) if w < 360 else 360.0
                rows.append((tilt, rot, w, method, d, p, mm - 12, tol, ref, axial, val))
    return rows


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        rows = run((45, 0))
        print(len(rows), min(row[-1] for row in rows if row[2] == 360 and row[3] == "C"))
    else:
        with ProcessPoolExecutor(6) as pool, open("volume_control.csv", "x", newline="") as f:
            out = csv.writer(f)
            out.writerow(
                "tilt rot wedge method width phase center_offset_mm tol ref ref_axial angle".split()
            )
            for rows in pool.map(run, product([0, 30, 45], [0, 90])):
                out.writerows(rows)
