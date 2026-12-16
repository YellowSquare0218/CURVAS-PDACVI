from concurrent.futures import ProcessPoolExecutor
from itertools import product
import csv, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from contact import PHASES, target_coords, arc_points, project, angles, distances, sdf
from geometry import hard, calibrated, sample, measure
from refs import truth, projected_reference

WEDGES = (30, 90, 150, 170, 175, 180, 185, 190, 210, 270)
COLS = "kind radius ratio rot source_i source_j tilt thickness h step wedge gap phase method tol ref ref_axial old fixed".split()


def grid(field, mask, coords, method, step, old):
    if coords is None:
        return field if old else hard(mask)
    if old:
        return project(mask, field, coords, method, step)
    if method == "C":
        return map_coordinates(field, coords, order=1, mode="nearest")
    return hard(
        map_coordinates(mask, coords, output=float, order=int(method == "B"), mode="nearest")
        >= 0.5
    )


def compare(meta, v, tasks, origin):
    h, step = meta[-2:]
    ov = sdf(v, h)
    nv = calibrated(v, h)
    cfg = [(-1, "native", None)]
    for k, shift in enumerate(PHASES):
        xy = target_coords(v.shape, origin, [h, h], shift, step)
        cfg.extend((k, m, xy) for m in "ABC")
    vessel = []
    for k, m, xy in cfg:
        scale = h if k < 0 else step
        op, reason = arc_points(grid(ov, v, xy, m, step, True), scale)
        np_, issue = sample(grid(nv, v, xy, m, step, False), scale)
        assert not reason and not issue
        vessel.append((k, m, xy, scale, op, np_))
    rows = []
    for angle, gap, t, ref in tasks:
        ot = sdf(t, h)
        nt = calibrated(t, h)
        for k, m, xy, scale, op, np_ in vessel:
            old_t = grid(ot, t, xy, m, step, True)
            new_t = grid(nt, t, xy, m, step, False)
            assert old_t is not None and new_t.min() < 0
            old = angles(distances(op, old_t))[[0, 2]]
            new = measure(np_, new_t, scale)
            for i, tol in enumerate((0.0, 0.5)):
                rows.append((*meta, angle, gap, k, m, tol, *ref[i], old[i], new[i]))
    return rows


def run(spec):
    kind, r, ratio, rot, si, sj, tilt, thick, h, step = spec
    tasks = []
    if kind == "2D":
        a, b = r * ratio, float(r)
        ox, oy = -32 + si, -32 + sj
        i, j = np.mgrid[0:65, 0:65]
        u, v = (i + ox) * h, (j + oy) * h
        theta = np.deg2rad(rot)
        x = u * np.cos(theta) + v * np.sin(theta)
        y = -u * np.sin(theta) + v * np.cos(theta)
        phi = np.arctan2(y, x)
        rad = np.hypot(x, y)
        lim = 1 / np.hypot(np.cos(phi) / a, np.sin(phi) / b)
        vessel = (x / a) ** 2 + (y / b) ** 2 <= 1.0
        for ang, gap in [(w, 0.0) for w in WEDGES] + [(0, g) for g in (0.25, 0.5, 1.0, 2.0)]:
            t = (
                (~vessel & (rad <= lim + 6) & (np.abs(phi) < np.deg2rad(ang / 2)))
                if ang
                else ((x >= a + gap) & (x <= a + gap + 6) & (np.abs(y) <= b + 2))
            )
            refs = [(truth(a, b, ang, gap, d),) * 2 for d in (0.0, 0.5)]
            tasks.append((ang, gap, t, refs))
        return compare(spec, vessel, tasks, (ox, oy))
    if kind == "complement":
        w = int(np.ceil(12 / h))
        ij = np.arange(-w, w + 1) * h
        vessel = np.hypot(*np.meshgrid(ij, ij)) <= r
        return compare(spec, vessel, [(360, 0.0, ~vessel, [(360.0, 360.0)] * 2)], (-w, -w))
    c, s = np.cos(np.deg2rad(tilt)), np.sin(np.deg2rad(tilt))
    w = int(np.ceil(((r + 6 + s * thick / 2) / c + 3) / h))
    coord = (np.arange(2 * w + 1) - w) * h
    u, v = np.meshgrid(coord, coord, indexing="ij")
    nz = 65 if tilt else 1
    z = ((np.arange(nz) + 0.5) / nz - 0.5) * thick
    x = u[None, :, :] * c - z[:, None, None] * s
    y = v[None, :, :]
    rad = np.hypot(x, y)
    phi = np.abs(np.arctan2(y, x) if rot == 0 else np.arctan2(-x, y))
    disk = rad <= r
    vessel = disk.sum(0) > nz // 2
    a, b = (r / c, r) if rot == 0 else (r, r / c)
    for ang in WEDGES:
        t = ((~disk) & (rad <= r + 6) & (phi < np.deg2rad(ang / 2))).sum(0) > nz // 2
        refs = [
            (truth(r, r, ang, 0.0, d), projected_reference(a, b, ang, d)) for d in (0.0, 0.5)
        ]
        tasks.append((ang, 0.0, t, refs))
    return compare(spec, vessel, tasks, (-w, -w))


if __name__ == "__main__":
    specs = [
        ("2D", r, ar, rot, i, j, 0, None, 0.7, 1.0)
        for r, ar, rot, i, j in product(
            (2, 4, 6), (1.0, 1.5), (0, 30, 60), (0.0, 0.5), (0.0, 0.5)
        )
    ]
    specs += [
        ("slab", r, 1.0, ori, 0.0, 0.0, tilt, th, 0.7, 1.0)
        for r, ori, tilt, th in product((2, 4, 6), (0, 90), (0, 30, 45), (1.0, 2.5, 5.0))
    ]
    specs += [("fine", 4, 1.0, 0, 0.0, 0.0, 0, 0.1, 0.1, 0.1)]
    specs += [
        ("complement", 4, 1.0, 0, 0.0, 0.0, 0, None, h, step)
        for h, step in ((0.7, 1.0), (0.1, 0.1))
    ]
    if "--smoke" in sys.argv:
        a = run(specs[-2])
        assert all(x[-1] == 360 for x in a)
        print("C 360", np.mean([x[-2] for x in a if x[-6] == "C" and x[-5] == 0]), "-> 360")
        for spec in [specs[0], specs[72], specs[125]]:
            rows = run(spec)
            print(spec, len(rows), rows[0])
    else:
        with (
            Path("phantom_detail.csv").open("x", newline="") as f,
            ProcessPoolExecutor(10) as pool,
        ):
            writer = csv.writer(f)
            writer.writerow(COLS)
            for i, rows in enumerate(pool.map(run, specs)):
                writer.writerows(rows)
                if i % 16 == 0:
                    print(i, len(specs), flush=True)
