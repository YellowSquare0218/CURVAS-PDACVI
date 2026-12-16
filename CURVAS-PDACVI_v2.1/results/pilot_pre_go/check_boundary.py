import csv
from itertools import product
import numpy as np
from scipy.ndimage import map_coordinates
from geometry import calibrated, hard, loops, signed, measure, sample, EPS_MM
from contact import sdf, arc_points, distances, PHASES, target_coords
from phantoms import WEDGES
from refs import truth


def test_nodes():
    h = 0.7
    mask = np.zeros((20, 22), bool)
    mask[3:16, 3:17] = True
    assert np.allclose(sdf(mask, h)[2:4, 10], [h, -h])
    assert np.allclose(calibrated(mask, h)[2:4, 10], [h / 2, -h / 2])
    mask[6:11, 6:11] = False
    ij = np.indices(mask.shape).reshape(2, -1).T * h
    direct = signed(ij, loops(hard(mask), h))
    delta = np.max(np.abs(direct - calibrated(mask, h).ravel()))
    assert delta < 1e-10
    print("node_max_error_mm", delta, "edge before/after mm", h, h / 2)
    close = np.array([[2.5, 8.0], [2.5 + 1e-6, 8.0], [2.5 - 1e-6, 8.0], [7.0, 7.0]]) * h
    d = signed(close, loops(hard(mask), h))
    assert abs(d[0]) <= EPS_MM and d[1] < -EPS_MM and d[2] > EPS_MM and d[3] > 0
    print("edge,in,out,hole signed mm", d)


def controls():
    h = 0.7
    for r, ar, rot, si, sj in product(
        (2, 4, 6), (1.0, 1.5), (0, 30, 60), (0.0, 0.5), (0.0, 0.5)
    ):
        a, b = r * ar, float(r)
        i, j = np.mgrid[0:65, 0:65]
        u, v = (i - 32 + si) * h, (j - 32 + sj) * h
        theta = np.deg2rad(rot)
        x = u * np.cos(theta) + v * np.sin(theta)
        y = -u * np.sin(theta) + v * np.cos(theta)
        phi = np.arctan2(y, x)
        lim = 1 / np.hypot(np.cos(phi) / a, np.sin(phi) / b)
        vessel = (x / a) ** 2 + (y / b) ** 2 <= 1.0
        p, err = arc_points(sdf(vessel, h), h)
        q, issue = sample(hard(vessel), h)
        assert not err and not issue and np.allclose(p.T * h, q, atol=1e-10, rtol=0)
        for w in WEDGES:
            t = ~vessel & (np.hypot(x, y) <= lim + 6) & (np.abs(phi) < np.deg2rad(w / 2))
            raw = distances(p, sdf(t, h))
            node = distances(p, calibrated(t, h))
            fix = measure(q, hard(t), h)
            for col, tol in enumerate((0.0, 0.5)):
                yield (
                    r,
                    ar,
                    rot,
                    si,
                    sj,
                    w,
                    tol,
                    truth(a, b, w, 0.0, tol),
                    360 * np.mean(raw <= tol),
                    360 * np.mean(raw <= tol + EPS_MM),
                    360 * np.mean(node <= tol + EPS_MM),
                    fix[col],
                )


if __name__ == "__main__":
    test_nodes()
    with open("boundary_ablation.csv", "x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "radius ratio rot source_i source_j wedge tol ref old eps_only calibrated_bilinear fixed".split()
        )
        writer.writerows(controls())
    h = 0.7
    w = int(np.ceil(12 / h))
    xy = np.arange(-w, w + 1) * h
    m = np.hypot(*np.meshgrid(xy, xy)) <= 4.0
    with open("complement_ablation.csv", "x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "phase nodes max_field_sum_within_1p5mm max_bilinear_mm strict eps_only polygon_eps".split()
        )
        for k, shift in enumerate(PHASES):
            coords = target_coords(m.shape, (-w, -w), [h, h], shift, 1.0)
            for label, fn in [("old", sdf), ("calibrated", calibrated)]:
                vf, tf = (
                    map_coordinates(fn(x, h), coords, order=1, mode="nearest") for x in (m, ~m)
                )
                p, _ = arc_points(vf, 1.0)
                d = distances(p, tf)
                fixed = measure(p.T, tf, 1.0)[0]
                residual = np.max(np.abs((vf + tf)[np.abs(vf) <= 1.5]))
                assert residual < 1e-10 and fixed == 360
                writer.writerow(
                    [
                        k,
                        label,
                        residual,
                        np.max(abs(d)),
                        360 * np.mean(d <= 0),
                        360 * np.mean(d <= EPS_MM),
                        fixed,
                    ]
                )
