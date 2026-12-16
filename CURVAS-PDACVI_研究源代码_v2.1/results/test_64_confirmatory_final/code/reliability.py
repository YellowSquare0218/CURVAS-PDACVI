from functools import lru_cache
import numpy as np
from baseline import rd, save, R, cohorts, groups, grad


@lru_cache(maxsize=80)
def weights(n):
    if n < 2:
        return np.ones((1, n))
    x = np.random.default_rng(20261213).integers(n, size=(10000, n))
    counts = np.bincount((x + np.arange(10000)[:, None] * n).ravel(), minlength=10000 * n)
    return np.vstack([np.ones(n), counts.reshape(10000, n)])


def coefficients(x, case):
    assert x.shape[1] == 5 and np.isfinite(x).all()
    g = grad(x)
    h = np.column_stack([(g == i).sum(1) for i in range(3)]).astype(float)
    feats = np.column_stack(
        [
            np.ones(len(x)),
            h,
            h[:, 0] * h[:, 1],
            h[:, 0] * h[:, 2],
            h[:, 1] * h[:, 2],
            x,
            x.sum(1) ** 2,
            (x**2).sum(1),
        ]
    )
    ids, inv = np.unique(case, return_inverse=True)
    stats = np.zeros((len(ids), feats.shape[1]))
    np.add.at(stats, inv, feats)
    t = weights(len(ids)) @ stats
    n, a, b, c, ab, ac, bc = t[:, :7].T
    rater = t[:, 7:12]
    rr = t[:, 12]
    ss = t[:, 13]
    with np.errstate(divide="ignore", invalid="ignore"):
        po = 1 - (ab + ac + bc) / (10 * n)
        pe = (a * a + b * b + c * c) / (5 * n) ** 2
        kappa = (po - pe) / (1 - pe)

        w01 = (a + b) ** 2
        w02 = (a + 2 * b + c) ** 2
        w12 = (b + c) ** 2
        alpha = 1 - (5 * n - 1) * (w01 * ab + w02 * ac + w12 * bc) / (
            4 * (w01 * a * b + w02 * a * c + w12 * b * c)
        )
        correction = rater.sum(1) ** 2 / (5 * n)
        rows = rr / 5 - correction
        cols = (rater**2).sum(1) / n - correction
        mr = rows / (n - 1)
        mc = cols / 4
        me = (ss - correction - rows - cols) / (4 * (n - 1))
        denom = mr + 4 * me + 5 * (mc - me) / n
        icc = (mr - me) / denom
        icc[(n < 2) | (np.abs(denom) < 1e-12)] = np.nan
    return {"fleiss": kappa, "ordinal_alpha": alpha, "icc21": icc, "observed": po}


def estimate(x, c):
    result = dict(patients=len(np.unique(c)), objects=len(x), ratings=5 * len(x))
    values = coefficients(x, c)
    result["observed"] = values.pop("observed")[0]
    for name, u in values.items():
        vals = u[1:][np.isfinite(u[1:])]
        result[name] = u[0] if np.isfinite(u[0]) else np.nan
        result[name + "_valid"] = len(vals)
        result[name + "_lo"], result[name + "_hi"] = (
            np.percentile(vals, [2.5, 97.5])
            if len(vals) and np.isfinite(u[0])
            else (np.nan, np.nan)
        )
    return result


def main():
    a = rd("simulated_joint")
    n = rd("native_joint")
    rows = []
    for track, y in [
        ("native", n[n["mask"] <= 5].assign(method="native", width=0.0, phase=0.0)),
        ("primary", a[a.primary]),
        ("individual", a[a.individual]),
    ]:
        keys = ["case", "vessel", "group", "tol", "method", "width", "phase"]
        z = y.pivot(index=keys, columns="mask", values=R)
        assert not z.isna().any().any()
        b = z.index.to_frame(index=False)
        for ix, ids in cohorts(rd("cases")):
            for (tol, m, w), part in b[b.case.isin(ids)].groupby(["tol", "method", "width"]):
                for group, g in groups(part):
                    for r in R:
                        x = z[r].to_numpy()[g.index]
                        rows.append(
                            dict(
                                **ix,
                                tol=tol,
                                group=group,
                                track=track,
                                method=m,
                                width=w,
                                rule=r,
                                **estimate(x, g.case.values),
                            )
                        )
    save(rows, "five_reader_reliability")


if __name__ == "__main__":
    main()
