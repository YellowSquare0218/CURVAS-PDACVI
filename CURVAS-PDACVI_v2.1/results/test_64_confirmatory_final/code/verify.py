import numpy as np
import pandas as pd
import hashlib
from pathlib import Path
from PIL import Image
from baseline import rd, save, R, P, grad
from paths import STAGE, DEV, INP, META, REGISTERED
from reliability import estimate
from supplement import classify


def direct(x):
    n, k = x.shape
    a = grad(x)
    freq = np.bincount(a.ravel(), minlength=3)
    pe = ((freq / freq.sum()) ** 2).sum()
    po = np.mean([np.mean(a[:, i] == a[:, j]) for i in range(k) for j in range(i)])
    ranks = freq.cumsum() - 0.5 * freq
    s = ranks[a]

    diff = 2 * np.var(s, axis=1, ddof=1).mean()
    null = 2 * np.var(s.ravel(), ddof=1)
    msr = k * np.var(x.mean(1), ddof=1)
    msc = n * np.var(x.mean(0), ddof=1)
    mse = ((x - x.mean(1, keepdims=True) - x.mean(0) + x.mean()) ** 2).sum() / (
        (n - 1) * (k - 1)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return [
            (po - pe) / (1 - pe),
            1 - diff / null,
            (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n),
        ]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert classify([1, 2, 3, 4, 5, 8, 9, 10, 11, 12], [3, 10])["trunk"]
    assert not classify([1, 2, 3, 4, 5, 8, 9, 10, 11, 12], [3, 9])["trunk"]
    assert not classify([1, 2, 3, 4, 5], [2])["trunk"]
    assert not classify([0, 1, 2, 3], [])["trunk"]
    assert classify([0, 1, 2, 3, 4], [])["trunk"]
    n = rd("native_joint")
    f = rd("five_reader_reliability")
    assert len(META) == len(rd("cases")) and n.groupby(P + ["tol"]).size().eq(6).all()
    checked = 0
    for tol in (0.0, 0.5):
        for rule in R:
            x = n[(n.tol == tol) & (n["mask"] <= 5)].pivot(index=P, columns="mask", values=rule)
            ref = f[
                (f.tol == tol)
                & (f.cohort == STAGE)
                & (f.track == "native")
                & (f.units == "all")
                & (f.group == "all")
                & (f.rule == rule)
            ].iloc[0]
            assert np.allclose(
                direct(x.values),
                [ref.fleiss, ref.ordinal_alpha, ref.icc21],
                atol=1e-11,
                rtol=0,
                equal_nan=True,
            )
            checked += 3
    perfect = np.array([[0.0] * 5, [90.0] * 5, [200.0] * 5])
    result = estimate(perfect, np.arange(3))
    assert all(np.isclose(result[k], 1) for k in ["fleiss", "ordinal_alpha", "icc21"])
    deg = estimate(np.zeros((3, 5)), np.arange(3))
    assert all(np.isnan(deg[k]) for k in ["fleiss", "ordinal_alpha", "icc21"])
    d = rd("directional_transitions")
    mat = d[[f"g{i}{j}" for i in range(3) for j in range(3)]].to_numpy().reshape(-1, 3, 3)
    assert np.array_equal(mat.sum((1, 2)), d.comparisons)
    assert np.array_equal(np.tril(mat, -1).sum((1, 2)), d.down_events)
    assert np.array_equal(np.triu(mat, 1).sum((1, 2)), d.up_events)
    assert np.array_equal(mat.sum(2), d[["origin0", "origin1", "origin2"]])
    print("Independent coefficient checks", checked, "and all matrices", len(d))
    x = rd("location_risk")
    key = ["cohort", "units", "tol", "group", "track", "method", "width", "rule", "metric"]
    both = x.pivot(index=key, columns="location", values="total")
    assert (both.trunk <= both.all_valid).all()
    y = rd("cross_spacing")
    z = rd("location_cross_spacing").query('location=="all_valid"').drop(columns="location")
    pd.testing.assert_frame_equal(y, z, check_exact=False, rtol=1e-14, atol=1e-14)
    if DEV:
        results = []
        for p in sorted(Path(".").glob("*.csv")):
            original = INP / p.name
            if not original.is_file():
                continue
            a = sha(p)
            b = sha(original)
            results.append(
                dict(
                    file=p.name,
                    rows=len(p.read_bytes().splitlines()) - 1,
                    old=b,
                    new=a,
                    identical=a == b,
                )
            )
        save(results, "regression")
        assert len(results) >= 29 and all(r["identical"] for r in results), [
            r["file"] for r in results if not r["identical"]
        ]
        print("Byte-exact regression", len(results), "tables")
    else:
        audit = rd("header_audit")
        assert audit.valid.all() and len(audit) == len(REGISTERED) * 7
        assert len(rd("input_mask_qc")) == len(rd("input_vessel_qc")) == len(REGISTERED) * 5
        assert set(rd("cases").case) == set(META)
        masks = rd("short_masks")
        assert len(masks) == len(META) * 5 and (masks.short == masks.native_layers.le(2)).all()
        v = rd("vessels")
        assert not ((v.n_gap > 0) & (v.status == "ok")).any()
        q = rd("stack_qc")
        assert not ((~q.visible5) & q.ok5).any()
        print(
            "Technical screen",
            len(audit),
            "headers,",
            masks.short.sum(),
            "short,",
            sum(v.n_gap > 0),
            "gap pairs",
        )
    imgs = list(Path("figures").glob("*.png"))
    assert len(imgs) == 4
    for p in imgs:
        with Image.open(p) as img:
            assert abs(img.info["dpi"][0] - 450) < 0.1
            img.verify()
    print("Plots verified, n =", len(imgs))


if __name__ == "__main__":
    main()
