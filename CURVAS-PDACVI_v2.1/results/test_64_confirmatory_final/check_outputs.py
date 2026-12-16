from tables import *
from PIL import Image
from numpy.testing import assert_allclose
from itertools import combinations


def check(mode):
    p = root / mode
    assert (p / "PASS").exists()
    assert "Traceback" not in (p / "analysis.log").read_text()
    cases = read(p, "cases")
    n = read(p, "native_joint")
    v = read(p, "vessels")
    z = read(p, "native_location_audit")
    a = read(p, "simulated_joint")
    assert len(v) == len(cases) * 5
    assert not n.duplicated(["case", "vessel", "mask", "tol"]).any()
    assert len(n) == 12 * v.status.eq("ok").sum()
    assert set(n.tol) == {0.0, 0.5} and set(a.tol) == {0.0, 0.5}
    assert not a.duplicated(["case", "vessel", "mask", "tol", "phase", "width", "method"]).any()
    x = a[(a.method == "B") & a.primary].copy()
    k = ["case", "vessel", "mask", "tol"]
    x = x.merge(z[k + ["trunk"]], on=k, validate="m:1")
    assert x["mask"].between(1, 5).all()
    assert set(x.width) == {1.0, 2.5, 5.0}
    for val in [n, x]:
        assert val[rules].notna().all().all()
        assert val[rules].ge(0).all().all() and val[rules].le(360).all().all()
        assert (
            val.Max.ge(val.Adj).all() and val.Max.ge(val.L2).all() and val.L2.ge(val.L3).all()
        )
    assert (x.loc[x.width == 1, "L2"] == x.loc[x.width == 1, "Adj"]).all()
    assert (x.loc[x.width >= 2.5, "L2"] == x.loc[x.width >= 2.5, "Max"]).all()
    assert (x.loc[x.width == 5, "L3"] == x.loc[x.width == 5, "Max"]).all()
    ci = read(p, "location_paired_bootstrap")
    cross = read(p, "location_cross_spacing")
    risk = read(p, "location_risk")
    mat = read(p, "directional_transitions")
    src = read(p, "source_magnitude")
    crit = read(p, "critical_summary")
    for df in (ci, cross, risk, mat, src, crit, read(p, "five_reader_reliability")):
        assert (
            set(df.cohort) == {stage}
            and set(df.units) == {"all", "known"}
            and set(df.tol) == {0, 0.5}
        )
    checks = []
    for tol in [0.5, 0.0]:
        for units in ["all", "known"]:
            y = x[(x.tol == tol) & ((x.known == 1) | (units == "all"))]
            for loc in ["all_valid", "trunk"]:
                t = y if loc == "all_valid" else y[y.trunk]
                key = dict(
                    units=units, tol=tol, location=loc, method="B", track="primary", group="all"
                )
                w = t.pivot(
                    index=["case", "vessel", "mask", "phase"], values=rules, columns="width"
                )
                assert not w.isna().any().any()
                rates = {}
                for rule in rules:
                    g = np.searchsorted([0, 180], w[rule].to_numpy(), side="left")
                    diff = np.stack(
                        [g[:, i] != g[:, j] for i, j in combinations(range(3), 2)], axis=1
                    )
                    d = pd.Series(diff.sum(axis=1) / 3, index=w.index).groupby(level=0).mean()
                    r = once(cross, **key, rule=rule)
                    assert r.events == diff.sum() and r.total == diff.size
                    assert_allclose(d.mean(), r["mean"], atol=1e-13, rtol=0)
                    rates[rule] = d.to_numpy()
                for rule in ["L2", "Max"]:
                    r = once(ci, **key, versus_Adj=rule)
                    delta = (rates[rule] - rates["Adj"]) * 100
                    idx = np.random.default_rng(20261213).integers(
                        len(delta), size=(10000, len(delta))
                    )
                    sample = np.mean(delta[idx], axis=1)
                    calc = [delta.mean(), *np.percentile(sample, [2.5, 97.5])]
                    assert_allclose(calc, [r.delta_pp, r.low, r.high], rtol=0, atol=1e-11)
                    checks.append(
                        dict(
                            mode=mode,
                            units=units,
                            tol=tol,
                            location=loc,
                            rule=rule,
                            n=len(delta),
                            delta_pp=calc[0],
                            lo=calc[1],
                            hi=calc[2],
                        )
                    )
                for width in [1.0, 2.5, 5.0]:
                    for tag, sel in [("high", t.Max_votes >= 3), ("solo", t.Max_votes == 1)]:
                        rr = t[(t.width == width) & (t.ref_Max > 0) & sel]
                        for rule in rules:
                            r = once(risk, **key, width=str(width), metric=tag, rule=rule)
                            lost = rr[rule] == 0
                            assert (
                                lost.sum() == r.events
                                and len(lost) == r.total
                                and rr.case.nunique() == r.patients
                            )
                            assert_allclose(
                                lost.groupby(rr.case).mean().mean(),
                                r["mean"],
                                equal_nan=True,
                                atol=1e-12,
                            )
    b = x[x.tol == 0.5]
    for group in ["A", "V"]:
        q = b[b.group == group]
        for refname, col in [("max", "ref_Max"), ("same", "ref_Adj")]:
            r = once(
                mat,
                group=group,
                method="B",
                track="primary",
                tol=0.5,
                units="all",
                rule="Adj",
                width="all",
                reference=refname,
                location="all_valid",
            )
            orig = np.searchsorted([0, 180], q[col].to_numpy())
            new = np.searchsorted([0, 180], q.Adj.to_numpy())
            calc = np.histogram2d(orig, new, bins=[[-0.5, 0.5, 1.5, 2.5]] * 2)[0]
            assert np.array_equal(
                calc, np.array([[r[f"g{i}{j}"] for j in range(3)] for i in range(3)])
            )
            m = q[q.ref_Max.between(150, 210)]
            if len(m):
                r = once(
                    crit,
                    group=group,
                    method="B",
                    tol=0.5,
                    units="all",
                    rule="Adj",
                    width="all",
                    ref=refname,
                )
                down = (m[col] > 180) & (m.Adj <= 180)
                up = (m[col] <= 180) & (m.Adj > 180)
                assert (r.down, r.up, r.comparisons, r.patients_event) == (
                    down.sum(),
                    up.sum(),
                    len(m),
                    m[up | down].case.nunique(),
                )
    plots = list((p / "figures").glob("*.png"))
    assert len(plots) == 4
    for f in plots:
        with Image.open(f) as pic:
            assert all(abs(d - 450) < 0.1 for d in pic.info["dpi"])
            pic.verify()
    print(
        "Verified",
        mode,
        len(cases),
        "eligible cases,",
        len(checks),
        "patient paired contrasts plus rates, directions, critical counts and figures",
    )
    return checks


if __name__ == "__main__":
    checks = [x for mode in modes for x in check(mode)]
    write(pd.DataFrame(checks), "ci_reconciliation")
    g = read(root, "gate")
    flags = {f"{stage}_{r.case}_{r.vessel}.png" for r in g[g.flag].itertuples()}
    assert flags == {
        p.name
        for p in (root.parent / "qc_flagged_vessels").glob("*.png")
        if p.name.startswith(stage + "_")
    }
    assert (g.Primary <= g.NoAnatGate).all() and (g.StrictCase <= g.NoAnatGate).all()
    print("Verified flag plots and subsets", len(flags))
    if not fixture:
        dev_ids = set(read(Path("../dev_40"), "cases").case)
        valid_ids = set(read(Path("../val_5"), "input_gate").case)
        test_ids = set(read(root / "NoAnatGate", "input_gate").case)
        assert not test_ids.intersection(dev_ids | valid_ids)
        assert len(test_ids) == 64
        print("No ID overlap across splits")
        m = read(Path("."), "input_integrity")
        assert len(m) == 448 and m.groupby("case").role.nunique().eq(7).all()
        a = read(root / "NoAnatGate", "header_audit")
        compare = a.merge(
            m, left_on=["case", "file"], right_on=["case", "role"], validate="1:1"
        )
        assert len(compare) == 448 and (compare.sha256_x == compare.sha256_y).all()
        print("All 448 inputs reconciled with server hash manifest")
    print("PASS")
