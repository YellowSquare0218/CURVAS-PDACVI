import json
import numpy as np
import pandas as pd
import endpoints
from baseline import rd, save, grad, R, P, I, cohorts, groups


def classify(valid, positive):
    s = set(valid)
    p = set(positive)
    assert p <= s
    starts = {z for z in s if z - 1 not in s}
    ends = {z for z in s if z + 1 not in s}
    outer = {min(s), max(s)}
    internal = (starts | ends) - outer

    def band(b):
        return {z + j for z in b for j in (-1, 0, 1)}

    inside = s - band(outer | internal)
    return dict(
        n_inner=len(inside),
        near_end=bool(p & band(outer)),
        near_gap=bool(p & band(internal)),
        trunk=bool(inside) and p <= inside,
    )


def flag(n):
    v = rd("vessels")
    z = {(x.case, x.vessel): json.loads(x.valid_z) for x in v.itertuples() if x.status == "ok"}
    f = n[I + ["tol", "positive_z", "Max_votes", "Max", "high", "known", "new", "group"]].copy()
    aux = pd.DataFrame(
        [classify(z[x.case, x.vessel], json.loads(x.positive_z)) for x in f.itertuples()]
    )
    f = pd.concat([f, aux], axis=1)
    f["full_panel"] = f["mask"].le(5) & (f.trunk & f["mask"].le(5)).groupby(
        [f[k] for k in P + ["tol"]]
    ).transform("sum").eq(5)
    save(f, "native_location_audit")
    return f[I + ["tol", "trunk", "full_panel"]]


def cross_sensitivity(a, co):
    new = {}

    def collect(x, name):
        if name in ("cross_spacing", "paired_bootstrap", "patient_counts"):
            new[name] = pd.DataFrame(x)

    endpoints.save = collect
    try:
        endpoints.cross(a[a.trunk].copy(), co)
    finally:
        endpoints.save = save
    for name, x in new.items():
        data = pd.concat(
            [rd(name).assign(location="all_valid"), x.assign(location="trunk")],
            ignore_index=True,
        )
        save(data, "location_" + name)


def case_rate(num, den, inv, L):
    a = np.bincount(inv[num & den], minlength=L)
    b = np.bincount(inv[den], minlength=L)
    ok = b > 0
    return dict(
        events=int(a.sum()),
        total=int(b.sum()),
        patients=int(ok.sum()),
        patients_event=int((a > 0).sum()),
        mean=(a[ok] / b[ok]).mean() if ok.any() else np.nan,
        micro=a.sum() / b.sum() if b.sum() else np.nan,
    )


def risk_and_matrix(n, a, co):
    out = []
    mat = []
    n = n.copy()
    n["width"] = 0.0
    n["method"] = "native"
    n["phase"] = 0.0
    for r in R:
        n["ref_" + r] = n[r]
    for track, y in [("native", n[n["mask"] <= 5]), ("native_consensus", n[n["mask"] == 6])] + [
        (k, a[a[k]]) for k in ["primary", "individual", "consensus"]
    ]:
        t = y.copy()
        is_panel = "consensus" not in track
        if is_panel:
            keys = P + ["tol", "method", "phase", "width"]
            assert t.groupby(keys).size().eq(5).all()
            for r in R:
                t["after" + r] = t[r].gt(0).groupby([t[k] for k in keys]).transform("sum")
        for ix, ids in co:
            for (tol, m), b in t[t.case.isin(ids)].groupby(["tol", "method"]):
                for group, q in groups(b):
                    for w, g in (
                        [("native", q)] if m == "native" else [("all", q), *q.groupby("width")]
                    ):
                        cases, cid = np.unique(g.case, return_inverse=True)
                        L = len(cases)
                        votes = g.Max_votes.values
                        pos = g.ref_Max.values > 0
                        full = np.ones(len(g), bool)
                        original = grad(g.ref_Max.values)
                        for r in R:
                            meta = dict(
                                **ix,
                                tol=tol,
                                group=group,
                                track=track,
                                method=m,
                                width=w,
                                rule=r,
                            )
                            dest = grad(g[r].values)
                            for loc, eligible in [
                                ("all_valid", full),
                                ("trunk", g.trunk.values),
                            ]:
                                common = eligible & pos
                                for key, sub in [
                                    ("high", votes >= 3),
                                    ("solo", votes == 1),
                                    ("positive", full),
                                ]:
                                    if not is_panel and key == "solo":
                                        continue
                                    out.append(
                                        dict(
                                            **meta,
                                            location=loc,
                                            metric=key,
                                            **case_rate(dest == 0, common & sub, cid, L),
                                        )
                                    )
                                if is_panel:
                                    index = (g["mask"].values == 1) & (votes >= 3)
                                    if loc == "trunk":
                                        index &= g.full_panel.values
                                    for key, ev in [
                                        ("majority_zero", g["after" + r].values == 0),
                                        ("majority_below3", g["after" + r].values < 3),
                                    ]:
                                        out.append(
                                            dict(
                                                **meta,
                                                location=loc,
                                                metric=key,
                                                **case_rate(ev, index, cid, L),
                                            )
                                        )
                                    lone = (g["mask"].values == 1) & (votes == 1)
                                    if loc == "trunk":
                                        lone &= g.full_panel.values
                                    out.append(
                                        dict(
                                            **meta,
                                            location=loc,
                                            metric="single_pair_zero",
                                            **case_rate(
                                                g["after" + r].values == 0, lone, cid, L
                                            ),
                                        )
                                    )
                                for ref, src in [
                                    ("max", original),
                                    ("same", grad(g["ref_" + r].values)),
                                ]:
                                    counts = np.bincount(
                                        (src * 3 + dest)[eligible], minlength=9
                                    ).reshape(3, 3)
                                    item = dict(
                                        **meta,
                                        location=loc,
                                        reference=ref,
                                        comparisons=int(counts.sum()),
                                    )
                                    for i in range(3):
                                        total = int(counts[i].sum())
                                        item["origin" + str(i)] = total
                                        for j in range(3):
                                            name = f"g{i}{j}"
                                            item[name] = int(counts[i, j])
                                            item[name + "_row"] = (
                                                counts[i, j] / total if total else np.nan
                                            )
                                    for k, ev in [("down", dest < src), ("up", dest > src)]:
                                        result = case_rate(ev, eligible, cid, L)
                                        item.update(
                                            {
                                                k + "_" + key: value
                                                for key, value in result.items()
                                            }
                                        )
                                    mat.append(item)
    save(out, "location_risk")
    save(mat, "directional_transitions")

    check = pd.DataFrame(out).query('location=="all_valid" and track in ["primary","native"]')
    base = rd("contact_risk")
    keys = ["cohort", "units", "tol", "group", "method", "width", "rule", "metric"]
    check = check.copy()
    check["width"] = check.width.astype(str)
    agreed = base.merge(check, on=keys, suffixes=("", "_v2"), validate="1:1")
    assert len(agreed) == len(base)
    for field in ["events", "total", "patients", "patients_event", "mean", "micro"]:
        assert np.allclose(
            agreed[field], agreed[field + "_v2"], rtol=0, atol=1e-14, equal_nan=True
        ), field
    print("Combined location audit reconciled", len(base), "risk rows")


def main():
    n = rd("native_joint")
    a = rd("simulated_joint")
    co = list(cohorts(rd("cases")))
    f = flag(n)
    n = n.merge(f, on=I + ["tol"], validate="1:1")
    a = a.merge(f, on=I + ["tol"], validate="m:1")
    cross_sensitivity(a, co)
    risk_and_matrix(n, a, co)


if __name__ == "__main__":
    main()
