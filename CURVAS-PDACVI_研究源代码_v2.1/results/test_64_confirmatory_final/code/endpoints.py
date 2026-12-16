from itertools import combinations
import numpy as np
import pandas as pd
from baseline import rd, save, P, I, R, cohorts, groups, grad

KEY = I + ["tol", "phase", "method"]


def calc(num, den, c):

    z = pd.DataFrame(
        dict(n=np.asarray(num, dtype=int), d=np.asarray(den, dtype=int), case=np.asarray(c))
    )
    ag = z.groupby("case")[["n", "d"]].sum()
    y = ag[ag.d > 0]
    return dict(
        events=int(ag.n.sum()),
        total=int(ag.d.sum()),
        patients=len(y),
        patients_event=int((y.n > 0).sum()),
        micro=y.n.sum() / y.d.sum() if len(y) else np.nan,
        mean=(y.n / y.d).mean() if len(y) else np.nan,
    )


def bootstrap(delta):
    if not len(delta):
        return (np.nan,) * 3
    rng = np.random.default_rng(20261213)
    x = np.asarray(delta) * 100
    q = np.quantile(x[rng.integers(0, len(x), (10000, len(x)))].mean(1), [0.025, 0.975])
    return x.mean(), *q


def wide(a, track):
    meta = KEY + ["group", "new", "known", "ref_Max", "Max_votes"]
    b = a[a[track]][meta + ["width"] + R].pivot(index=meta, columns="width", values=R)
    assert not b.isna().any().any()
    x = b.index.to_frame(index=False)
    for r in R:
        g = grad(b[r].to_numpy())
        for i, j in combinations(range(3), 2):
            x[r + str(i) + str(j)] = (g[:, i] != g[:, j]).astype(int)
        x[r] = x[[r + "01", r + "02", r + "12"]].sum(axis=1)
    return x


def cross(a, co):
    out = []
    contrast = []
    patients = []
    for track in ["primary", "individual", "consensus"]:
        x = wide(a, track)
        save(x, "cross_detail_" + track)
        for ix, ids in co:
            for (tol, m), t in x[x.case.isin(ids)].groupby(["tol", "method"]):
                for grp, g in groups(t):
                    meta = dict(**ix, tol=tol, group=grp, track=track, method=m)
                    count = g.groupby("case")[R].sum()
                    den = g.groupby("case").size() * 3
                    rates = count.div(den, axis=0)
                    for r in R:
                        out.append(
                            dict(
                                **meta,
                                rule=r,
                                n_1_25=g[r + "01"].sum(),
                                n_1_5=g[r + "02"].sum(),
                                n_25_5=g[r + "12"].sum(),
                                **calc(g[r], np.full(len(g), 3), g.case),
                            )
                        )
                    if track == "primary":
                        for c in rates.index:
                            patients.append(
                                dict(**meta, case=c, total=den.at[c], **count.loc[c].to_dict())
                            )
                        if m == "B":
                            for r in ["L2", "Max"]:
                                diff = rates[r] - rates.Adj
                                mean, lo, hi = bootstrap(diff)
                                contrast.append(
                                    dict(
                                        **meta,
                                        versus_Adj=r,
                                        patients=len(diff),
                                        delta_pp=mean,
                                        low=lo,
                                        high=hi,
                                        lower=(diff < 0).sum(),
                                        tied=(diff == 0).sum(),
                                        higher=(diff > 0).sum(),
                                    )
                                )
    save(out, "cross_spacing")
    save(contrast, "paired_bootstrap")
    save(patients, "patient_counts")


def add_native(a, n):
    d = n[n["mask"] <= 5].copy()
    for r in R:
        d["ref_" + r] = d[r]
    d["method"] = "native"
    d["width"] = 0.0
    d["phase"] = 0.0
    return pd.concat([d, a[a.primary]], ignore_index=True)


def losses(d, co):

    key = P + ["method", "width", "phase", "tol"]
    assert d.groupby(key).size().eq(5).all()
    for r in R:
        d["post_" + r] = d[r].gt(0).groupby([d[k] for k in key]).transform("sum")
    save(
        d[(d.ref_Max > 0) & (d[R] == 0).any(axis=1)][
            key
            + ["mask", "known", "new", "Max_votes", "ref_Max"]
            + R
            + ["post_" + r for r in R]
        ],
        "zero_events",
    )
    out = []
    for ix, ids in co:
        for (tol, m), t in d[d.case.isin(ids)].groupby(["tol", "method"]):
            for grp, g in groups(t):
                for w, z in (
                    [("all", g), *list(g.groupby("width"))]
                    if m != "native"
                    else [("native", g)]
                ):
                    pos = z.ref_Max.values > 0
                    votes = z.Max_votes.values
                    unique = z["mask"].values == 1
                    c = z.case.values
                    _, cid = np.unique(c, return_inverse=True)
                    bins = np.unique(c).size
                    for r in R:
                        lost = z[r].values == 0
                        after = z["post_" + r].values
                        for label, den, ev in [
                            ("positive", pos, lost),
                            ("high", pos & (votes >= 3), lost),
                            ("solo", pos & (votes == 1), lost),
                            ("majority_zero", unique & (votes >= 3), after == 0),
                            ("majority_below3", unique & (votes >= 3), after < 3),
                            ("single_pair_zero", unique & (votes == 1), after == 0),
                        ]:
                            num = den & ev
                            yy = np.bincount(cid[num], minlength=bins)
                            nn = np.bincount(cid[den], minlength=bins)
                            keep = nn > 0
                            out.append(
                                dict(
                                    **ix,
                                    tol=tol,
                                    group=grp,
                                    method=m,
                                    width=w,
                                    rule=r,
                                    metric=label,
                                    events=num.sum(),
                                    total=den.sum(),
                                    patients=keep.sum(),
                                    patients_event=(yy > 0).sum(),
                                    mean=(yy[keep] / nn[keep]).mean() if keep.any() else np.nan,
                                    micro=num.sum() / den.sum() if den.any() else np.nan,
                                )
                            )
    save(out, "contact_risk")


def audit(d, co):
    x = d[d.critical].copy()
    parts = []
    for rule in R:
        t = x[
            I
            + [
                "new",
                "known",
                "group",
                "tol",
                "method",
                "width",
                "phase",
                "ref_Max",
                "Max_votes",
            ]
        ].copy()
        t["rule"] = rule
        t["angle"] = x[rule]
        t["native_rule"] = x["ref_" + rule]
        for ref, field in [("max", "ref_Max"), ("same", "native_rule")]:
            t["change_" + ref] = (t.angle > 180).astype(int) - (t[field] > 180).astype(int)
        parts.append(t)
    a = pd.concat(parts, ignore_index=True)
    save(a, "critical_detail")
    save(a[(a.change_max != 0) | (a.change_same != 0)], "critical_events")
    out = []
    for ix, ids in co:
        for (tol, m, r), g in a[a.case.isin(ids)].groupby(["tol", "method", "rule"]):
            for grp, t in groups(g):
                for w, z in (
                    [("all", t), *t.groupby("width")] if m != "native" else [("native", t)]
                ):
                    for ref in ["max", "same"]:
                        y = z["change_" + ref]
                        ev = z[y != 0]
                        out.append(
                            dict(
                                **ix,
                                tol=tol,
                                method=m,
                                rule=r,
                                group=grp,
                                width=w,
                                ref=ref,
                                comparisons=len(z),
                                up=(y == 1).sum(),
                                down=(y == -1).sum(),
                                flip=(y != 0).sum(),
                                combinations=len(z.drop_duplicates(I)),
                                affected=len(ev.drop_duplicates(I)),
                                pairs=len(z.drop_duplicates(P)),
                                pairs_event=len(ev.drop_duplicates(P)),
                                patients=z.case.nunique(),
                                patients_event=ev.case.nunique(),
                            )
                        )
    save(out, "critical_summary")


def sources(a, co):

    t = a[a.individual].melt(
        id_vars=I + ["tol", "method", "width", "phase", "group"],
        value_vars=R,
        var_name="rule",
        value_name="angle",
    )
    t["g"] = grad(t.angle)
    axes = ["mask", "rule", "method", "width", "phase"]
    out = []
    individual = []
    for name, vary in [
        ("readers", ["mask"]),
        ("rules", ["rule"]),
        ("spatial", ["method", "width", "phase"]),
        ("interpolation", ["method"]),
        ("grid", ["width", "phase"]),
    ]:
        fixed = P + ["tol", "group"] + [c for c in axes if c not in vary]
        v = t.groupby(fixed + ["g"]).size().unstack(fill_value=0)
        n = v.sum(axis=1)
        den = n * (n - 1) // 2
        bad = den - (v * (v - 1) // 2).sum(axis=1)
        u = (
            pd.DataFrame(dict(total=den, events=bad))
            .groupby(level=["case", "tol", "group"])
            .sum()
            .reset_index()
        )
        individual.append(u.assign(source=name))
        for ix, ids in co:
            for tol, j in u[u.case.isin(ids)].groupby("tol"):
                for group, z in groups(j):
                    out.append(
                        dict(
                            **ix,
                            tol=tol,
                            group=group,
                            source=name,
                            **calc(z.events, z.total, z.case),
                        )
                    )
    save(out, "source_magnitude")
    save(pd.concat(individual), "source_patients")


if __name__ == "__main__":
    co = list(cohorts(rd("cases")))
    a = rd("simulated_joint")
    cross(a, co)
    print("paired endpoints", flush=True)
    d = add_native(a, rd("native_joint"))
    losses(d, co)
    audit(d, co)
    print("votes and critical", flush=True)
    sources(a, co)
    print("factor pairs", flush=True)
