from paths import DEV, INP, STAGE
import numpy as np
import pandas as pd
from summarize import reduce_angle

P = ["case", "vessel"]
I = P + ["mask"]
R = ["Max", "Adj", "L2", "L3"]


def rd(n):
    if str(n) in (
        "cases",
        "vessels",
        "geometry_flags",
        "native_slices",
        "headers",
        "mask_extent",
    ):
        n = INP / str(n)
    return pd.read_csv(
        str(n) + ".csv", dtype={"case": str}, keep_default_na=False, na_values=[""]
    )


def save(d, n):
    pd.DataFrame(d).to_csv(n + ".csv", index=False)


def kind(d):
    return np.where(d.vessel.isin(["PV", "SMV"]), "V", "A")


def cohorts(meta):
    for name, g in (
        [("new30", meta[meta.new == 1]), ("dev40", meta)] if DEV else [(STAGE, meta)]
    ):
        for unit, x in [("all", g), ("known", g[g.known == 1])]:
            yield dict(cohort=name, units=unit), x.case.tolist()


def groups(d):
    yield "all", d
    for k in "AV":
        yield k, d[d.group == k]


def grad(a):
    return (a > 0).astype(int) + (a > 180).astype(int)


def main():
    meta = rd("cases")
    v = rd("vessels")
    assert len(v) == 5 * len(meta) and len(rd("headers")) == 6 * len(meta)
    flags = rd("geometry_flags")
    sl = rd("native_slices").sort_values(I + ["z"])
    data = []
    for (c, t, r), g in sl.groupby(I):
        dz = meta.set_index("case").loc[c, "dz"]
        for tol, col in [(0.0, "deg0"), (0.5, "deg05")]:
            x = reduce_angle(g.z.values, g[col].values, dz)
            del x["L1"]
            data.append(dict(case=c, vessel=t, mask=r, tol=tol, **x))
    a = pd.DataFrame(data).merge(meta[["case", "new", "known", "dz"]], on="case")
    a["group"] = kind(a)
    votes = a[a["mask"] <= 5].copy()
    for r in R:
        votes[r + "_votes"] = votes[r].gt(0).astype(int)
    a = a.merge(
        votes.groupby(P + ["tol"])[[r + "_votes" for r in R]].sum().reset_index(),
        on=P + ["tol"],
    )
    z = sl[sl["mask"] <= 5].copy()
    z["deg0"] = z.deg0 > 0
    z["deg05"] = z.deg05 > 0
    vote = (
        z.groupby(P + ["z"])[["deg0", "deg05"]]
        .sum()
        .reset_index()
        .melt(id_vars=P + ["z"], value_name="same_z_votes")
    )
    vote["tol"] = vote.variable.map(dict(deg0=0.0, deg05=0.5))
    a = a.merge(
        vote.drop(columns="variable")
        .merge(flags, on=P + ["z"])
        .rename(columns={"z": "peak_z"}),
        on=P + ["peak_z", "tol"],
        how="left",
        validate="m:1",
    )
    a["critical"] = a.Max.between(150, 210)
    a["high"] = (a.Max > 0) & (a.Max_votes >= 3)
    a["solo"] = (a.Max > 0) & (a.Max_votes == 1)
    a["native_loss"] = (a.Max > 0) & (a.Adj == 0)
    save(a, "native_joint")
    save(a[(a["mask"] <= 5) & a.native_loss], "loss_audit")
    save(a[a["mask"] == 6], "joint_by_vessel")
    save(a[(a["mask"] <= 5) & a.critical], "native_critical")
    qc = []
    dist = []
    by = []
    for info, cs in cohorts(meta):
        g = meta[meta.case.isin(cs)]
        u = v[v.case.isin(cs)]
        qc.append(
            dict(
                **info,
                n=len(g),
                missing_units=(g.known == 0).sum(),
                valid_cases=(g.valid_pairs > 0).sum(),
                any_gap=g.gap.sum(),
                any_anomaly=g.anomaly.sum(),
                gap_pairs=(u.n_gap > 0).sum(),
                excluded_pairs=(u.status != "ok").sum(),
                valid_pairs=g.valid_pairs.sum(),
                bad_layer_cases=u[u.n_bad > 0].case.nunique(),
                dz_min=g.dz.min(),
                dz_q25=g.dz.quantile(0.25),
                dz_median=g.dz.median(),
                dz_q75=g.dz.quantile(0.75),
                dz_max=g.dz.max(),
            )
        )
        for dz, count in g.dz.round(4).value_counts().sort_index().items():
            dist.append(dict(**info, dz_mm=dz, n=count))
        for tol in (0.0, 0.5):
            b = a[a.case.isin(cs) & (a.tol == tol) & (a["mask"] <= 5)]
            for name, d in [*groups(b), *b.groupby("vessel")]:
                pos = d[d.Max > 0]
                cr = d[d.critical]
                by.append(
                    dict(
                        **info,
                        tol=tol,
                        group=name,
                        patients=d.case.nunique(),
                        pairs=len(d) // 5,
                        positive_patients=pos.case.nunique(),
                        positive_pairs=len(pos.drop_duplicates(P)),
                        majority_pairs=len(pos[pos.high].drop_duplicates(P)),
                        positive=len(pos),
                        n=len(d),
                        critical_patients=cr.case.nunique(),
                        critical_pairs=len(cr.drop_duplicates(P)),
                        critical=len(cr),
                    )
                )
    save(qc, "qc_summary")
    save(dist, "spacing_distribution")
    save(by, "vessel_distribution")
    print(pd.DataFrame(qc).to_string(index=False))
    print(pd.DataFrame(by).query('tol==0.5 and units=="all"').to_string(index=False))


if __name__ == "__main__":
    main()
