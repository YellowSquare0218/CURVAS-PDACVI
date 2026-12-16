import json
import numpy as np
import pandas as pd

PAIR = ["case", "vessel"]
ID = PAIR + ["mask"]
CFG = PAIR + ["method", "width", "phase"]
RULES = ["Max", "Adj", "L1", "L2", "L3"]
TAGS = ["all9", "unit7"]
OLD = "../pilot_diagnostics/"


def read(n):
    return pd.read_csv(n + ".csv", dtype={"case": str}, keep_default_na=False, na_values=[""])


def save(data, n):
    data.to_csv(n + ".csv", index=False, float_format="%.12g")


def phantom():
    p = read("phantom_detail")
    assert len(p) == 152880 and p[["old", "fixed", "ref", "ref_axial"]].notna().all().all()
    assert p.query('kind=="complement"').fixed.eq(360).all()
    p.loc[p.wedge == 0, "kind"] = "gap"
    keys = ["kind", "h", "step", "tilt", "thickness", "tol", "method"]
    for ref in ["ref", "ref_axial"]:
        for version in ["old", "fixed"]:
            delta = p[version] - p[ref]
            p[version + "_" + ref + "_bias"] = delta
            p[version + "_" + ref + "_MAE"] = abs(delta)
    p["count"] = 1
    agg = {
        n: "mean"
        for n in p.columns
        if "_ref_" in n or n in ["old", "fixed", "ref", "ref_axial"]
    }
    agg["count"] = "sum"
    for suffix, g in [
        ("summary", keys),
        ("strata", keys + ["radius", "ratio", "rot", "wedge", "gap"]),
    ]:
        save(p.groupby(g, dropna=False, as_index=False).agg(agg), "phantom_" + suffix)
    a = read("boundary_ablation")
    n = p.query('kind=="2D" and method=="native"')
    idx = ["radius", "ratio", "rot", "source_i", "source_j", "wedge", "tol"]
    for field in ["ref", "old", "fixed"]:
        assert np.allclose(
            a.set_index(idx)[field].sort_index(), n.set_index(idx)[field].sort_index()
        )
    out = []
    for tol, b in a.groupby("tol"):
        for variant in ["old", "eps_only", "calibrated_bilinear", "fixed"]:
            d = b[variant] - b.ref
            out.append(
                dict(tol=tol, variant=variant, n=len(b), bias=d.mean(), MAE=abs(d).mean())
            )
    save(pd.DataFrame(out), "boundary_summary")


def reduce_angle(indices, values, width):

    z = indices.astype(int)
    dense = np.zeros(z[-1] - z[0] + 1)
    dense[z - z[0]] = values
    pos = dense > 0
    edges = np.diff(np.r_[0, pos, 0].astype(int))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    runs = ends - starts
    k = int(runs.max(initial=0))
    info = dict(
        peak_z=z[values.argmax()] if k else np.nan,
        n_positive=int(pos.sum()),
        longest=k,
        length_mm=k * width,
        total_mm=pos.sum() * width,
        positive_z=json.dumps(z[values > 0].tolist()),
        runs=len(runs),
    )
    for name, need in zip(RULES, [1, 2] + [int(np.ceil(u / width - 1e-10)) for u in (1, 2, 3)]):
        info[name] = (
            np.lib.stride_tricks.sliding_window_view(dense, need).min(1).max()
            if len(dense) >= need
            else 0.0
        )
    assert (info["Adj"] > 0) == (k >= 2)
    return info


def aggregate(s):
    rows = []
    for key, g in s.sort_values("index").groupby(CFG + ["mask"], sort=False):
        rows.append(
            dict(
                **dict(zip(CFG + ["mask"], key)),
                **reduce_angle(g["index"].values, g.deg05.values, key[3]),
            )
        )
    a = pd.DataFrame(rows)
    assert a.groupby(CFG).size().eq(5).all()
    a["unit7"] = ~a.case.isin(["00118", "00622"])
    a["group"] = np.where(a.vessel.isin(["PV", "SMV"]), "vein", "artery")
    for r in RULES:
        a[r + "_votes"] = a[r].gt(0).groupby([a[c] for c in CFG]).transform("sum")
    a["lost"] = (a.Max > 0) & (a.Adj == 0)
    return a


def annotate(a, s, flags):
    vote = (
        s.assign(z_votes=s.deg05 > 0)
        .groupby(PAIR + ["index"], as_index=False)
        .z_votes.sum()
        .rename(columns={"index": "peak_z"})
    )
    cols = PAIR + ["peak_z"]
    aux = flags.rename(columns={"z": "peak_z"}).merge(vote, on=cols, validate="1:1")
    b = a.merge(aux, on=cols, how="left", validate="m:1")
    assert b.loc[b.Max > 0, "z_votes"].notna().all()
    return b


def cohort(d):
    yield TAGS[0], d
    yield TAGS[1], d[d.unit7]


def native(f, ref):
    flags = read("native_geometry")
    prior = []
    for (c, v), g in f.groupby(PAIR):
        assert c in [
            "00029",
            "00118",
            "00330",
            "00537",
            "00541",
            "00574",
            "00587",
            "00619",
            "00622",
        ]
        orig = (
            read(OLD + "cases/" + c + "_" + v)
            .query("method=='native' and mask<=5")
            .rename(columns={"z": "index"})
        )
        assert orig.issue.isna().all()
        prior.append(orig.assign(case=c, vessel=v, width=g.width.iloc[0], phase=0.0))
    prior = pd.concat(prior, ignore_index=True)
    assert set(map(tuple, prior[ID + ["index"]].values)) == set(
        map(tuple, f[ID + ["index"]].values)
    )
    old = annotate(aggregate(prior), prior, flags)
    chk = old.merge(ref, on=ID, validate="1:1", suffixes=("", "_ref"))
    assert (
        len(chk) == len(ref) == len(old) == 185
        and chk.lost.sum() == 11
        and (chk.Max > 0).sum() == 57
    )
    assert np.allclose(chk.Max, chk.ref_max) and np.allclose(chk.Adj, chk.ref_adj)
    new = annotate(aggregate(f), f, flags)
    joint = pd.concat(
        [old.assign(version="old"), new.assign(version="fixed")], ignore_index=True
    )
    save(joint, "native_all")
    save(joint[joint.Max > 0], "native_angle_length")
    link = old.merge(new, on=ID, validate="1:1", suffixes=("_old", "_fixed")).sort_values(ID)
    save(link[link.lost_old | link.lost_fixed], "event_followup")
    save(link[link.lost_old], "original_11_audit")
    out = []
    pairs = []
    dist = []
    for ver, j in joint.groupby("version"):
        for tag, a in cohort(j):
            for group, b in [
                ("all", a),
                ("artery", a[a.group == "artery"]),
                ("vein", a[a.group == "vein"]),
            ]:
                pos = b[b.Max > 0]
                for votes in ["any", "3plus", 1, 2, 3, 4, 5]:
                    g = (
                        pos
                        if votes == "any"
                        else (
                            pos[pos.Max_votes >= 3]
                            if votes == "3plus"
                            else pos[pos.Max_votes == votes]
                        )
                    )
                    q = g.drop_duplicates(PAIR)
                    for rule in RULES:
                        v = q[rule + "_votes"]
                        lost = g[rule] == 0
                        out.append(
                            dict(
                                version=ver,
                                cohort=tag,
                                group=group,
                                votes=votes,
                                rule=rule,
                                cases=g.case.nunique(),
                                positive=len(g),
                                lost=int(lost.sum()),
                                lost_rate=lost.mean(),
                                lost_at_same_z_3plus=(lost & (g.z_votes >= 3)).sum(),
                                pairs=len(q),
                                pairs_any_loss=(v < q.Max_votes).sum(),
                                pairs_zero=(v == 0).sum(),
                                pairs_majority_to_minority=((v < 3) & (q.Max_votes >= 3)).sum(),
                                patient_mean_loss=lost.groupby(g.case).mean().mean(),
                            )
                        )
                for label, g in [
                    ("all", pos),
                    ("1", pos[pos.Max_votes == 1]),
                    ("3plus", pos[pos.Max_votes >= 3]),
                ]:
                    dist.append(
                        dict(
                            version=ver,
                            cohort=tag,
                            group=group,
                            votes=label,
                            n=len(g),
                            single=(g.longest == 1).sum(),
                            **{
                                c + "_" + str(p): g[c].quantile(p / 100)
                                for c in ["Max", "length_mm", "width"]
                                for p in (25, 50, 75)
                            },
                        )
                    )
            for (case, v), g in a.groupby(PAIR):
                pairs.append(
                    dict(
                        version=ver,
                        cohort=tag,
                        case=case,
                        vessel=v,
                        group=g.group.iloc[0],
                        dz=g.width.iloc[0],
                        **{r: int((g[r] > 0).sum()) for r in RULES},
                        lost=int(g.lost.sum()),
                        lost_masks="|".join(map(str, g[g.lost]["mask"])),
                    )
                )
    save(pd.DataFrame(out), "native_loss_by_votes")
    save(pd.DataFrame(pairs), "native_pair_votes")
    save(pd.DataFrame(dist), "native_joint_summary")
    return new, old


def main():
    phantom()
    s = read("slice_angles")
    assert s.deg05.between(0, 360).all() and not s.duplicated(CFG + ["mask", "index"]).any()
    q = read("target_geometry")
    ref = read(OLD + "clinical_phase_detail").query(
        'common and track=="individual" and phase==0 and method=="B" and tol==0.5'
    )
    assert len(q) == 37 * 25 and q.n_valid.min() >= 1
    nat, old = native(s[s.method == "native"], ref)
    a = aggregate(s[s.method != "native"])
    assert len(a) == 37 * 24 * 5
    qc = q.merge(read(OLD + "vessel_qc")[PAIR + ["excluded"]], on=PAIR, validate="m:1")
    qc = qc[qc.method != "native"].copy()
    qc["evaluable"] = qc.n_consecutive > 0
    qc["clean"] = (
        qc.evaluable
        & (qc.excluded == "{}")
        & (qc.multi_or_invalid == "[]")
        & (qc.internal_gaps == 0)
    )
    for field in ["evaluable", "clean"]:
        qc[field + "_all6"] = qc.groupby(PAIR + ["phase"])[field].transform("all")
    save(qc, "paired_eligibility")
    a = a.merge(
        qc[CFG + ["source_dz", "evaluable", "clean", "evaluable_all6", "clean_all6"]],
        on=CFG,
        validate="m:1",
    )
    for n, label in [(nat, "native"), (old, "old")]:
        a = a.merge(
            n[ID + ["Max", "Max_votes"]].rename(
                columns={"Max": label, "Max_votes": label + "_votes"}
            ),
            on=ID,
            validate="m:1",
        )
    assert a.L1.eq(a.Max).all() and a.query("width==5").L3.eq(a.query("width==5").Max).all()
    save(a, "aggregation_detail")


if __name__ == "__main__":
    main()
