from baseline import rd, save, P, I, R, cohorts, groups, grad
import pandas as pd
import numpy as np
from endpoints import calc


def main():
    meta = rd("cases")
    q = rd("matched_phases")
    a = rd("simulated_joint")
    n = rd("native_joint")
    flow = []
    joint = []
    out = []
    events = []
    for info, ids in cohorts(meta):
        sel = q[q.case.isin(ids)]
        for name in ["primary", "individual", "consensus"]:
            use = sel[sel[name]]
            flow.append(
                dict(
                    **info,
                    track=name,
                    source_patients=len(ids),
                    included=use.case.nunique(),
                    excluded="|".join(sorted(set(ids) - set(use.case))),
                    eligible_pairs=len(sel.drop_duplicates(P)),
                    retained_pairs=len(use.drop_duplicates(P)),
                    eligible_phases=len(sel),
                    retained_phases=len(use),
                )
            )
        for tol, g in n[n.case.isin(ids)].groupby("tol"):
            for name, k in [
                ("individual", g[g["mask"] <= 5]),
                ("consensus", g[g["mask"] == 6]),
            ]:
                for grp, y in groups(k):
                    z = y[y.Max > 0]
                    joint.append(
                        dict(
                            **info,
                            tol=tol,
                            track=name,
                            group=grp,
                            n=len(y),
                            positive=len(z),
                            patients=z.case.nunique(),
                            **{
                                col + str(q): z[col].quantile(q / 100)
                                for col in ["Max", "length_mm"]
                                for q in [25, 50, 75]
                            },
                        )
                    )
    for name in ["individual", "consensus"]:
        x = a[a[name]]
        for info, ids in cohorts(meta):
            for (tol, m), y in x[x.case.isin(ids)].groupby(["tol", "method"]):
                for grp, g in groups(y):
                    for r in R:
                        conf = g.critical
                        delta = (g[r] > 180).astype(int) - (g.ref_Max > 180).astype(int)
                        high = (g.ref_Max > 0) & (g.Max_votes >= 3)
                        solo = (g.ref_Max > 0) & (g.Max_votes == 1)
                        for label, b, ev in [
                            ("high", high, g[r] == 0),
                            ("solo", solo, g[r] == 0),
                            ("cross180", conf, delta != 0),
                            (
                                "discord_native_max",
                                np.ones(len(g), bool),
                                grad(g[r]) != grad(g.ref_Max),
                            ),
                        ]:

                            if label == "solo" and name == "consensus":
                                continue
                            out.append(
                                dict(
                                    **info,
                                    tol=tol,
                                    group=grp,
                                    track=name,
                                    rule=r,
                                    method=m,
                                    metric=label,
                                    **calc(ev[b], np.ones(int(b.sum())), g.case[b]),
                                )
                            )
        z = x[x.critical].copy()
        for r in R:
            seen = z[
                I + ["new", "known", "tol", "group", "method", "phase", "width", "ref_Max"]
            ].copy()
            seen["track"] = name
            seen["rule"] = r
            seen["angle"] = z[r]
            seen["change"] = (z[r] > 180).astype(int) - (z.ref_Max > 180).astype(int)
            events.append(seen)
    save(out, "method_comparisons")
    save(pd.concat(events), "method_critical_detail")
    save(flow, "sample_flow")
    save(joint, "joint_summary")


if __name__ == "__main__":
    main()
