from concurrent.futures import ProcessPoolExecutor
import json
import pandas as pd
from paths import INP
from baseline import P, I, R, rd, save, reduce_angle

K = P + ["phase"]
KEY = I + ["method", "width", "phase"]


def reduce_case(c):
    a = pd.read_csv(str(INP / "stacks" / c) + ".csv", dtype={"case": str}).sort_values(
        KEY + ["z"]
    )
    incomplete = a.deg0.isna() | a.deg05.isna()
    if incomplete.any():
        a = a[~incomplete.groupby([a[k] for k in KEY]).transform("any")].reset_index(drop=True)
    assert not a.duplicated(KEY + ["z"]).any() and (a.deg0 <= a.deg05).all()
    rec = []
    for key, idx in a.groupby(KEY, sort=False).indices.items():
        z = a.z.values[idx]
        for t, col in [(0.0, "deg0"), (0.5, "deg05")]:
            info = reduce_angle(z, a[col].values[idx], key[-2])
            rec.append(
                (
                    *key,
                    t,
                    *(info[x] for x in R),
                    info["peak_z"],
                    info["length_mm"],
                    info["n_positive"],
                )
            )
    return pd.DataFrame(rec, columns=KEY + ["tol"] + R + ["peak_z", "length_mm", "n_positive"])


def eligibility(ids):
    q = pd.concat([rd(str(INP / "stacks" / c) + "_qc") for c in ids], ignore_index=True)
    q["visible5"] = q.empty_masks.map(lambda s: not bool(set(json.loads(s)) & set(range(1, 6))))
    q["visible6"] = q.empty_masks.map(lambda s: not bool(set(json.loads(s)) & {6, 7}))
    q["ok5"] = q.visible5 & (q.n_adjacent > 0)
    q["ok6"] = q.visible6 & (q.n_adjacent > 0)
    assert q.groupby(K).size().eq(9).all()
    e = q[q.method != "A"].groupby(K).ok5.all().rename("primary").to_frame()
    e["individual"] = q.groupby(K).ok5.all()
    e["consensus"] = q.groupby(K).ok6.all()
    return q, e.reset_index()


def process(ids, smoke=False):
    q, e = eligibility(ids)
    if smoke:
        a = reduce_case(ids[0])
    else:
        with ProcessPoolExecutor(8) as pool:
            a = pd.concat(pool.map(reduce_case, ids), ignore_index=True)
    nat = rd("native_joint")
    refs = I + ["tol"]
    cols = ["group", "dz", "known", "new", "Max_votes", "critical", "high", "solo"]
    a = a.merge(
        nat[refs + R + cols].rename(columns={r: "ref_" + r for r in R}), on=refs, validate="m:1"
    )
    a = a.merge(e, on=K, validate="m:1")
    a["primary"] &= (a["mask"] <= 5) & (a.method != "A")
    a["individual"] &= a["mask"] <= 5
    a["consensus"] &= a["mask"] == 6
    for k, n in [("primary", 10), ("individual", 15), ("consensus", 4)]:
        assert len(a[a[k]]) == e[k].sum() * n * 3 * 2, (k, len(a[a[k]]), e[k].sum())
    if smoke:
        print(a.shape, e.sum(numeric_only=True))
        return
    save(q, "stack_qc")
    save(e, "matched_phases")
    save(a, "simulated_joint")


if __name__ == "__main__":
    process(rd("cases").case.tolist())
