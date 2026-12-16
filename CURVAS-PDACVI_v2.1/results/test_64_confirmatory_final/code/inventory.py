from baseline import P, rd, save, kind
import pandas as pd

a = rd("native_joint")
e = rd("matched_phases").groupby(P)[["primary", "individual", "consensus"]].sum().reset_index()
source = rd("cases").drop(columns="consensus").merge(rd("vessels"), on="case", validate="1:m")
source["group"] = kind(source)
source = source.merge(e, on=P, how="left").merge(pd.DataFrame({"tol": [0.0, 0.5]}), how="cross")
keys = P + ["tol"]
ref = a[a["mask"] == 6][
    keys + ["Max", "length_mm", "Max_votes", "Adj_votes", "L2_votes", "L3_votes"]
].rename(columns={"Max": "consensus_max_deg", "length_mm": "consensus_length_mm"})
tags = (
    a[a["mask"] <= 5]
    .groupby(keys)
    .agg(critical_count=("critical", "sum"), lost=("native_loss", "sum"))
    .reset_index()
)
inventory = source.merge(ref, on=keys, how="left").merge(tags, on=keys, how="left")
assert (
    len(inventory) == 10 * len(rd("cases"))
    and inventory.Max_votes.notna().eq(inventory.status == "ok").all()
)
save(inventory, "case_vessel_inventory")
cases = rd("cases")
for tol, unit in [(0.0, "zero"), (0.5, "main")]:
    d = inventory[inventory.tol == tol]
    for v, g in d.groupby("vessel"):
        cases[unit + "_" + v + "_votes"] = cases.case.map(g.set_index("case").Max_votes)
    for k in ["A", "V"]:
        q = d[d.group == k]
        cases[unit + "_" + k + "_critical_n"] = cases.case.map(
            q.groupby("case").critical_count.sum(min_count=1)
        )
cases["primary_phase_pairs"] = cases.case.map(e.groupby("case").primary.sum())
save(cases, "case_inventory")
