from pathlib import Path
from tempfile import TemporaryDirectory
import runpy, shutil
import pandas as pd
import tables as t

base = Path("test64")
p = base / "NoAnatGate"
hd = t.read(base, "header_audit")
batch = t.read(base, "header_batch")
passed = t.read(p, "input_gate")
assert (
    hd.groupby("case").valid.all().astype(int).to_dict()
    == batch.set_index("case").header_eligible.to_dict()
)
assert len(hd) == 448 and len(batch) == 64 and len(passed) == 63
assert set(passed.case) == set(batch.query("header_eligible==1").case)
bad = batch[batch.header_eligible == 0]
assert (
    bad.case.tolist() == ["01035"] and "non-axis-aligned affine" in bad.exclusion_reason.iloc[0]
)
assert set(bad.case).isdisjoint(t.read(base, "gate").case)
shutil.copyfile(base / "header_audit.csv", "header_audit.csv")
e = batch.merge(passed, on="case", how="left", validate="1:1")
for k in ("eligible", "eligible21"):
    e.loc[e.header_eligible == 0, k] = 0
    e[k] = e[k].astype(int)
e.loc[e.header_eligible == 0, "reason"] = e.exclusion_reason
t.write(e, "input_disposition")

with TemporaryDirectory(dir=".") as folder:
    tmp = Path(folder)
    q = tmp / "test64"
    s = q / "NoAnatGate"
    s.mkdir(parents=True)
    (tmp / "qc_flagged_vessels").symlink_to(Path("qc_flagged_vessels").resolve())
    for f in base.iterdir():
        if f != p:
            (q / f.name).symlink_to(f.resolve())
    for f in p.iterdir():
        if f.name not in ["header_audit.csv", "input_gate.csv"]:
            (s / f.name).symlink_to(f.resolve())
    (s / "header_audit.csv").symlink_to(Path("header_audit.csv").resolve())
    (s / "input_gate.csv").symlink_to(Path("input_disposition.csv").resolve())
    t.root = q
    runpy.run_path("check_outputs.py", run_name="__main__")
    t.export()
    t.root = base
flow = t.read(Path("."), "cohort_flow_test64").merge(batch, on="case", validate="1:1")

cols = list(flow.columns)
flow.loc[
    flow.header_eligible == 0,
    cols[cols.index("gap_pairs") : cols.index("Primary_native_pairs")],
] = pd.NA
flow.insert(1, "header_status", flow.exclusion_reason.fillna("pass"))
flow.insert(
    2,
    "technical_status_zh",
    flow.header_eligible.map({0: "技术性不可评估（非轴对齐仿射）", 1: "头质控通过"}),
)
t.write(flow, "cohort_flow_test64")
summary = t.read(Path("."), "cohort_flow_totals")
summary.insert(4, "header_exclusions", len(bad))
summary.insert(5, "header_pass", len(passed))
t.write(summary, "cohort_flow_totals")
print("Full registered flow including header exclusion verified.")
