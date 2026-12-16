from pathlib import Path
import hashlib, pandas as pd, numpy as np


def read(p):
    return pd.read_csv(p, dtype={"case": str})


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


rows = []
for split, counts in [("dev40", [180, 180, 180]), ("val5", [22, 23, 14])]:
    folder = Path(split)
    g = read(folder / "gate.csv")
    metrics = read(folder / "metrics.csv")
    assert len(g) == len(metrics) * 5
    assert {x.case + "_" + x.vessel for x in g[g.flag].itertuples()} == (
        {"00139_SMA"} if split == "val5" else set()
    )
    for m, n in zip(["Primary", "NoAnatGate", "StrictCase"], counts):
        x = folder / ("NoAnatGate" if split == "dev40" else m)
        assert (x / "PASS").is_file()
        assert g[m].sum() == n
        native = read(x / "native_joint.csv")
        assert set(zip(native.case, native.vessel)) == set(
            zip(g.loc[g[m], "case"], g.loc[g[m], "vessel"])
        )
        for nm in [
            "location_cross_spacing",
            "location_risk",
            "location_paired_bootstrap",
            "directional_transitions",
            "five_reader_reliability",
        ]:
            t = read(x / (nm + ".csv"))
            assert set(t.tol) == {0.0, 0.5} and set(t.units) == {"known", "all"}
            if nm != "five_reader_reliability":
                assert set(t.location) == {"all_valid", "trunk"}
        flow = read(x / "sample_flow.csv")
        r = flow.query('cohort==@split and track=="primary" and units=="all"').iloc[0]
        rows.append(
            dict(
                split=split,
                mode=m,
                source=len(g),
                native=n,
                matched=r.retained_pairs,
                phases=r.retained_phases,
                patients=r.included,
            )
        )
        assert len(list((x / "figures").glob("*.png"))) == 4
        if split == "val5":
            assert not any(
                t in (x / "analysis.log").read_text() for t in ["Traceback", "Error:"]
            )
assert len(list(Path("qc_flagged_vessels").glob("*.png"))) == 1
ref = []
for base, old in [("dev40/NoAnatGate", "dev_40_supplement"), ("val5/StrictCase", "val_5")]:
    for file in sorted(Path("dev40/NoAnatGate").glob("*.csv")):
        if file.name == "regression.csv" and base.startswith("val5"):
            continue
        x = Path(base) / file.name
        y = Path("..") / old / file.name
        ref.append(dict(stage=base, file=x.name, new=sha(x), old=sha(y), same=sha(x) == sha(y)))
a = pd.DataFrame(ref)
a.to_csv("regression_check.csv", index=False)
print(a.groupby("stage").same.agg(["sum", "size"]))
print(a[~a.same].file.tolist())
assert a.same.all()
b = pd.DataFrame(rows)
b.to_csv("flow.csv", index=False)
print(b.to_string(index=False))
print("PASS")
