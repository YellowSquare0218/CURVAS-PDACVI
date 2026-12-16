import csv, sys, shutil
from pathlib import Path

base = Path(__file__).resolve().parent / sys.argv[1]
if sys.argv[1] == "test64":
    assert (base / "explicit_unblind_authorization.txt").exists()
src = base / "NoAnatGate"
gate = list(csv.DictReader((base / "gate.csv").open()))
for mode in ["StrictCase", "Primary"]:
    dest = base / mode
    dest.mkdir(exist_ok=True)
    if sys.argv[1] == "dev40":
        assert all(r[mode] == r["NoAnatGate"] for r in gate)
        (dest / "SHARED.txt").write_text(
            "Identical inclusion. See ../NoAnatGate/ and ../gate.csv\n"
        )
        continue
    eligible = {
        r["case"]
        for r in csv.DictReader((src / "input_gate.csv").open())
        if r["eligible" if mode == "StrictCase" else "eligible21"] == "1"
    }
    good = {(r["case"], r["vessel"]) for r in gate if r[mode] == "True"}
    for n in ["input_gate", "header_audit", "input_mask_qc", "input_vessel_qc"]:
        shutil.copyfile(src / (n + ".csv"), dest / (n + ".csv"))
    (dest / "stacks").mkdir(exist_ok=True)

    def project(n):
        with (
            (src / (n + ".csv")).open(newline="") as f,
            (dest / (n + ".csv")).open("w", newline="") as h,
        ):
            rd = csv.DictReader(f)
            wr = csv.DictWriter(h, fieldnames=rd.fieldnames)
            wr.writeheader()
            for r in rd:
                c = r["case"]
                if c not in eligible:
                    continue
                if n == "cases":
                    r["valid_pairs"] = sum(k[0] == c for k in good)
                    if int(r["valid_pairs"]) < 5:
                        r["anomaly"] = "True"
                if "vessel" in r and (c, r["vessel"]) not in good:
                    if n != "vessels":
                        continue
                    if r["status"] == "ok":
                        r["status"] = "anat_gate"
                wr.writerow(r)

    for n in ["cases", "vessels", "headers", "geometry_flags", "native_slices", "mask_extent"]:
        project(n)
    for c in sorted(eligible):
        for suffix in ["", "_qc"]:
            project("stacks/" + c + suffix)
