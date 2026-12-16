from pathlib import Path
import csv, json, sys

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
STAGE = Path.cwd().parent.name
MODE = Path.cwd().name
assert STAGE in ["dev40", "val5", "test64"]
if STAGE == "test64":
    assert (Path.cwd().parent / "explicit_unblind_authorization.txt").is_file()
DEV = STAGE == "dev40"
INP = ROOT / "results" / "dev_40" if DEV and MODE == "NoAnatGate" else Path(".")
DATA = ROOT / "data" if DEV else ROOT / "data" / STAGE
src = (
    ROOT / "results" / "dev_40" / "development.json"
    if DEV
    else Path.cwd().parent / "NoAnatGate" / "inputs.json"
)
REGISTERED = {r["case"]: r for r in json.loads(src.read_text())}
assert len(REGISTERED) == dict(dev40=40, val5=5, test64=64)[STAGE]
META = REGISTERED
if not DEV and "--headers" not in sys.argv:

    with open(Path.cwd().parent / "header_batch.csv", newline="") as f:
        batch = list(csv.DictReader(f))
    assert len(batch) == len(REGISTERED) and {r["case"] for r in batch} == set(REGISTERED)
    assert all(r["header_eligible"] in {"0", "1"} for r in batch)
    REGISTERED = {
        r["case"]: REGISTERED[r["case"]] for r in batch if r["header_eligible"] == "1"
    }
    with open(Path.cwd().parent / "NoAnatGate" / "input_gate.csv", newline="") as f:
        gate = list(csv.DictReader(f))
    assert len(gate) == len(REGISTERED) and {r["case"] for r in gate} == set(REGISTERED)
    col = "eligible" if MODE == "StrictCase" else "eligible21"
    META = {r["case"]: REGISTERED[r["case"]] for r in gate if r[col] == "1"}
    assert META
