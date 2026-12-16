import csv, json, sys, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, nibabel as nib
from skimage.measure import find_contours
from patients import LABEL, geometry_flags
from geometry import hard, sample, measure

ROOT = Path("../..")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


marks = Path("lock.txt").read_text().splitlines()
assert (
    digest(ROOT / "protocol_v1.md")
    == marks[0].split()[1]
    == "22438da2b79e725757c4a2f6fab61effabed10547461351406283301db247547"
)
for m in marks[1:]:
    h, k = m.split()
    assert digest(Path("../pilot_pre_go") / k) == h
META = {x["case"]: x for x in json.loads(Path("development.json").read_text())}
assert len(META) == 40 and sum(x["new"] for x in META.values()) == 30
assert {k for k, x in META.items() if not x["new"]} == {
    "00029",
    "00118",
    "00330",
    "00428",
    "00537",
    "00541",
    "00574",
    "00587",
    "00619",
    "00622",
}


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def write(filename, rows):
    if not rows:
        return
    with open(filename, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def load(c):
    x = META[c]
    assert c.isdigit() and len(c) == 5
    folder = ROOT / "data" / ("CURVASPDAC_" + c)
    assert not folder.is_symlink()
    h, dy, dz = x["spacing"]
    aff = np.array(x["affine"])
    assert h == dy and h > 0 and dz > 0
    assert np.allclose(aff[:3, :3], np.diag([-h, -h, dz]), atol=0.0001, rtol=0), (c, aff)
    units = {x["unit"]}
    rec = []
    masks = []
    for k in ["annotation_vascular"] + [f"annotation_{r}" for r in range(1, 6)]:
        path = folder / (k + ".nii.gz")
        assert not path.is_symlink()
        sha = digest(path)
        if x["new"]:
            assert sha == x["masks"][k]
        obj = nib.load(path)
        unit = obj.header.get_xyzt_units()[0]
        units.add(unit)
        q, s = int(obj.header["qform_code"]), int(obj.header["sform_code"])
        assert (q or s) and tuple(x["shape"]) == obj.shape, (c, k, q, s)
        assert np.allclose(obj.affine, aff, atol=0.001, rtol=0) and np.allclose(
            obj.header.get_zooms(), x["spacing"], atol=0.0001, rtol=0
        )
        a = np.asarray(obj.dataobj)
        if a.dtype.kind not in "iu":
            assert np.isfinite(a).all() and np.array_equal(a, np.rint(a))
        assert a.min() == 0 and 0 < a.max() <= (1 if masks else 5)
        rec.append(
            dict(
                case=c,
                name=k,
                unit=unit,
                sha256=sha,
                qform=q,
                sform=s,
                dtype=str(a.dtype),
                maximum=a.max(),
            )
        )
        masks.append(a.astype(bool if masks else np.uint8, copy=False))
        del a
    assert units <= {"unknown", "mm"}
    return h, dz, masks[0], masks[1:], rec, "unknown" not in units


def usable(v):
    present = np.flatnonzero(v.any((0, 1))).tolist()
    if not present:
        return [], [], {}, []
    gaps = sorted(set(range(present[0], present[-1] + 1)) - set(present))
    issues = {}
    valid = []
    for z in present:
        sl = v[:, :, z]
        if sl[[0, -1]].any() or sl[:, [0, -1]].any():
            issues[z] = "edge"
        elif len(find_contours(sl, 0.5)) != 1:
            issues[z] = "multi_ring"
        elif not any((sl & v[:, :, j]).any() for j in (z - 1, z + 1) if 0 <= j < v.shape[2]):
            issues[z] = "isolated"
        else:
            valid.append(z)
    return present, gaps, issues, valid


def inspect(c):
    h, dz, raw, ts, headers, known = load(c)
    pair = []
    flags = []
    rows = []
    tumor_z = np.flatnonzero(np.logical_or.reduce([t.any((0, 1)) for t in ts]))
    slices = {}
    for z in tumor_z:
        plane = [t[:, :, z] for t in ts]
        votes = sum(t.astype(np.uint8) for t in plane)
        slices[z] = [hard(s) if s.any() else None for s in plane + [votes >= 3]]
    for tag, num in LABEL.items():
        v = raw == num
        present, gaps, issues, valid = usable(v)
        na = sum(j + 1 in valid for j in valid)
        reason = (
            "absent" if not present else "gap" if gaps else "no_adjacent" if not na else "ok"
        )
        pair.append(
            dict(
                case=c,
                vessel=tag,
                n_present=len(present),
                first=present[0] if present else "",
                last=present[-1] if present else "",
                gap_z=json.dumps(gaps),
                excluded=json.dumps(issues),
                n_gap=len(gaps),
                n_bad=len(issues),
                n_valid=len(valid),
                valid_z=json.dumps(valid),
                n_adjacent=na,
                status=reason,
            )
        )
        if reason != "ok":
            continue
        for z in valid:
            flags.append(dict(case=c, vessel=tag, z=z, **geometry_flags(raw, tag, z, valid)))
            if z in slices:
                p, issue = sample(hard(v[:, :, z]), h)
                assert not issue
            for r, tf in enumerate(slices.get(z, [None] * 6), 1):
                d0, d5 = measure(p, tf, h) if tf is not None else (0, 0)
                rows.append(dict(case=c, vessel=tag, mask=r, z=z, deg0=d0, deg05=d5))
    meta = dict(
        case=c,
        new=int(META[c]["new"]),
        known=int(known),
        ct_unit=META[c]["unit"],
        dx=h,
        dz=dz,
        shape=json.dumps(list(raw.shape)),
        valid_pairs=sum(x["status"] == "ok" for x in pair),
        gap=any(x["n_gap"] for x in pair),
        anomaly=any(x["n_bad"] or x["status"] != "ok" for x in pair),
        consensus=any(t[5] is not None for t in slices.values()),
    )
    print(c, meta["valid_pairs"], known, dz, flush=True)
    return [meta], headers, pair, flags, rows


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        for c in ["00619", "00003"]:
            a = inspect(c)
            print(a[0], len(a[-1]))
    else:
        with ProcessPoolExecutor(14) as pool:
            data = list(pool.map(inspect, sorted(META, key=lambda c: -META[c]["shape"][2])))
        for name, blocks in zip(
            ["cases", "headers", "vessels", "geometry_flags", "native_slices"], zip(*data)
        ):
            write(name + ".csv", [r for block in blocks for r in block])
