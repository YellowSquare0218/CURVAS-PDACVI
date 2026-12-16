import csv, json, hashlib, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import nibabel as nib
from scipy.ndimage import label, binary_dilation
from geometry import calibrated, hard, sample, measure

PREV = Path("../pilot_diagnostics")
ROOT = Path("../..")
IDS = ("00029", "00118", "00330", "00537", "00541", "00574", "00587", "00619", "00622")
LABEL = {"PV": 1, "SMV": 2, "Aorta": 3, "CA": 4, "SMA": 5}
DZ = (1.0, 2.5, 5.0)
PHASES = (0.0, 0.25, 0.5, 0.75)


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def load(cid):
    assert cid in IDS
    records = [x for x in read(PREV / "input_hashes.csv") if x["case"] == cid]
    assert len(records) == 6
    masks = {}
    shape = affine = None
    folder = ROOT / "data" / ("CURVASPDAC_" + cid)
    for x in records:
        k = x["mask"]
        assert k in ["annotation_vascular"] + [f"annotation_{r}" for r in range(1, 6)]
        file = folder / (k + ".nii.gz")
        assert not file.is_symlink() and not folder.is_symlink()
        with file.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == x["sha256"]
        img = nib.load(file)
        h, dy, dz = map(float, [x["dx"], x["dy"], x["dz"]])
        assert h == dy and np.allclose(img.header.get_zooms(), (h, h, dz))
        assert img.header.get_xyzt_units()[0] == x["unit"]
        if masks:
            assert img.shape == shape and np.allclose(img.affine, affine, atol=0.001, rtol=0)
        else:
            shape, affine = img.shape, img.affine
        arr = np.asarray(img.dataobj)
        assert (
            np.isfinite(arr).all()
            and arr.min() == 0
            and arr.max() == (5 if k.endswith("vascular") else 1)
        )
        if arr.dtype.kind == "f":
            assert np.array_equal(arr, np.rint(arr))
        masks[k] = arr.astype(np.uint8 if k.endswith("vascular") else bool, copy=False)
        del arr
    return (
        h,
        dz,
        masks.pop("annotation_vascular"),
        [masks[f"annotation_{j}"] for j in range(1, 6)],
    )


def slab_sdf(volume, h, dz):

    cap = 2 * dz + max(DZ) + h * 2
    planes = np.full(volume.shape, cap, dtype=float)
    for z, m in enumerate(volume):
        if m.any():
            planes[z] = np.clip(calibrated(m, h), -cap, cap)
    out = np.abs(planes)
    for delta in range(1, int(np.ceil(cap / dz + 0.5))):
        gap = (delta - 0.5) * dz
        if gap >= cap:
            break
        for a, b in [
            (slice(delta, None), slice(None, -delta)),
            (slice(None, -delta), slice(delta, None)),
        ]:
            lateral = np.where(volume[a] != volume[b], 0.0, np.abs(planes[b]))
            np.minimum(out[a], np.sqrt(lateral * lateral + gap * gap), out=out[a])
    return np.where(volume, -out, out)


def tent_integral(x):

    t = np.clip(x, -1.0, 1.0)
    return np.where(t <= 0, 0.5 * (t + 1) ** 2, 1 - 0.5 * (1 - t) ** 2)


class Volume:
    def __init__(self, m, h, dz):
        self.h, self.dz = h, dz
        xy = np.array(np.where(m.any(axis=2)))
        z = np.flatnonzero(m.any((0, 1)))
        assert len(z)
        self.origin = xy.min(1) - 2
        end = xy.max(1) + 3
        assert (self.origin >= 0).all() and (end <= m.shape[:2]).all()
        halo = int(np.ceil(max(DZ) / dz)) + 4
        self.support = ((z.min() - 1) * dz, (z.max() + 1) * dz)
        self.z0 = int(z.min()) - halo
        self.z1 = int(z.max()) + halo
        cut = m[self.origin[0] : end[0], self.origin[1] : end[1], z.min() : z.max() + 1]
        self.arr = np.pad(np.moveaxis(cut, 2, 0), ((halo, halo), (0, 0), (0, 0)))
        self.signed = slab_sdf(self.arr, h, dz)
        self.zs = (self.z0 + np.arange(len(self.arr))) * dz

    def evaluate(self, method, center, width):

        if method == "native":
            j = round(center / self.dz) - self.z0
            return hard(self.arr[j]) if 0 <= j < len(self.arr) and self.arr[j].any() else None
        if center + width / 2 <= self.support[0] or center - width / 2 >= self.support[1]:

            return None
        lo = (center - width / 2 - self.zs) / self.dz
        hi = (center + width / 2 - self.zs) / self.dz
        weights = (tent_integral(hi) - tent_integral(lo)) * self.dz / width
        assert np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-9) and weights.min() >= 0
        ix = np.where(weights > 1e-14)[0]
        if not self.arr[ix].any():
            return None
        x = self.arr if method == "B" else self.signed
        f = np.tensordot(weights[ix], x[ix], axes=(0, 0))
        if method == "B":
            f = hard(f >= 0.5 - 1e-12)
        return f if f.min() < 0 else None


def geometry_flags(raw, tag, z, valid):

    k = LABEL[tag]
    m = raw[:, :, z] == k
    adjacent = []
    rings = []
    for a in (z - 1, z, z + 1):
        if a < 0 or a >= raw.shape[2]:
            continue
        areas, count = label(raw[:, :, a] == k)
        if count > 1:
            rings.append(a)
        if a != z:
            adjacent.append(len(set(areas[m]) - {0}))
    nearby = set(np.unique(raw[:, :, z][binary_dilation(m, structure=np.ones((3, 3)))])) - {
        0,
        k,
    }
    return dict(
        endpoint=z in (min(valid), max(valid)),
        end_distance_slices=min(z - min(valid), max(valid) - z),
        adjacent_qc_exclusion=any(
            a not in valid and min(valid) <= a <= max(valid) for a in (z - 1, z + 1)
        ),
        multi_ring_near=json.dumps(rings),
        split_merge_proxy=any(n > 1 for n in adjacent),
        touching_labels="|".join(v for v, n in LABEL.items() if n in nearby),
    )


def run(cid, smoke=False):
    h, dz, raw, ts = load(cid)
    eligible = {
        r["vessel"]
        for r in read(PREV / "clinical_phase_detail.csv")
        if r["case"] == cid
        and r["common"] == "True"
        and r["track"] == "individual"
        and float(r["tol"]) == 0.5
    }
    qc = {x["vessel"]: x for x in read(PREV / "vessel_qc.csv") if x["case"] == cid}
    tumors = [Volume(t, h, dz) for t in ts]
    zmid = (raw.shape[2] - 1) * dz / 2
    configs = [("native", dz, 0.0)] + [
        (m, d, p) for m in ("B", "C") for d in DZ for p in PHASES
    ]
    for method, width, phase in configs[1:]:
        anchor = zmid + width * phase
        for r, t in enumerate(tumors, 1):
            lo, hi = (int(np.floor((p - anchor) / width)) for p in t.support)
            assert any(
                t.evaluate(method, anchor + width * j, width) is not None
                for j in range(lo - 1, hi + 3)
            ), (cid, r, method, width, phase)
    rows = []
    flags = []
    status = []
    for tag in sorted(eligible):
        if smoke and tag != "SMV":
            continue
        valid = json.loads(qc[tag]["valid_z"])
        assert not json.loads(qc[tag]["gap_z"])
        mask = raw == LABEL[tag]
        allowed = np.zeros(mask.shape[2], bool)
        allowed[valid] = True
        mask[:, :, ~allowed] = False
        vessel = Volume(mask, h, dz)
        for z in valid:
            flags.append(
                dict(
                    case=cid,
                    vessel=tag,
                    z=z,
                    whole_gap=False,
                    source_first=qc[tag]["first"],
                    source_last=qc[tag]["last"],
                    **geometry_flags(raw, tag, z, valid),
                )
            )
        for method, width, phase in configs:
            if method == "native":
                levels = [(z, z * dz) for z in valid]
            else:
                anchor = zmid + width * phase
                lo = int(np.floor((min(valid) * dz - dz - width - anchor) / width))
                hi = int(np.ceil((max(valid) * dz + dz + width - anchor) / width))
                levels = [(j, anchor + width * j) for j in range(lo, hi + 1)]
            measured = []
            skipped = []
            for j, mm in levels:
                vf = vessel.evaluate(method, mm, width)
                if vf is None:
                    continue
                p, reason = sample(vf, h)
                if reason:
                    skipped.append(j)
                    continue
                measured.append(j)
                for r, t in enumerate(tumors, 1):
                    tf = t.evaluate(method, mm, width)
                    deg = measure(p + (vessel.origin - t.origin) * h, tf, h)
                    rows.append(
                        (cid, tag, method, width, phase, j, mm, r, *deg, tf is not None)
                    )
            if method == "native":
                assert measured == valid
            status.append(
                dict(
                    case=cid,
                    vessel=tag,
                    source_dz=dz,
                    method=method,
                    width=width,
                    phase=phase,
                    n_valid=len(measured),
                    multi_or_invalid=json.dumps(skipped),
                    valid_indices=json.dumps(measured),
                    internal_gaps=(
                        len(set(range(min(measured), max(measured) + 1)) - set(measured))
                        if measured
                        else None
                    ),
                    n_consecutive=sum(j + 1 in measured for j in measured),
                )
            )
        print(cid, tag, "done", flush=True)
    return rows, flags, status


def write(path, rows):
    with Path(path).open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        rows, flags, status = run("00537", True)
        print(len(rows), len(flags), len(status), min(x["n_valid"] for x in status))
        print([r for r in rows if r[2] == "native" and r[5] == 149])
    else:
        with ProcessPoolExecutor(6) as pool:
            data = list(pool.map(run, IDS))
        write("native_geometry.csv", [row for _, records, _ in data for row in records])
        write("target_geometry.csv", [row for _, _, records in data for row in records])
        with Path("slice_angles.csv").open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                "case vessel method width phase index z_mm mask deg0 deg05 tumor_visible".split()
            )
            for rows, _, _ in data:
                w.writerows(rows)
