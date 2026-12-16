import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import nibabel as nib
from native import write, read, digest, usable, LABEL
from simulate import padded_volume, evaluate
from paths import META, DATA, INP


def probe():
    m = np.zeros((16, 16, 9), bool)
    m[3:11, 3:11, 1:4] = True
    m[3:11, 3:11, 5:8] = True
    _, gap, _, usable_z = usable(m)
    assert gap == [4] and usable_z == [1, 2, 3, 5, 6, 7]
    for k in [1, 2]:
        s = np.zeros_like(m)
        s[4:10, 4:10, 3 : 3 + k] = True
        v = padded_volume(s, 1.0, 1.0)
        assert sum(s.any((0, 1))) == k
        assert all(evaluate(v, "B", 4 + j * 5, 5) is None for j in [-1, 0, 1])
        assert evaluate(v, "B", 3.0, 1.0) is not None
    print("Synthetic checks passed: internal gap and one- or two-slice loss", flush=True)


def screen(c):

    reasons, masks, vessels = [], [], []
    allowed = True
    for k in META[c]["masks"]:
        path = DATA / ("CURVASPDAC_" + c) / (k + ".nii.gz")
        a = np.asarray(nib.load(path).dataobj)
        vascular = k == "annotation_vascular"
        valid = a.dtype.kind in "iu" or (np.isfinite(a).all() and np.array_equal(a, np.rint(a)))
        lo, hi = a.min(), a.max()
        if not (valid and lo == 0 and 0 < hi <= (5 if vascular else 1)):
            reasons.append(f"{k}: min={lo},max={hi},integer={bool(valid)}")
        allowed &= bool(
            valid
            and lo == 0
            and ((vascular and ((a >= 1) & (a <= 5)).any()) or (not vascular and hi == 1))
        )
        if vascular:
            for vessel, code in LABEL.items():
                z = np.flatnonzero((a == code).any((0, 1))).tolist()
                gaps = sorted(set(range(z[0], z[-1] + 1)) - set(z)) if z else []
                vessels.append(
                    dict(
                        case=c,
                        vessel=vessel,
                        n_present=len(z),
                        n_gap=len(gaps),
                        gap_z=json.dumps(gaps),
                    )
                )
        else:
            n = int((a == 1).any((0, 1)).sum())
            masks.append(dict(case=c, mask=k, native_layers=n, short=int(n in (1, 2))))
    return (
        dict(
            case=c,
            eligible=int(not reasons),
            eligible21=int(allowed),
            reason=" | ".join(reasons),
        ),
        masks,
        vessels,
    )


def header_check():
    rows = []
    excluded = {}
    for c, x in META.items():
        for name in ["image", "annotation_vascular"] + [f"annotation_{r}" for r in range(1, 6)]:
            p = DATA / ("CURVASPDAC_" + c) / (name + ".nii.gz")
            assert not p.is_symlink() and c.isdigit()
            im = nib.load(p)
            h = im.header
            aff = im.affine
            q, s = int(h["qform_code"]), int(h["sform_code"])
            unit = h.get_xyzt_units()[0]
            orientation = "".join(nib.aff2axcodes(aff))
            zoom = h.get_zooms()
            ok = bool(
                (q or s)
                and len(zoom) == 3
                and list(im.shape) == x["shape"]
                and unit in ("mm", "unknown")
                and min(zoom) > 0
                and zoom[0] == zoom[1]
                and np.allclose(zoom, x["spacing"], atol=0.0001, rtol=0)
                and np.allclose(x["affine"], aff, atol=0.001, rtol=0)
                and np.allclose(
                    aff[:3, :3], np.diag(np.array(zoom) * [-1, -1, 1]), atol=0.0001, rtol=0
                )
            )
            if not ok:
                reason = "header QC exclusion"
                if len(zoom) == 3 and not np.allclose(
                    aff[:3, :3], np.diag(np.array(zoom) * [-1, -1, 1]), atol=0.0001, rtol=0
                ):
                    reason += " (non-axis-aligned affine)"
                excluded.setdefault(c, set()).add(reason)
            sha = digest(p)
            assert sha == (x["ct_sha256"] if name == "image" else x["masks"][name])
            rows.append(
                dict(
                    case=c,
                    file=name,
                    shape=json.dumps(list(im.shape)),
                    dx=zoom[0],
                    dy=zoom[1],
                    dz=zoom[2],
                    unit=unit,
                    q=q,
                    s=s,
                    q_s_agree=(
                        bool(np.allclose(im.get_qform(), im.get_sform(), atol=0.001, rtol=0))
                        if s and q
                        else ""
                    ),
                    orientation=orientation,
                    valid=ok,
                    sha256=sha,
                )
            )

    batch = {c: " | ".join(sorted(excluded.get(c, ()))) for c in META}
    write(
        "../header_audit.csv",
        [
            dict(
                r, header_eligible=int(not batch[r["case"]]), exclusion_reason=batch[r["case"]]
            )
            for r in rows
        ],
    )
    write(
        "../header_batch.csv",
        [
            dict(case=c, header_eligible=int(not reason), exclusion_reason=reason)
            for c, reason in batch.items()
        ],
    )
    passed = [r for r in rows if not batch[r["case"]]]
    jobs = sorted(c for c, reason in batch.items() if not reason)
    assert jobs and len(passed) == len(jobs) * 7 and all(r["valid"] for r in passed)
    write("header_audit.csv", passed)
    print("Valid header and file checks", len(passed), "excluded", excluded)
    with ProcessPoolExecutor(8) as pool:
        data = list(pool.map(screen, jobs))
    write("input_gate.csv", [r[0] for r in data])
    write("input_mask_qc.csv", [m for r in data for m in r[1]])
    write("input_vessel_qc.csv", [v for r in data for v in r[2]])
    print(
        "Cases passing original label checks",
        sum(r[0]["eligible"] for r in data),
        "/",
        len(data),
    )


def detected():
    d = read(INP / "mask_extent.csv")
    counts = []
    for r in d:
        n = int(r["n_slices"])
        counts.append(dict(case=r["case"], mask=r["mask"], native_layers=n, short=int(n <= 2)))
    write("short_masks.csv", counts)
    print("Native masks of 1 or 2 layers", sum(r["short"] for r in counts))


if __name__ == "__main__":
    probe()
    if "--headers" in sys.argv:
        header_check()
    else:
        detected()
