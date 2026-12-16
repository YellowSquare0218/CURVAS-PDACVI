import csv, json, sys, time
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from patients import Volume, PHASES, DZ, tent_integral
from geometry import sample, measure, hard, loops
from native import read, load, LABEL, META

OUT = Path("stacks")


def padded_volume(m, h, dz):

    xy = np.array(np.where(m.any(axis=2)))
    if not xy.size:
        return None
    low = xy.min(1)
    high = xy.max(1) + 1
    cut = m[low[0] : high[0], low[1] : high[1]]
    v = Volume(np.pad(cut, ((2, 2), (2, 2), (0, 0))), h, dz)
    v.origin = low - 2
    return v


def evaluate(t, m, mm, w):
    if t is None:
        return None
    if m in ["B", "C"]:
        return t.evaluate(m, mm, w)
    if mm + w / 2 <= t.support[0] or mm - w / 2 >= t.support[1]:
        return None
    l = (mm - w / 2 - t.zs) / t.dz
    u = (mm + w / 2 - t.zs) / t.dz
    if m == "A":
        weights = np.maximum(0.0, np.minimum(u, 0.5) - np.maximum(l, -0.5)) * t.dz / w
        field = t.arr
    else:
        assert m == "D"
        weights = (tent_integral(u) - tent_integral(l)) * t.dz / w
        field = t.prob
    assert abs(weights.sum() - 1) < 1e-9
    ii = np.where(weights > 1e-14)[0]
    if not field[ii].any():
        return None
    f = np.tensordot(weights[ii], field[ii], axes=(0, 0)) >= 0.5 - 1e-12
    return hard(f) if f.any() else None


def soft_volume(votes, h, dz):

    nz = np.where(votes.any((0, 1)))[0]
    xy = np.array(np.where(votes.any(axis=2)))
    lo = xy.min(1)
    hi = xy.max(1) + 1
    halo = int(np.ceil(max(DZ) / dz)) + 4
    t = Volume.__new__(Volume)
    t.origin = lo - 2
    t.dz = dz
    t.support = ((nz.min() - 1) * dz, (nz.max() + 1) * dz)
    cut = votes[lo[0] : hi[0], lo[1] : hi[1], nz.min() : nz.max() + 1]
    t.prob = np.pad(np.moveaxis(cut, 2, 0), ((halo, halo), (2, 2), (2, 2))).astype(float) / 5.0
    t.zs = (nz.min() - halo + np.arange(len(t.prob))) * dz
    return t


def run(c, smoke=False):
    start = time.time()
    if not smoke and (OUT / (c + ".csv")).exists() and (OUT / (c + "_qc.csv")).exists():
        return c, "cached"
    h, dz, raw, ts, _, _ = load(c)
    valid = {
        r["vessel"]: json.loads(r["valid_z"])
        for r in read("vessels.csv")
        if r["case"] == c and r["status"] == "ok"
    }
    if smoke:
        valid = {k: v for k, v in valid.items() if k == "SMA"}
    votes = sum(t.astype(np.uint8) for t in ts)
    ts.append(votes >= 3)
    tumors = [padded_volume(t, h, dz) for t in ts] + [soft_volume(votes, h, dz)]
    del votes, ts
    vessels = {}
    for tag, zs in valid.items():
        binary = raw == LABEL[tag]
        allow = np.zeros(raw.shape[-1], bool)
        allow[zs] = True
        binary[:, :, ~allow] = False
        vessels[tag] = padded_volume(binary, h, dz)
    mid = (raw.shape[-1] - 1) * dz / 2
    del raw
    rows = []
    qc = []
    for w in DZ:
        for phase in PHASES:
            anchor = mid + phase * w
            for m in "ABC":
                cache = {}
                masks = range(1, 8 if m == "B" else 7)

                def tumor(r, j):
                    key = (r, j)
                    if key not in cache:
                        cache[key] = evaluate(
                            tumors[r - 1], "D" if r == 7 else m, anchor + j * w, w
                        )
                    return cache[key]

                empty = []
                for r in masks:
                    t = tumors[r - 1]
                    if t is None:
                        empty.append(r)
                        continue
                    lo, hi = [int(np.floor((p - anchor) / w)) for p in t.support]
                    if not any(tumor(r, j) is not None for j in range(lo - 1, hi + 3)):
                        empty.append(r)
                for tag, vessel in vessels.items():
                    zs = valid[tag]
                    lo = int(np.floor((min(zs) * dz - dz - w - anchor) / w))
                    hi = int(np.ceil((max(zs) * dz + dz + w - anchor) / w))
                    ok = []
                    bad = []
                    failed = set(empty)
                    for j in range(lo, hi + 1):
                        vf = evaluate(vessel, m, anchor + w * j, w)
                        if vf is None:
                            continue
                        p, issue = sample(vf, h)
                        if issue:
                            bad.append(j)
                            continue
                        ok.append(j)
                        for r in masks:
                            tf = tumor(r, j)
                            if tf is None:
                                d0, d5 = 0.0, 0.0
                            else:
                                q = p + (vessel.origin - tumors[r - 1].origin) * h
                                try:
                                    d0, d5 = measure(q, tf, h)
                                except AssertionError:

                                    if loops(tf, h):
                                        raise
                                    print(
                                        "No polygon",
                                        c,
                                        tag,
                                        m,
                                        w,
                                        phase,
                                        j,
                                        r,
                                        tf.min(),
                                        (tf < 0).sum(),
                                        flush=True,
                                    )
                                    failed.add(r)
                                    d0 = d5 = float("nan")
                            rows.append(
                                (
                                    c,
                                    tag,
                                    "D" if r == 7 else m,
                                    w,
                                    phase,
                                    j,
                                    6 if r == 7 else r,
                                    d0,
                                    d5,
                                )
                            )
                    qc.append(
                        (
                            c,
                            tag,
                            m,
                            w,
                            phase,
                            len(ok),
                            sum(j + 1 in ok for j in ok),
                            json.dumps(bad),
                            json.dumps(sorted(failed)),
                        )
                    )
    if smoke:
        assert len(qc) == 36 and all(0 <= x[-2] <= x[-1] <= 360 for x in rows)
        print(len(rows), len(qc))
        old = {
            (
                x["method"],
                float(x["width"]),
                float(x["phase"]),
                int(x["index"]),
                int(x["mask"]),
            ): (
                float(x["deg0"]),
                float(x["deg05"]),
            )
            for x in read("../pilot_pre_go/slice_angles.csv")
            if x["case"] == c and x["method"] != "native" and x["vessel"] == "SMA"
        }
        for _, _, m, w, p, j, r, d0, d5 in rows:
            if m in "BC" and r <= 5:
                assert old.pop((m, w, p, j, r)) == (d0, d5)
        assert not old
        return c, "passed"
    for suffix, cols, data in [
        ("", "case vessel method width phase z mask deg0 deg05", rows),
        ("_qc", "case vessel method width phase n_valid n_adjacent invalid_z empty_masks", qc),
    ]:
        dest = OUT / (c + suffix + ".csv")
        with dest.with_suffix(".part").open("w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(cols.split())
            wr.writerows(data)
        dest.with_suffix(".part").replace(dest)
    return c, len(rows), round(time.time() - start, 2)


if __name__ == "__main__":
    if "--smoke" in sys.argv:
        print(run("00619", True))
    else:
        assert Path("qc_summary.csv").exists()
        OUT.mkdir(exist_ok=True)
        with ProcessPoolExecutor(14) as ex:
            jobs = [ex.submit(run, c) for c in sorted(META, key=lambda c: -META[c]["shape"][2])]
            for job in as_completed(jobs):
                print(job.result(), flush=True)
