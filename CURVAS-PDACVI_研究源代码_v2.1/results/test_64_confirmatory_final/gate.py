import numpy as np, pandas as pd, nibabel as nib
import json, hashlib
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from paths import META, INP, DEV, HERE, STAGE, DATA

names = ["", "PV", "SMV", "Aorta", "CA", "SMA"]
rules = {
    1: ["reversed_veins", "D12", "D13"],
    2: ["reversed_veins", "D12", "D23", "D25"],
    3: ["short_Ao", "D34", "D35", "D13", "D23"],
    4: ["reversed_arteries", "D34", "low_CA"],
    5: ["reversed_arteries", "D35", "D25"],
}
limits = {"D12": 45, "D13": 60, "D23": 70, "D25": 10, "D34": 25, "D35": 25}


def decide(x):
    b = {key: x[key] > threshold for key, threshold in limits.items()}
    b.update(
        short_Ao=x["H3"] < 40,
        reversed_veins=x["S1"] <= x["S2"],
        reversed_arteries=x["S5"] >= x["S4"],
        low_CA=x["S4"] - x["S3"] < -15,
    )
    return {i: [k for k in rules[i] if b[k]] for i in rules}


def one(c):
    path = DATA / ("CURVASPDAC_" + c) / "annotation_vascular.nii.gz"
    with path.open("rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
    assert h == hashes[c]
    v = nib.load(path)
    unit = v.header.get_xyzt_units()[0]
    assert unit in ["mm", "unknown"] and nib.aff2axcodes(v.affine) == ("L", "P", "S")
    a = np.asarray(v.dataobj)
    flat = a.ravel(order="K")
    ids = np.flatnonzero(flat)
    ijk = np.column_stack(
        np.unravel_index(ids, a.shape, order="F" if a.flags.f_contiguous else "C")
    )
    labels = flat[ids]
    z = nib.affines.apply_affine(v.affine, ijk)
    x = dict(case=c, unit=unit, extra=json.dumps(sorted(set(map(int, labels[labels > 5])))))
    pts = {i: z[labels == i] for i in rules}
    for i, p in pts.items():
        x["S" + str(i)] = p[:, 2].mean() if len(p) else np.nan
    x["H3"] = np.ptp(pts[3][:, 2]) + abs(v.affine[2, 2]) if len(pts[3]) else np.nan
    for k in limits:
        u, w = sorted((pts[int(k[1])], pts[int(k[2])]), key=len)
        x[k] = cKDTree(w).query(u)[0].min() if len(u) else np.nan
    x["CA_minus_SMA"] = x["S4"] - x["S5"]
    x["PV_minus_SMV"] = x["S1"] - x["S2"]
    return x


if __name__ == "__main__":
    hd = pd.read_csv(INP / "headers.csv", dtype={"case": str})
    hashes = hd[hd.name == "annotation_vascular"].set_index("case").sha256.to_dict()
    q = pd.read_csv(INP / "vessels.csv", dtype={"case": str}).set_index(["case", "vessel"])
    rows = []
    with ProcessPoolExecutor(9) as pool:
        data = list(pool.map(one, sorted(META)))
    for x in data:
        for i, hits in decide(x).items():
            status = q.loc[(x["case"], names[i]), "status"]
            ok = status == "ok"
            flag = len(hits) >= (3 if i == 3 else 2)
            rows.append(
                dict(
                    case=x["case"],
                    label=i,
                    vessel=names[i],
                    extra=x["extra"],
                    geometry=status,
                    criteria="|".join(rules[i]),
                    triggered="|".join(hits),
                    votes=len(hits),
                    flag=flag,
                    Primary=ok and not flag,
                    NoAnatGate=ok,
                    StrictCase=ok and x["extra"] == "[]",
                )
            )
    g = pd.DataFrame(rows)
    g.to_csv("../gate.csv", index=False)
    pd.DataFrame(data).to_csv("../metrics.csv", index=False)
    print(g[["Primary", "NoAnatGate", "StrictCase", "flag"]].sum())
    print(g[g.flag])
