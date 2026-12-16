import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import to_rgb
import nibabel as nib, numpy as np, pandas as pd
from scipy.ndimage import binary_erosion
from paths import STAGE, HERE, DATA
from pathlib import Path

out = HERE / "qc_flagged_vessels"
out.mkdir(exist_ok=True)
cols = ["", "#2ABFFF", "#11E9B6", "#FF766A", "#FFD930", "#BA9AFF"]
q = pd.read_csv("../gate.csv", dtype={"case": str})
for r in q[q.flag].itertuples():
    d = DATA / ("CURVASPDAC_" + r.case)
    a = nib.load(d / "annotation_vascular.nii.gz")
    ct = nib.load(d / "image.nii.gz")
    assert a.shape == ct.shape and np.allclose(a.affine, ct.affine, atol=0.001, rtol=0)
    m = np.asarray(a.dataobj)
    coords = np.array(np.where((m > 0) & (m <= 5)))
    s = np.array(a.header.get_zooms())
    start = np.maximum(0, coords.min(1) - np.ceil(14 / s).astype(int))
    stop = np.minimum(m.shape, coords.max(1) + np.ceil(14 / s).astype(int) + 1)
    sl = tuple(map(slice, start, stop))
    m = m[sl]
    img = np.asarray(ct.dataobj[sl], float)
    k = (m == r.label).sum((0, 1)).argmax()
    fig, axs = plt.subplots(1, 2, figsize=(10, 6.2))
    fig.subplots_adjust(left=0.045, bottom=0.17, right=0.96, top=0.79, wspace=0.08)
    fig.text(
        0.05,
        0.925,
        f"{r.case}    /    {r.vessel}   ·   automated exclusion",
        fontsize=18,
        weight="bold",
        color="#163048",
    )
    fig.text(
        0.05,
        0.866,
        f"{r.votes} flags    /    " + r.triggered.replace("|", "     ·     "),
        fontsize=11,
    )
    for j, ax in enumerate(axs):
        proj = lambda x: x.max(axis=1).T[::-1] if j == 0 else x[:, :, k].T
        gray = np.clip(
            (proj(img) - (185 if not j else 65)) / (760 if not j else 450) + 0.5, 0, 1
        )
        rgb = np.repeat(gray[..., None], 3, axis=2)
        for i in [i for i in range(1, 6) if i != r.label] + [r.label]:
            b = proj(m == i)
            col = np.array(to_rgb(cols[i]))
            rgb[b] = 0.5 * rgb[b] + 0.5 * col
            rgb[b & ~binary_erosion(b)] = col
        ax.imshow(rgb, interpolation="nearest", aspect=s[2] / s[0] if not j else 1)
        ax.set_title(
            ["Coronal CT MIP", f"Axial CT    /    z = {k+start[2]}"][j],
            loc="left",
            weight="bold",
        )
        ax.axis("off")
        ax.text(0.03, 0.90, "R", color="white", transform=ax.transAxes, weight="bold")
    fig.legend(
        [Patch(color=c) for c in cols[1:]],
        ["1   PV", "2   SMV", "3   Aorta", "4   CA", "5   SMA"],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.082),
        frameon=False,
        ncol=5,
    )
    fig.text(
        0.05,
        0.04,
        "IDs follow source encoding. Axial slice selected by peak label area. R = patient right.",
        fontsize=9,
    )
    fig.savefig(out / f"{STAGE}_{r.case}_{r.vessel}.png", dpi=450)
    plt.close(fig)
