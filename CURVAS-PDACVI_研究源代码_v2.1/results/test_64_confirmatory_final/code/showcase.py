import hashlib, gzip, zlib
import nibabel as nib
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from paths import META, DATA, DEV
from baseline import rd, save
from plotstyle import grey, grid, finish, title

colors = ["#0083ac", "#ba3b6b", "#ad6900", "#1a8156", "#8652ae"]
onct = ["#47deff", "#ff6e9d", "#ffca4a", "#7bff92", "#d69aff"]


def main():
    meta = META
    angles = rd("native_slices")
    agg = rd("native_joint")
    if DEV:
        sel = [
            ("00619", "SMA", 103, 3),
            ("00449", "SMA", 103, 2),
            ("00594", "CA", 66, 4),
            ("00055", "SMA", 108, 3),
        ]
    else:
        d = agg[(agg.tol == 0.5) & (agg["mask"] <= 5)].copy()
        d["priority"] = np.select(
            [
                d.high & d.native_loss & (d.group == "A"),
                d.critical & (d.group == "A"),
                d.native_loss,
                d.critical,
                d.Max > 0,
            ],
            [0, 1, 2, 3, 4],
            default=5,
        )
        sel = []
        for q in (
            d.sort_values(["priority", "case", "vessel", "mask"])
            .drop_duplicates("case")
            .head(4)
            .itertuples()
        ):
            s = angles[(angles.case == q.case) & (angles.vessel == q.vessel)]
            z = int(q.peak_z) if q.Max > 0 else int(s.z.iloc[len(s) // 2])
            sel.append((q.case, q.vessel, z, q.mask))
    f = plt.figure(figsize=(12.4, 11.8))
    layout = f.add_gridspec(
        4,
        3,
        width_ratios=[1, 1, 2.35],
        wspace=0.24,
        hspace=0.33,
        top=0.837,
        bottom=0.081,
        left=0.054,
        right=0.978,
    )
    title(
        f,
        "Native CT  |  What changes with two-slice support?",
        "CT at the highlighted slice, overlaid contours and native contact profiles    /    0.5 mm tolerance",
    )
    handles = [
        Line2D([], [], color=c, lw=2, label="Reader " + str(i + 1))
        for i, c in enumerate(colors)
    ]
    handles.append(Line2D([], [], color="black", lw=2, label="Vessel (white on CT)"))
    f.legend(
        handles=handles, ncols=6, loc="upper left", bbox_to_anchor=(0.045, 0.919), fontsize=9
    )
    records = []
    for i, (c, v, z, focus) in enumerate(sel):
        base = DATA / ("CURVASPDAC_" + c)
        path = base / "image.nii.gz"
        data = path.read_bytes()
        assert zlib.crc32(data) == meta[c]["ct_crc32"]
        with gzip.open(path) as stream:
            assert hashlib.sha256(stream.read(352)).hexdigest() == meta[c]["ct_header_hash"]
        ct = nib.load(path)
        assert "".join(nib.aff2axcodes(ct.affine)) == "LPS"
        h, _, dz = map(float, ct.header.get_zooms())
        raw = np.array(ct.dataobj[:, :, z], dtype=float)
        assert np.isfinite(raw).all()

        def plane(name):
            x = nib.load(base / (name + ".nii.gz"))
            assert x.shape == ct.shape and np.allclose(x.affine, ct.affine, atol=0.001, rtol=0)
            return np.asarray(x.dataobj[:, :, z])

        vessel = plane("annotation_vascular") == dict(SMA=5, CA=4, PV=1, SMV=2, Aorta=3)[v]
        center = np.rint(np.argwhere(vessel).mean(axis=0)).astype(int)
        r = min(round(33 / h), int(center.min()), int((np.array(raw.shape) - 1 - center).min()))
        crop = tuple(slice(k - r, k + r + 1) for k in center)
        masks = [plane("annotation_" + str(k))[crop].T for k in range(1, 6)]
        patch = raw[crop].T
        print(c, z, patch.shape, np.percentile(patch, [1, 50, 99]), flush=True)
        assert patch.shape == (2 * r + 1, 2 * r + 1)
        g = agg[
            (agg.case == c) & (agg.vessel == v) & (agg.tol == 0.5) & (agg["mask"] == focus)
        ].iloc[0]
        records.append(
            dict(
                case=c,
                vessel=v,
                z=z,
                reader=focus,
                dx=h,
                dz=dz,
                center_i=center[0],
                center_j=center[1],
                radius_px=r,
                votes=g.Max_votes,
                max_deg=g.Max,
                adj_deg=g.Adj,
                length_mm=g.length_mm,
                ct_sha256=hashlib.sha256(data).hexdigest(),
            )
        )
        for j in range(2):
            ax = f.add_subplot(layout[i, j])
            ax.imshow(patch, cmap="gray", vmin=-150, vmax=250, interpolation="nearest")
            if j == 1:
                for k in [*filter(lambda u: u != focus - 1, range(5)), focus - 1]:
                    if masks[k].any():
                        ax.contour(
                            masks[k],
                            levels=[0.5],
                            colors=[onct[k]],
                            linewidths=1.4 if k == focus - 1 else 0.82,
                        )
                ax.contour(vessel[crop].T, levels=[0.5], colors=["black"], linewidths=2)
                ax.contour(vessel[crop].T, levels=[0.5], colors=["white"], linewidths=1.15)
            else:
                ax.plot([4, 4 + 10 / h], [2 * r - 4] * 2, lw=2, color="white")
            ax.axis("off")
            ax.set_title(
                (
                    f"{chr(65 + i)}   {c}   {v}"
                    if j == 0
                    else f"z = {z}   ·   {int(g.Max_votes)}/5 positive"
                ),
                fontsize=10,
                loc="left",
                pad=5,
            )
        ax = f.add_subplot(layout[i, 2])
        s = angles[(angles.case == c) & (angles.vessel == v) & (angles["mask"] <= 5)]
        table = s.pivot(index="z", columns="mask", values="deg05")
        nz = table.index[table.max(axis=1) > 0]
        a, b = (min(nz) - 2, max(nz) + 2) if len(nz) else (z - 4, z + 4)
        if b - a < 7:
            a, b = z - 4, z + 4
        table = table.reindex(range(a, b + 1))
        ax.axvspan(z - 0.4, z + 0.4, color="#e3edf3")
        ax.axhline(180, ls="--", lw=0.9, color=grey)
        for k in range(1, 6):
            ax.plot(
                table.index,
                table[k],
                color=colors[k - 1],
                marker="o",
                lw=2 if k == focus else 1.2,
                ms=4 if k == focus else 2.8,
                zorder=6 if k == focus else 2,
            )
        ax.set_xlim(a - 0.25, b + 0.25)
        ax.set_ylim(-7, max(258, table.max().max() + 10))
        ax.set_yticks([0, 60, 120, 180, 240])
        ax.set_ylabel("Angle (°)")
        ax.set_xticks(range(a, b + 1, 1 if b - a <= 10 else 2))
        ax.grid(axis="y", color=grid)
        ax.set_axisbelow(True)
        ax.set_title(
            f"R{focus}    Max {g.Max:.1f}°   →   two slices {g.Adj:.1f}°      |      {dz:.1f} mm spacing",
            loc="left",
            fontsize=10,
            pad=6,
        )
        if i == 3:
            ax.set_xlabel("Native slice index")
    save(records, "figures/fig1_selection")
    finish(
        f,
        "fig1_case_showcase",
        "Native examples.     Bar = 10 mm.     W400 / L50.     Blank segments indicate no valid vessel contour.     Profiles are unscaled measurements.",
    )


if __name__ == "__main__":
    main()
