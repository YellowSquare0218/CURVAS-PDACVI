import numpy as np
from concurrent.futures import ProcessPoolExecutor
from native import load, META, write


def check(c):
    h, dz, v, t, rec, known = load(c)
    out = []
    for r, m in enumerate(t, 1):
        z = np.flatnonzero(m.any(axis=(0, 1)))
        area = np.sum(m, axis=(0, 1))
        out.append(
            dict(
                case=c,
                mask=r,
                new=int(META[c]["new"]),
                known=int(known),
                dz=dz,
                voxels=area.sum(),
                volume_mm3=area.sum() * dz * h * h,
                first=z.min(),
                last=z.max(),
                n_slices=len(z),
                peak_area_mm2=area.max() * h * h,
                max_z_occupancy_mm=m.sum(axis=2).max() * dz,
            )
        )
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(10) as pool:
        write("mask_extent.csv", [r for b in pool.map(check, sorted(META)) for r in b])
