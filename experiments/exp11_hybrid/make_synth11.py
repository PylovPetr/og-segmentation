"""Синтетические данные в форматах ACDC и M&Ms-1 - только для проверки установки:
python make_synth11.py synth && python run11.py --quick --acdc synth/ACDC --mms synth/MMS --out res_synth"""
import os
import sys

import nibabel as nib
import numpy as np


def heart(rng, scale, shift, n=192):
    sh = (n, n, 8)
    x, y, z = np.meshgrid(*[np.arange(m) for m in sh], indexing="ij")
    cx, cy = n / 2 + rng.normal(0, 4), n / 2 + rng.normal(0, 4)
    r = np.hypot(x - cx, y - cy)
    rv = np.hypot(x - cx - 30, y - cy + 4)
    L = np.zeros(sh, np.int16)
    zin = (z >= 1) & (z <= 6)
    L[(r < 24) & zin] = 2
    L[(r < 16) & zin] = 3
    L[(rv < 18) & (r >= 26) & zin] = 1
    I = np.full(sh, 60.0)
    I[L == 3] = 300; I[L == 2] = 110; I[L == 1] = 270
    I[np.hypot(x - cx + 40, y - cy - 30) < 12] = 280          # посторонняя яркая структура
    I = I + rng.normal(0, 20, sh)
    return scale * I + shift, L


def main(root):
    rng = np.random.default_rng(0)
    aff = np.diag([1.25, 1.25, 10.0, 1.0])
    for p in list(range(1, 7)) + list(range(101, 105)):
        d = os.path.join(root, "ACDC", f"patient{p:03d}")
        os.makedirs(d, exist_ok=True)
        for f in (1, 10):
            I, L = heart(rng, 1.0, 0.0)
            nib.save(nib.Nifti1Image(I.astype(np.float32), aff), os.path.join(d, f"patient{p:03d}_frame{f:02d}.nii.gz"))
            nib.save(nib.Nifti1Image(L, aff), os.path.join(d, f"patient{p:03d}_frame{f:02d}_gt.nii.gz"))
    rows = ["External code,VendorName,Vendor,Centre"]
    for i, (v, sc, sh) in enumerate([("A", 2.0, 30.0)] * 4 + [("B", 0.6, -10.0)] * 4):
        code = f"S{i:03d}"
        rows.append(f"{code},X,{v},1")
        d = os.path.join(root, "MMS", code)
        os.makedirs(d, exist_ok=True)
        I4 = np.zeros((192, 192, 8, 4), np.float32)
        L4 = np.zeros((192, 192, 8, 4), np.int16)
        for t in (0, 2):
            I, L = heart(rng, sc, sh)
            L = np.where(L == 3, 1, np.where(L == 1, 3, L))
            I4[..., t], L4[..., t] = I, L
        nib.save(nib.Nifti1Image(I4, aff), os.path.join(d, f"{code}_sa.nii.gz"))
        nib.save(nib.Nifti1Image(L4, aff), os.path.join(d, f"{code}_sa_gt.nii.gz"))
    with open(os.path.join(root, "MMS", "info.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "synth")
