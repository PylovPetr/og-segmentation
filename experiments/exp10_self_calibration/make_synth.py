"""Синтетические данные в форматах ACDC и M&Ms - только для проверки установки (python make_synth.py; python run10.py --quick --acdc synth/ACDC --mms synth/MMS)."""
import os
import sys
import numpy as np
import nibabel as nib


def heart(shape, rng, scale, shift):
    x, y, z = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    cx, cy = shape[0] / 2 + rng.normal(0, 2), shape[1] / 2 + rng.normal(0, 2)
    r = np.hypot(x - cx, y - cy)
    rv = np.hypot(x - cx - 14, y - cy + 2)
    L = np.zeros(shape, np.int16)
    zin = (z >= 1) & (z <= shape[2] - 2)
    L[(r < 11) & zin] = 2
    L[(r < 7) & zin] = 3
    L[(rv < 8) & (r >= 12) & zin] = 1
    I = np.full(shape, 60.0)
    I[L == 3] = 300; I[L == 2] = 120; I[L == 1] = 260
    I = I + rng.normal(0, 15, shape)
    return scale * I + shift, L


def main(root):
    rng = np.random.default_rng(0)
    aff = np.diag([1.5, 1.5, 8.0, 1.0])
    for p in range(1, 9):
        d = os.path.join(root, "ACDC", "training", f"patient{p:03d}"); os.makedirs(d, exist_ok=True)
        for f in (1, 10):
            I, L = heart((64, 64, 8), rng, 1.0, 0.0)
            nib.save(nib.Nifti1Image(I.astype(np.float32), aff), os.path.join(d, f"patient{p:03d}_frame{f:02d}.nii.gz"))
            nib.save(nib.Nifti1Image(L, aff), os.path.join(d, f"patient{p:03d}_frame{f:02d}_gt.nii.gz"))
    rows = ["External code,VendorName,Vendor,Centre"]
    for i, (v, sc, sh) in enumerate([("A", 2.0, 30.0)] * 6 + [("B", 0.6, -10.0)] * 6):
        code = f"S{i:03d}"; rows.append(f"{code},X,{v},1")
        d = os.path.join(root, "MMS", "Training", "Labeled", code); os.makedirs(d, exist_ok=True)
        I4 = np.zeros((64, 64, 8, 5), np.float32); L4 = np.zeros((64, 64, 8, 5), np.int16)
        for t in (0, 3):
            I, L = heart((64, 64, 8), rng, sc, sh)
            L = np.where(L == 3, 1, np.where(L == 1, 3, L))         # M&Ms: 1 - ЛЖ, 3 - ПЖ
            I4[..., t], L4[..., t] = I, L
        nib.save(nib.Nifti1Image(I4, aff), os.path.join(d, f"{code}_sa.nii.gz"))
        nib.save(nib.Nifti1Image(L4, aff), os.path.join(d, f"{code}_sa_gt.nii.gz"))
    with open(os.path.join(root, "MMS", "info.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "synth")
