# exp13 – evaluation of the hybrid model (preprint §6.8, Table 4)

Compares, on the control frames of ACDC (60) and M&Ms-1 (344), the ensemble of `exp11_hybrid`
(argmax of the mean), the ensemble with largest-connected-component post-processing, the hybrid
model (relaxation layer + Algorithm 1) and the hybrid with hard connectivity.

The folder is self-contained: it holds a copy of the `exp11_hybrid` modules (unchanged) and

- `exp13.py`, `core13.py` – ensemble trained through the layer (EL) vs the same ensemble trained
  without it (E0); all variants of stage S4 of exp11, largest-component post-processing, volume
  intervals, failure cases;
- `exp13b.py`, `core13b.py` – hybrid with fallback initialisation and with hard connectivity
  (source of Table 4); uses `stcore12.py` for the graph.

## Running

The trained ensemble and the patient split of `exp11_hybrid` are required:

```bash
pip install -r requirements.txt
python exp13.py  --res11 ../exp11_hybrid/results11     # trains E0, evaluates EL and E0 -> results13/
python exp13b.py --res11 ../exp11_hybrid/results11     # about 1 h -> results13b/ (needs results13/ref_vol.json)
python ../../scripts/compare_summary.py results13b/summary.md reference/summary_exp13b.md --skip-time
python ../../scripts/compare_summary.py results13/summary.md  reference/summary_exp13.md  --skip-time
```

Network training on another machine or PyTorch version will not reproduce the weights bitwise, so
small differences in the hybrid tables are expected unless the reference networks
(`results11/models/member1-5.pt`) are used.

Detailed description in Russian: see `../exp11_hybrid/README_ru.md` and the docstrings of `exp13.py`.
