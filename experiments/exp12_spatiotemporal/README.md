# exp12 – spatio-temporal model of the cardiac cycle (not part of this preprint)

Per-phase hybrid model (B) vs the spatio-temporal model (A) with temporal consistency terms on
ACDC and M&Ms-1 cine MRI. Uses the networks and the split of `exp11_hybrid`.

```bash
pip install -r requirements.txt
python st12.py --describe --res11 ../exp11_hybrid/results11
python st12.py --res11 ../exp11_hybrid/results11            # 3-6 h -> results12c/
```

`train12.py` retrains the ensemble with the exp11 settings if `results11/models` is missing.
Reference runs: `reference/results12`, `results12b`, `results12c` (18 Nov 2026, three successive
versions; `results12c` is the last one). Details in Russian: `README_ru.md`.

Per-study results of each reference run are packed in `reference/results12*/studies.zip`.
