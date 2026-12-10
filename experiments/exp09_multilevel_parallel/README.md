# exp09_multilevel_parallel

Detailed description, options and expected run times: [README_ru.md](README_ru.md) (in Russian).

```bash
pip install -r requirements.txt
python run9.py --quick          # installation check
python run9.py --workers 4      # full run
python ../../scripts/compare_summary.py <results folder>/summary.md reference/summary.md --skip-time
```

Data are taken from `$OG_DATA_ROOT` (default: `data/` in the repository root); see ../../data/README.md.
