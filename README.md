# Operator–graph segmentation: experiments

Code and reference results for the preprint

> P. A. Pylov. *Anatomical relation graphs and certified relaxation for structure-consistent
> multi-class segmentation of tomographic images.* arXiv, 2026.

The framework segments multi-component anatomical objects (heart, kidney, retinal layers) so that
the result belongs to a class $\mathcal L_A$ of labelings that satisfy an anatomical relation graph
(inclusion, adjacency, separation, order) and topological constraints (components, cavities,
tunnels). The relaxation method never leaves this class, and a dual bound certifies how far the
result is from the global optimum.

Every number in the preprint was taken from the files in `experiments/*/reference/`.

## Contents

| Folder | What it tests | Preprint | Companion paper (in Russian) |
|---|---|---|---|
| `experiments/exp07_convergence` | Theorems on invariance of $\mathcal L_A$, descent, termination, stationarity, stability certificate; normalised-cost rule; comparison with the exact minimum for $K=2$; determinism | §6.2–6.5, Table 1 | Vestnik NSU (convergence) |
| `experiments/exp08_dual_bound` | Dual lower bound, gap decomposition, dual-guided refinement; tightness for $K=2$ | §6.4, §6.6, Table 2 | Numerical Methods and Programming (dual relaxation) |
| `experiments/exp09_multilevel_parallel` | Exact coarsening, multilevel scheme, bitwise-reproducible 8-colour parallel scheme, scaling | §6.7, Table 3 | Numerical Methods and Programming (multilevel and parallel) |
| `experiments/exp11_hybrid` | Training the U-Net ensemble through the relaxation layer; layer checks | §6.8 (training) | Proceedings of ISP RAS (hybrid model) |
| `experiments/exp13_hybrid_evaluation` | Hybrid model vs network and largest-component post-processing on ACDC and M&Ms-1 | §6.8, Table 4 | Proceedings of ISP RAS (hybrid model) |
| `experiments/exp12_spatiotemporal` | Spatio-temporal model of the cardiac cycle with temporal consistency | not in this preprint | Vestnik DSTU (spatio-temporal model) |
| `experiments/exp06_ef_error_bounds` | Analytical error bounds for LV volumes and ejection fraction | not in this preprint | Computational Nanotechnology (uncertainty propagation) |
| `experiments/exp10_self_calibration` | Label-free parameter self-calibration, equivariance under affine intensity change | not in this preprint | Vestnik DSTU (self-calibration) |

Each experiment folder is self-contained and frozen: it reproduces the reference numbers of its
paper. The method is therefore implemented separately in several folders (`og7_method.py`,
`og8_core.py`, `og9_method.py`); they follow the same algorithm but differ in implementation
details, so pass counts may differ slightly between experiments. A single library is planned for a
later release.

`README_ru.md` in each folder is the original detailed description (in Russian); comments in the
code are also in Russian.

## Data

No image data are included. Download the open datasets from their providers and arrange them as
described in [`data/README.md`](data/README.md). By default the scripts look for `data/` in the
repository root; set `OG_DATA_ROOT` to use another location:

```bash
export OG_DATA_ROOT=/path/to/data
```

Every script also accepts explicit paths (`--acdc`, `--mms`, `--mmwhs`, `--kits`).

## Installation

Python 3.11–3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Each folder also has its own `requirements.txt`. `torch` is needed only for the hybrid experiments.

## Running

From inside an experiment folder:

```bash
python run7.py --quick            # installation check on phantoms, a few minutes
python run7.py --workers 4        # full run (2–3 h on an Apple M-series laptop)
```

`run8.py`, `run9.py`, `run10.py`, `run11.py` and `run6.py` work the same way; see `README_ru.md`
in each folder for options and expected run times. Results are written to a `results*` folder next
to the script.

## Checking a run against the reference

```bash
python scripts/compare_summary.py experiments/exp07_convergence/results7/summary.md \
       experiments/exp07_convergence/reference/summary.md --skip-time
```

All numbers except wall-clock times must agree (the method is deterministic). Times depend on the
machine and are skipped with `--skip-time`.

Reference runs: Python 3.11.1, NumPy 2.4.6, SciPy 1.17.1, Numba 0.68.0, nibabel 5.4.2,
PyMaxflow 1.3.2 on macOS (arm64). Paths in the reference `environment.json` and `log.txt` files were
replaced by `$OG_DATA_ROOT`.

## Registered software

The implementations are registered as computer programs in the Russian Federation (author and right
holder: P. A. Pylov), certificates No. 2026693033 (relation graph), 2026693440 (admissibility check),
2026693955 (multi-class segmentation), 2026694350 (special cases and stability bounds), 2026694690
(relaxation with optimality estimates), 2026694329 (multilevel scheme), 2026696927 (parallel scheme),
2026697420 (differentiable relaxation layer), 2026696262 (reproducibility and logging), 2026694526
(spatio-temporal model), 2026695053 (error bounds), 2026696928 (self-calibration), 2026697087
(failure detection) and 2026695948 (OCT layers).

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

See [`LICENSE`](LICENSE). The datasets are subject to their own licences.
