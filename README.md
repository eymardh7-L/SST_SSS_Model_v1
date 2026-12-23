# Stability margins of a three-layer model of the upper ocean

Code and stored records for the article *Stability margins of upper-ocean stratification: diagnosing the onset of intrinsic thermal variability from Argo profiles*.

The model describes a water column by the temperature and the salinity of three layers. The surface and the thermocline temperatures behave as coupled van der Pol-Duffing oscillators, and each has an excitation amplitude. The code computes the rest state, the critical amplitude at which that state starts to oscillate, and the parameters that fit the layer means of an Argo profile.

## Quick start

```
pip install -r requirements.txt
python report_results.py
python make_figures.py
```

`report_results.py` prints the numbers of Section 5 and Section S3, and `make_figures.py` writes the figures to `figures/` as PDF files. Both read the stored records in `results/`, so no experiment has to be run again. The first call to the model takes a few seconds more, because Numba compiles it.

To use the model on its own:

```python
from threelayer.model import REFERENCE, REFERENCE_THETA, rest_state, stability_margins

rest_state(REFERENCE_THETA, REFERENCE)    # T1, T2, T3, S1, S2, S3
stability_margins(REFERENCE_THETA)        # |e1|, |e2|, and the critical amplitudes a1c, a2c
```

## Contents

| Path | Content |
|---|---|
| `threelayer/model.py` | Vector field, rest state, stability, and critical amplitudes (Sections 2 and 3) |
| `threelayer/profiles.py` | Quality control and layer means of the Argo profiles (Section 4.1) |
| `threelayer/inversion.py` | Cost function, the four solvers, and the reference fit (Sections 4.2 and 4.3) |
| `threelayer/diagnostics.py` | Sobol indices, bootstrap, cross-validation, nearly optimal fits, and twin experiments (Section 4.4) |
| `threelayer/variants.py` | Relaxed versions of the model (Section 5.2) |
| `threelayer/comparison.py` | Statistical tests that compare the solvers (Section S3) |
| `threelayer/synthetic.py` | Synthetic profiles and noise (Appendix B) |
| `threelayer/records.py`, `threelayer/figure_style.py` | Reading and writing of records, and style of the figures |
| `run_experiment.py` | Runs one experiment and stores its record in `results/` |
| `report_results.py` | Prints the numbers of the article from the records |
| `make_figures.py` | Draws the figures |
| `check_stability.py` | Numerical companions of Proposition 4 and Corollary 5 |
| `data/` | Argo profiles and continuation curves |
| `legacy/` | Notebook with the first version of the analysis, kept for the record; the article does not use it |

## Where each result comes from

| Result | Records in `results/` | Script |
|---|---|---|
| Figure 1 | none, a drawing | `make_figures.py 1` |
| Figure 2, critical amplitudes of Table 1 | none, computed at once | `make_figures.py 2`, `check_stability.py` |
| Figures 3 and 4 | none; curves and initial condition in `data/` | `make_figures.py 3 4` |
| Figure 5 | none, the Argo profiles | `make_figures.py 5` |
| Figures 6 to 8, Sections 5.1 to 5.3 | `benchmark`, `benchmark_repeated`, `reference_fits`, `near_optimal` | `make_figures.py 6 7 8`, `report_results.py` |
| Table 3 | `variants`, `variants_30C` | `report_results.py` |
| Table 4 | `sobol`, `bootstrap`, `twin_random`, `twin_reference` | `report_results.py` |
| Table 5 | `cross_validation` | `report_results.py` |
| Figure B1 | none, integrated at once (about one minute) | `make_figures.py B1` |
| Figure S1, Section S3 | `benchmark`, `benchmark_original_coordinates`, `benchmark_repeated` | `make_figures.py S1`, `report_results.py` |

The values of Table 1 are inputs and are written in `threelayer/model.py`. The least-squares fit of the single float that supplied `k1` and `k3` is not part of this repository.

## Running the experiments again

```
python run_experiment.py reference_fits --workers 8
python run_experiment.py bootstrap --workers 8
```

A run replaces the stored record of the experiment. To try one without touching the records, choose some profiles and another file:

```
python run_experiment.py bootstrap --only 0 13 --output trial.json
```

The reference fits come first, because the diagnostics and the relaxed versions start from them. `benchmark` records run times, so run it alone and with one worker.

| Experiment | Time for one profile |
|---|---|
| `benchmark`, `benchmark_original_coordinates`, `sobol`, `cross_validation` | up to 5 s |
| `near_optimal`, `twin_random`, `twin_reference` | 10 to 15 s |
| `benchmark_repeated`, `bootstrap`, `variants`, `variants_30C` | 40 to 60 s |
| `reference_fits` | about 7 min, so an hour or more for all of them with eight workers |

These times were measured on a desktop computer with several experiments running at once, and they include the start of Python and the compilation. There are 60 profiles, and 100 parameter vectors in `twin_random`.

Every random number comes from a fixed seed that depends on the profile, so the result is the same for any number of workers. With the versions of `requirements.txt` the records are reproduced to the last digit, apart from the run times. Other versions may change the last digits, and in a few profiles a gradient solver may then stop at another local minimum.

## Data

`data/20190101_prof.nc` holds the Argo profiles of 1 January 2019 in the Indian Ocean, as distributed by the Global Data Assembly Centre in France ([doi:10.17882/42182](https://doi.org/10.17882/42182)) under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license. The file is unchanged. These data were collected and made freely available by the International Argo Program and the national programs that contribute to it (https://argo.ucsd.edu, https://www.ocean-ops.org). The Argo Program is part of the Global Ocean Observing System. Of the 68 profiles, 60 pass the quality control.

`data/hopf_curve.csv` and `data/neimark_sacker_curve.csv` are the curves of Figure 3, computed with MatCont. `data/torus_initial_condition.csv` is the initial condition of Figure 4.

## License

The code is distributed under the MIT license (see `LICENSE`). The Argo file in `data/` keeps its own license, CC BY 4.0.
