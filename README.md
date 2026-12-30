# Physics-structured Sips modelling of CO₂ adsorption in held-out MOFs

Code and evidence package for the manuscript

> **Physics-structured Sips modelling of CO₂ adsorption in held-out metal–organic frameworks: a small-data experimental benchmark**
> Muhammad Moiz Rashad, Faha Khan, Fatima Hanif

The study compares eight data-driven regressors (Ridge, RF, XGBoost, LightGBM, LightGBM-Mono, CatBoost, GPR, MLP) with two physics-structured models (PhysSips and PhysSips+LGBM) on 1,143 experimental CO₂ isotherm points for 15 MOFs from 8 families. Five validation protocols are used: random 5-fold, leave-one-MOF-out (LOGO), leave-one-family-out (LOFO), leave-one-source-study-out (LOSO) and leave-one-descriptor-cluster-out (LOCO). An external test uses IRMOF-1, -3, -6 and -11. All hyper-parameters are tuned with nested Optuna inside each outer fold.

## Repository layout

```
notebooks/
  01_MOF_CO2_v3.1_training.ipynb            nested training of all models, three main protocols, six seeds  -> results_v3/cache
  02_MOF_CO2_v4_analyses.ipynb              baselines, cluster-bootstrap statistics, intervals, AD, SHAP     -> results_v4/cache
  03_MOF_CO2_v5_robustness_external.ipynb   balanced loss, LOSO/LOCO, PV sensitivity, re-tuning, Q_st, IRMOF test -> results_v5/cache
  04_MOF_CO2_v6_figures_evidence.ipynb      final figures, Tables S4-S5, matched-pressure test, evidence package -> results_v6
scripts/
  recompute_stats.py                        recomputes every paired contrast, Friedman/Nemenyi test, influence analysis,
                                            applicability-domain statistic, interpolation count and IRMOF per-MOF error
                                            from the evidence package (no refitting); prints all results
  make_revision_figures.py                  redraws Figs. 4, 5, 6, 8, 11, S3 and S5 from the evidence package
  fig3_redraw.py                            redraw of Fig. 3 from the tabulated results
data/                                       put the input files here (see below); not redistributed
evidence/                                   evidence_package.zip produced by notebook 04
```

The notebooks must run in order: 02, 03 and 04 read the caches written by the earlier notebooks and do not retrain the models already cached.

## Input data

The source data are not redistributed here. Obtain them and place them in the working folder (`MOF_BASE`):

| File | Source |
|---|---|
| `1-s2.0-S0019452225003395-mmc1.docx` | Supplementary material of Singh et al. (the source compilation of CO₂ isotherms, ref. 17 of the manuscript), available from the publisher page of that article |
| `archive/electronic_configuration.csv` | Element electronic-configuration table used for the metal descriptors |
| `external_isotherms.csv` (optional) | IRMOF-1, -3, -6, -11 isotherms at 298 K (columns `MOF, T_K, P_bar, Q_mmolg`); notebook 03 downloads them from the NIST/ARPA-E adsorption database if the file is absent |

The cleaned analysis table (`data_clean.csv`), the exclusion ledger (1,154 − 6 − 5 = 1,143 rows), the fold manifests, all out-of-fold and external predictions, the tuned parameters and a SHA-256 manifest of the inputs are in `evidence/evidence_package.zip`.

## Running

Google Colab (CPU is enough):

1. Copy the input files to `/content/drive/MyDrive/MOF/` (or set the environment variable `MOF_BASE` to another folder).
2. Run notebooks 01 → 02 → 03 → 04. The first cell of each notebook installs missing packages.
3. Results are printed in the notebook output; figures are written to `results_v*/figures/`.

Set `MOF_FAST=1` for a quick smoke test with reduced trials and bootstraps. Keep it unset to reproduce the paper.

## Checking the reported statistics without retraining

```
pip install numpy pandas scipy matplotlib
python scripts/recompute_stats.py evidence/                 # prints every table of the statistics
python scripts/recompute_stats.py evidence/ --save stats/   # also writes them as CSV
python scripts/make_revision_figures.py evidence/ stats/ figs/
```

The script reads only `data_clean.csv`, `oof_predictions.csv.gz`, `fold_manifest.csv.gz` and `external_predictions.csv`
from `evidence/` (unzip `evidence_package.zip` there first). `evidence/residual_bands_table.csv` is the coverage table of the
residual bands as printed by notebook 04.

## Software

Python 3.13, NumPy 2.4.6, pandas 2.2.3, SciPy, scikit-learn 1.6.1, LightGBM 4.6.0, XGBoost 3.4.1, CatBoost 1.2.10, Optuna 5.1.0, SHAP 0.54.1, LIME, scikit-posthocs, python-docx, matplotlib. Base seed 42; five further fitting seeds (0–4) for the seed-robustness runs; random-CV repeat seeds 42–44.

## Citation

If you use this code, please cite the manuscript above (citation details will be added after publication).

## License

MIT License (see `LICENSE`).
