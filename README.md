# R134a flow-boiling heat-transfer prediction

MFE411TC individual project by Tianrui Zhu. This repository reproduces the comparison of ordinary least squares and a regression forest on R134a data from the authorised Case 1 workbook.

## Research question

How accurately can a model predict the heat-transfer coefficient for an experimental source that was absent from training? The primary evaluation holds out complete source sheets. A random-row comparison measures performance when sources may occur in both training and test folds.

## Environment and execution

Tested on Python 3.12.14. Install Python 3.12 and run these commands from the repository directory. Replace the quoted workbook path with your authorised local copy.

```sh
python -m venv .venv
```

On Windows PowerShell, activate with ` .venv\Scripts\Activate.ps1 `. On macOS or Linux, activate with `source .venv/bin/activate`. Alternatively, call the environment's Python executable directly.

```sh
python -m pip install -r requirements.txt
python analyse.py "/path/to/boiling_data.xlsx" results
python figures.py results
python verify_results.py results/metrics.json
```

`verify_results.py` prints one line per mismatch and exits with status 1 if any value
differs, so it can be used in a script or a CI step. If you do not have the course
workbook, run `python smoke_test.py` instead: it builds a small synthetic workbook and
exercises the whole pipeline without the restricted data.

The workload trains 1,728 small regression trees: five grouped folds, five random-row folds and seventeen leave-one-source-out fits. Allow several minutes depending on the machine. The scripts require no network connection after installation.

## Dataset and preparation

Use the All_Data sheet, with field names on Excel row 2. The input workbook has 16,440 observations. Filtering refrigerant == R134a gives 5,138 rows from 17 source_sheet groups. Removing seven exact duplicate rows leaves 5,131 observations. The selected subset has no missing values. Repeated settings with different responses remain together in their source group.

The five features are T_sat_C (°C), G_kg_m2s (kg/m²/s), q_kW_m2 (kW/m²), Dh_mm (mm), and quality (vapour mass fraction). The target h_W_m2K is measured in W/(m²·K). Source identifiers define the groups. They are excluded from the predictors. Temperature uses one unit representation. Saturation pressure is omitted because of its close relation to temperature for this single fluid.

## Methods

The linear model includes an intercept and estimates coefficients using NumPy least squares. A constant reference returns the training-fold mean. The custom regression forest averages 64 bootstrapped trees with maximum depth 9, three candidate features per node and a minimum of eight sampled rows per child. Up to 31 training-fold quantiles define split candidates. This implementation is a quantile-binned forest, so its predictions can differ from a library forest that searches every distinct threshold.

The base seed is 411. Five grouped folds allocate sources from largest to smallest to the currently smallest fold. Ties use sheet name then fold index. Random folds use a seeded row permutation. Leave-one-source-out validation trains on sixteen groups and tests the remaining group. Two thousand bootstrap samples resample complete sources with seed 7, using the fixed grouped out-of-fold predictions. Their percentile interval describes variation in the observed source mixture conditional on these fitted models. The bootstrap does not retrain the models and does not establish a prediction interval for a new apparatus.

## Expected results and report alignment

| Protocol | Model | MAE | RMSE | MAPE |
| --- | --- | ---: | ---: | ---: |
| Grouped | Linear | 2473.91 | 3272.11 | 36.67% |
| Grouped | Forest | 1986.02 | 2695.37 | 28.29% |
| Random rows | Linear | 2048.10 | 2768.32 | 31.77% |
| Random rows | Forest | 951.65 | 1417.63 | 13.49% |

MAE and RMSE use W/(m²·K). The grouped MAE reduction is 19.72%. The constant reference MAE is 3365.26. The source-bootstrap median difference is 486.72, with a 95% percentile interval of 147.33 to 913.00 W/(m²·K). The fraction of positive resampled differences is 0.9975.

The forest wins 12 of 17 leave-one-source-out comparisons. The unweighted mean source MAEs are 2266.16 for the linear model and 1910.12 for the forest. These differ from pooled MAEs because each source receives equal weight.

- Table I uses `grouped` and `random` in metrics.json.
- Table II uses `fold`. The difference is linear MAE minus forest MAE.
- Table III uses `quality`. MAPE and bias columns refer to the forest.
- Figure 1 uses `loso`, Figure 2 uses `quality`, and Figure 3 uses local grouped predictions.
- Array element 0 denotes the linear model and element 1 the forest.
- `folds` contains zero-based fold IDs. The `fold` summaries use labels 1–5.

## Files

- `analyse.py` runs the full analysis and writes `metrics.json` and `predictions.csv`.
- `figures.py` regenerates the three report figures: `sources_dumbbell` (Fig. 1),
  `quality_bars` (Fig. 2) and `predictions_scatter` (Fig. 3).
- `verify_results.py` compares every metric with `reference_metrics.json` at 1e-8 relative tolerance, reports each mismatch and exits non-zero on failure.
- `reference_metrics.json` holds the verified aggregate outputs and the source workbook SHA-256. It contains no row-level values.
- `requirements.txt` pins the tested dependencies. Pillow carries a lower bound only, because the code uses nothing beyond its drawing API; versions 12.3.0 and 13.0.0 have both been run.
- `smoke_test.py` runs the pipeline on a generated synthetic workbook, for reviewers or machines without the restricted course data. Its outputs go to a `synthetic_results` subdirectory so a real `results/` folder is never overwritten.
- `使用说明.txt` gives the same run and upload steps in Chinese.
- `.gitignore` excludes workbooks, row-level CSV files, generated figures and the `results/` directory from version control.

## Data handling and reproducibility

The workbook remains in approved local storage under the module's data-use conditions. Obtain it through the authorised course channel. The repository contains source code, documentation and aggregate reference metrics. Generated predictions.csv contains measured values and must remain local with the course data. The ignore rules exclude workbooks, row-level CSV files and generated figures from version control.

Reproduction requires the same source workbook. Verify the SHA-256 in the output before comparing results. Floating-point differences across platforms may be negligible. An input error should be investigated before interpreting a failed comparison. Source sheets are grouping proxies and may not represent independent laboratories. Validation here concerns R134a and the operating range in the supplied data.

## Attribution and AI assistance

The dataset and scenario were supplied for MFE411TC at Xi’an Jiaotong-Liverpool University. Background research is R. Xia, D. Yang and L. Huang, “Interpretable machine learning for predicting the heat transfer coefficient in micro-channel flow boiling,” International Communications in Heat and Mass Transfer, 173, 110893, 2026, https://doi.org/10.1016/j.icheatmasstransfer.2026.110893.

Grouped validation follows the principle discussed by D. R. Roberts et al., Ecography 40, 913–929, 2017, https://doi.org/10.1111/ecog.02881.

The original implementation was produced with the OpenAI Codex assistant. The revised analysis, the three figures and the report text were produced with the DeepSeek Harness assistant. The author reviewed the code, re-ran the pipeline, verified every reported value against `reference_metrics.json`, and is responsible for the interpretation, limitations and conclusions.
