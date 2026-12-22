# Predictive Maintenance & Sensor Anomaly Detection

An independent, reproducible machine learning portfolio implementation using the UCI AI4I 2020 synthetic industrial benchmark. Compare supervised and unsupervised models, evaluate rare failures, and interactively assess sensor readings using a locally trained classifier.

**Purpose:** detect failure-labeled machine observations from measured conditions. There is no future prediction horizon in this benchmark, no live telemetry, and no production deployment.

## Quick start (Mac / Windows / Linux)

Python 3.12 recommended. The dataset is included under CC BY 4.0; no data download, API key, Java or cloud account required.

```bash
conda create -n predictive_maintenance python=3.12 -y
conda activate predictive_maintenance
python -m pip install -r requirements-dashboard.txt
python -m streamlit run app.py
```

The dashboard loads the included benchmark results. The Sensor assessment page trains a Random Forest locally on demand, using only the predefined training partition and choosing the threshold on validation. It does not load untrusted serialized model files.

## Reproduce the benchmark

```bash
python -m pip install -r requirements.txt
python -m maintenance.train --out work/replay_results
python -m pytest -q
python scripts/check_publication.py
```

On macOS, XGBoost may require OpenMP (`brew install libomp` if the import error specifically mentions libomp). The dashboard-only installation does not need XGBoost. If desired, regenerate the bundled report files with `python -m maintenance.train`; only commit them after reviewing the results. The included results were generated with Python 3.12.16, scikit-learn 1.8.0 and XGBoost 2.1.4.

## Pipeline

```mermaid
flowchart LR
    A[10,000 sensor observations] --> B[Schema and numerical validation]
    B --> C[Allowlist measurements and engineered sensor features]
    C --> D[60 / 20 / 20 split]
    D --> E[Fit preprocessing and models on training]
    D --> F[Validation: choose threshold and model]
    D --> G[Held-out test evaluation]
    E --> F --> G
    G --> H[Aggregate reports and Streamlit]
```

- Six measured fields: product type, air temperature, process temperature, rotational speed, torque, tool wear.
- Three deterministic engineered features: process-air temperature gap, estimated mechanical power, torque-wear interaction.
- **Excluded** identifiers, target and all five failure-type indicators (TWF, HDF, PWF, OSF, RNF). These contemporaneous outcome fields can leak target information.
- Standardization and categorical one-hot encoding fit only on training.
- Random Forest (class-balanced bootstrap weights), XGBoost (training class-weight ratio), Isolation Forest (unlabeled fit), and always-normal baseline.
- Stratified split: 6,000 train (203 failures), 2,000 validation (68 failures), 2,000 test (68 failures).
- Tune classification threshold by **validation F1**; select the supervised/anomaly candidate with highest validation average precision, not test performance. Isolation Forest's fitting is unsupervised, but its alert threshold is label-assisted.
- Secondary sensitivity experiment: contiguous partitions by UDI. This is not proof of real chronological deployment.

## Verified holdout metrics

Results of the fresh **independent local run**, not historical team-project scores.

| Stratified split | Accuracy | Precision | Recall | F1 | Average precision | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Always normal | 96.60% | 0.000 | 0.000 | 0.000 | 0.034 | 0.500 |
| Random Forest | 99.10% | 0.931 | 0.794 | 0.857 | 0.871 | 0.983 |
| XGBoost | 98.85% | 0.857 | 0.794 | 0.824 | 0.836 | 0.988 |
| Isolation Forest | 93.45% | 0.111 | 0.132 | 0.121 | 0.123 | 0.814 |

Random Forest was selected by validation AP (0.846). On the primary holdout: 54/68 failures detected, 14 missed, 4 false alerts, 1,928 true negatives. In the row-order sensitivity run, selected Random Forest AP = 0.764 and F1 = 0.750 (27/39 failures detected); class prevalence differs between these partitions. No model or threshold was selected by test results. The always-normal baseline illustrates why accuracy alone is insufficient.

Both splits and full-precision metrics, confusion matrices, validation metrics and ROC/PR curves are in `results/metrics.csv` and `results/report.json`. Average precision (AP) summarizes precision-recall scores; it is not identical to trapezoidal PR-AUC.

## Dashboard

### Overview
![Overview](docs/screenshots/overview.png)
- Overview with class balance, partition sizes and selected-model result.
### Model Comparison
![Model Comparison](docs/screenshots/model-comparison.png)
- Model comparison with ROC and precision-recall curves, confusion matrices and a sensitivity split selector.
### Sensor Assessment
![Sensor Assessment](docs/screenshots/sensor-assessment.png)
- Sensor assessment with an actual local Random Forest score and validation threshold.
### Data Exploration
![Data Exploration](docs/screenshots/data-exploration.png)
- Data exploration and reproducible methodology, plus evaluation CSV export.
### Methodology
![Methodology](docs/screenshots/methodology.png)

## Repository

| Path | Purpose |
|---|---|
| `maintenance/data.py` | Validation, allowlist, engineered features, split |
| `maintenance/models.py` | Preprocessing, model fitting, threshold and metrics |
| `maintenance/train.py` | Reproducible benchmark and reports |
| `data/` | Unmodified CC BY 4.0 UCI CSV and attribution |
| `app.py` | Streamlit dashboard |
| `results/` | Fresh aggregate evaluation and curve data |
| `tests/` | Tests for leakage, splits, metrics, report consistency and dashboard |
| `docs/release-audit.md` | Changes and limitations |

## Limitations

Synthetic observations, only 339 failures, one seed, fixed train/validation/test splits and fixed model settings. Model scores are not calibrated probabilities. The ordered split has different prevalence and does not establish out-of-sample behavior on independent machines or plants. The benchmark predicts a failure label for a current sensor observation, not remaining useful life or an actual early-warning lead time. Do not use this prototype to make equipment safety or maintenance decisions.

## Data and academic provenance

[AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C) (2020), UCI Machine Learning Repository, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [data attribution](data/README.md). The CSV is unmodified.

The earlier CIS 530 team project, *Sensor Anomaly Detection Using Machine Learning*, was completed with Aadarsh Shankar, Divy Jhanjhari and Likitha Vontari. This repository is a new independent implementation inspired by that coursework topic, not a publication of the original team's code, assets or presentation. Fresh results differ from the slides; no original team implementation or private material is included.
