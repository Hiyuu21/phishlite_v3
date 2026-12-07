# PhishingRod: Phishing URL Detection

The project classifies a URL as phishing or legitimate. It trains and compares eight model families (Part A), tunes and ensembles them (Part B), evaluates the winner once on a locked test split, and serves a URL-only ensemble through a Streamlit web app.

- **Dataset:** CompPhish (70 URL, brand and HTML-content features per row), plus LegitPhish for the cross-dataset transfer test.
- **Models:** Logistic Regression, Linear SVM, k-NN, SVM, CatBoost, LightGBM, MLP, TabNet.
- **Prototype:** a Streamlit app that scores a typed URL from its text alone (no page fetch, DNS or WHOIS lookup). The interface is branded "PhishingRod".

## Team

| Member | Model family |
|---|---|
| Wayne | Tree-based (CatBoost, LightGBM) |
| Pei Jie | Distance (k-NN, SVM) |
| Tze Fong | Linear (Logistic Regression, Linear SVM) |
| Jia Yong | Neural network (MLP, TabNet) |

## Project structure

```text
.
├── main.py              pipeline manager (menu + command line)
├── app.py               Streamlit GUI
├── config.yaml          paths, seeds, CV folds, tuning budgets
├── load.py              data loading, cleaning, dedup, train/val/test split, shared helpers
├── runlog.py            copies console output into a timestamped .log file
├── eda.py               exploratory analysis
├── a_baseline.py        Part A: untuned models, 5-fold CV, shortlist per family
├── b_experiments.py     Part B: scaling, collinearity pruning, feature-group ablation
├── b_tuning.py          Part B: Optuna tuning, confirmation, threshold tuning
├── b_bias_variance.py   Part B: baseline vs tuned bias-variance curves
├── b_ensemble.py        Part B: diversity analysis, ensembling, winner selection
├── b_evaluation.py      Part B: locked test-set evaluation, robustness, SHAP
├── b_transfer.py        Part B: cross-dataset transfer test
├── requirements.txt
├── data/                data.xlsx, Data_Dictionary.xlsx, LegitPhish.csv
├── reports/             generated tables and figures
└── artifacts/           generated models.joblib and metadata.json
```

## Setup

1. Install Python (use the version the models were trained with: 3.13, for a stable use.
2. Create a virtual environment and install the requirements.

   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Put the data files in `data/` (paths are set in `config.yaml`):
   - `data/data.xlsx` (CompPhish)
   - `data/Data_Dictionary.xlsx` (optional; the code falls back to a built-in feature-category map)
   - `data/LegitPhish.csv` (only needed by the transfer stage)

4. Optional: a CUDA GPU speeds up the MLP and TabNet. Without one, they run on the CPU.

Sanity check: `python load.py` prints the dedup report and the shape of X.

## Using main.py

`main.py` runs the pipeline stages in order, either from a menu or from the command line.

### Interactive menu

```bash
python main.py
```

| Key | Action |
|---|---|
| 1 to 8 | Run one stage (EDA, Baseline, Experiments, Tuning, Curves, Ensemble, Evaluation, Transfer) |
| 9 | Run the full pipeline (stages 1 to 8) |
| a | Launch the Streamlit app |
| s | Settings: toggle quick mode, set the number of workers |
| 0 | Exit |

### Command line

```bash
python main.py --help                  # all commands
python main.py list                    # stages in run order
python main.py all                     # full pipeline
python main.py all --quick             # full pipeline, small demo run
python main.py all --from tuning       # resume from a stage
python main.py all --from ensemble --to evaluation
python main.py baseline --jobs 6       # one stage with 6 workers
python main.py app                     # launch the GUI
```

| Option | Meaning |
|---|---|
| `--quick` | Small demo run (one seed, smaller budgets). Outputs go to `*_quick` folders. Ignored by `eda`. |
| `--jobs N` | Number of worker processes. Default: `run.jobs` in `config.yaml`, then cores minus 2. |
| `--from S` / `--to S` | First and last stage to run with `all`. |

The pipeline stops at the first stage that fails. Fix the error and resume with `--from <stage>`.

### Stages, requirements and outputs

| Stage | Script | Needs | Main outputs |
|---|---|---|---|
| `eda` | `eda.py` | dataset | `reports/eda/` (class balance, binary rates, single-feature AUC, correlation clusters) |
| `baseline` | `a_baseline.py` | dataset | `reports/baseline/` (`baseline_results.csv`, `baseline_results_numeric.csv`, gap, confusion and ROC/PR/DET plots) |
| `experiments` | `b_experiments.py all` | dataset | `reports/experiments/<step>/`, and `reports/features_final.txt` from the collinearity step |
| `tuning` | `b_tuning.py` | `features_final.txt` | `reports/tuning/tuning_results.csv`, `confusion_matrices.png` |
| `curves` | `b_bias_variance.py` | baseline and tuning results | `reports/tuning/bias_variance_curves.png`, `bv_sweeps.csv` |
| `ensemble` | `b_ensemble.py` | `tuning_results.csv` | `reports/final/ensemble_results.csv`, `diversity_heatmap.png`, `artifacts/models.joblib`, `metadata.json` |
| `evaluation` | `b_evaluation.py --all-models` | `models.joblib` | `reports/final/final_results.xlsx`, calibration, confusion, gap, SHAP and feature-set plots; updates `models.joblib` |
| `transfer` | `b_transfer.py --reverse` | `metadata.json`, `tuning_results.csv`, `LegitPhish.csv` | `reports/final/transfer/` |

Every stage also writes a timestamped log to its output folder (`logs/` or the folder itself). Tables not saved as files are printed in these logs.

### Running a stage script directly

`main.py` passes fixed default arguments to each stage. To use other flags, call the script itself:

```bash
python b_experiments.py scaling            # one experiment step: scaling | collinearity | groups
python b_bias_variance.py --metric pr_auc --force
python b_evaluation.py --no-feature-sets   # skip the URL-only comparison (the app needs it, see below)
python b_transfer.py                       # forward direction only
python b_tuning.py --quick
```

Tuning resumes safely: models that already have a row in `tuning_results.csv` are skipped. Delete the file to redo them. To limit which models run, set `run.models` in `config.yaml`, for example `["LightGBM", "k-NN"]`.

## Using the app

### Run locally

1. Finish the `ensemble` and `evaluation` stages. The evaluation stage must run **without** `--no-feature-sets`. It adds the `url_only_ensemble` and `test_sample` entries that the app needs.
2. Launch the app with either command:

   ```bash
   python main.py app
   # or
   streamlit run app.py
   ```
If full-run artifacts are missing, the app falls back to the `--quick` artifacts and says so on the first tab.

### or

### URL to webpage
[Visit PhishingRod site](https://phishingrod.streamlit.app/)

---
### What the four tabs do

| Tab | Purpose |
|---|---|
| **URL Scanner** | Pick a preset or type a URL. The app extracts the URL-side features, shows a short lexical preview (URL length, domain length, special characters, dots) and scores the link on "Analyze URL". A URL without a scheme is scored as `https://`. |
| **Scan Result** | Shows the phishing probability and a risk label: High Risk at or above the ensemble's decision cutoff, Suspicious from 55% of the cutoff, Low Risk below that. |
| **AI Explanation** | Top six feature contributions (occlusion on the ensemble), each base model's probability and blend weight, and up to three plain-language verification steps. |
| **Model Info** | Locked-test metrics of the deployed model, comparison with the best single model and the full-feature ensemble, calibration curves, model metadata and limitations. |

The app does not fetch the page or run DNS or WHOIS lookups. This keeps scoring instant and avoids contacting a suspected phishing site. The cost is that page-content features are unavailable, so the deployed model uses only the URL-side features.

### Files the app reads

| File | Used for |
|---|---|
| `artifacts/models.joblib` | The model bundle (must contain `meta`, `url_only_ensemble`, `test_sample`) |
| `reports/final/final_results.xlsx` | Test metrics on the Model Info tab (sheet `FeatureSet_Comparison`) |
| `reports/final/calibration_and_det.png` | Calibration image on the Model Info tab |
| `data/data.xlsx` (optional) | One-off extractor check, saved to `reports/final/extractor_check.csv`. Without it the app uses the extracted values as they are. |


## Reproducibility

- The data is deduplicated before splitting (repeated URLs and repeated feature vectors, with conflicting-label vectors removed), then split 60/20/20 into train, validation and test, stratified by label.
- The master seed is 42. Multi-seed CV uses 42, 101 and 2026 (`--quick` uses the first only).
- Features `url_more_than_mean` and `domain_more_than_mean` are dropped because their threshold is derived from phishing-class lengths over the whole dataset.
- Part A and Part B select models using training-split cross-validation only. The test split is used once, in `b_evaluation.py`.
- All paths, seeds, fold counts and tuning budgets live in `config.yaml`.

## Limitations

- The app scores the URL string only, so page-content features are not used.
- Brand, shortener, free-hosting and gibberish features use built-in approximations in the app's extractor.
- Hyperparameters were tuned on the full feature set, not re-tuned for the URL-only feature set.
- The data is a fixed historical snapshot and is subject to temporal drift.
- The app is a screening aid, not a standalone security gateway.

## Datasets

- Goenka, Richa (2026), “CompPhish”, Mendeley Data, V4, doi: 10.17632/fmbs4kp9wz.4
- Potpelwar, Rachana (2025), “LegitPhish Dataset”, Mendeley Data, V1, doi: 10.17632/hx4m73v2sf.1