# Sentiment Analysis: Naive Bayes vs Linear SVM vs LSTM (Version 2)

Controlled comparison of Naive Bayes, Linear SVM, LSTM (learned embeddings), and LSTM (GloVe embeddings) on the UCI Sentiment Labelled Sentences dataset, evaluated alongside all six reference papers (P1-P6).

## Improvements in Version 2

1. Removed 21 exact duplicate sentences prior to splitting (eliminating the 6 overlapping test sentences seen in the initial split; 0/596 overlap in Version 2).
2. Stratified jointly by sentiment label and review source (IMDb, Amazon, Yelp) and saved `results/test_indices.csv`.
3. Fit TF-IDF (via `Pipeline`) and LSTM vocabulary/padding strictly on training data.
4. Tuned NB (`alpha`), SVM (`C`), and LSTM (`units`, `dropout`) on declared grids.
5. Evaluated both LSTM variants across 5 random seeds (mean +/- std) and ran 5x2 repeated stratified CV, bootstrap 95% CIs, McNemar tests, hardware logging, and error analysis.

## Version 2 Holdout Results (n_test = 596)

| model | accuracy | accuracy_sd | precision | recall | f1 | roc_auc | mse | total_time_s | model_size_kb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NB | 0.8339 | - | 0.8541 | 0.8054 | 0.8290 | 0.9213 | 0.1344 | 0.1600 | 1182.7285 |
| SVM | 0.8356 | - | 0.8268 | 0.8490 | 0.8377 | 0.9271 | 0.1535 | 0.1286 | 673.1641 |
| LSTM (learned) | 0.8040 | 0.0088 | 0.8022 | 0.8081 | 0.8047 | 0.8679 | 0.1475 | 5.1564 | 1277.2539 |
| LSTM (GloVe) | 0.8050 | 0.0146 | 0.8173 | 0.7913 | 0.8013 | 0.8917 | 0.1359 | 11.0546 | 1959.0039 |

## Repeated 5x2 Stratified Cross-Validation

| model | acc_mean | acc_std | f1_mean | f1_std |
| --- | --- | --- | --- | --- |
| LSTM (learned) | 0.8077 | 0.0169 | 0.8066 | 0.0188 |
| NB | 0.8400 | 0.0163 | 0.8381 | 0.0186 |
| SVM | 0.8380 | 0.0206 | 0.8386 | 0.0202 |

## Pairwise McNemar Tests

| model_a | model_b | p_value | significant_005 |
| --- | --- | --- | --- |
| NB | SVM | 1.0000 | False |
| SVM | LSTM (learned) | 0.2665 | False |
| NB | LSTM (learned) | 0.3261 | False |
| LSTM (learned) | LSTM (GloVe) | 1.0000 | False |
| SVM | LSTM (GloVe) | 0.3908 | False |

## Initial Run vs Version 2

Initial Run results (`experiment_results.csv`):

| model | accuracy | f1 | roc_auc | total_time_s |
| --- | --- | --- | --- | --- |
| NB | 0.8317 | 0.8279 | 0.9007 | 0.0083 |
| SVM | 0.8383 | 0.8313 | 0.9129 | 0.0142 |
| LSTM (learned) | 0.8067 | 0.8041 | 0.8746 | 28.0970 |
| LSTM (GloVe) | 0.8317 | 0.8394 | 0.9214 | 11.5876 |

![Initial Run vs Version 2](results/figures/fig_13_initial_vs_v2_all_metrics.png)

## Literature Comparison & Figure Coverage

![Binary Accuracy: Papers vs Initial Run vs Version 2](results/figures/fig_02a_compare_accuracy.png)

![Metric Coverage Across P1-P6 vs Version 2](results/figures/fig_01_metric_coverage.png)

All 45 figures and tables across P1-P6 are represented and verified in `results/figure_coverage_audit.csv` (0 unrepresented). Every number in `data/papers_data.csv` carries paper ID, citation, DOI, source location, and status (`reported`, `derived`, or `not_reported`).

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md
│   ├── papers_data.csv
│   ├── imdb_labelled.txt
│   ├── amazon_cells_labelled.txt
│   └── yelp_labelled.txt
├── notebooks/
│   ├── 01_sentiment_analysis_experiment.ipynb
│   └── 02_sentiment_analysis_v2.ipynb
├── src/
│   └── experiment_utils.py
└── results/
    ├── v2_results.csv
    ├── v2_lstm_seeds.csv
    ├── v2_ci.csv
    ├── v2_mcnemar.csv
    ├── v2_per_source.csv
    ├── v2_cv_results.csv
    ├── v2_hardware.csv
    ├── v2_duplicate_audit.csv
    ├── v2_error_analysis_hard_cases.csv
    ├── test_indices.csv
    ├── figure_coverage_audit.csv
    └── figures/
        └── fig_01_*.png ... fig_14_*.png
```

## Quick Start

```bash
pip install -r requirements.txt
jupyter notebook notebooks/02_sentiment_analysis_v2.ipynb
```

GloVe embeddings (`glove.6B.100d.txt`) are downloaded automatically on first run and excluded from git via `.gitignore`.
