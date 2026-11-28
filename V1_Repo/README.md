# Sentiment Analysis: Naive Bayes vs Linear SVM vs LSTM

Empirical comparison of four sentiment classifiers on the UCI Sentiment Labelled Sentences dataset (3,000 sentences across IMDb, Amazon, and Yelp), benchmarked against six published reference papers (P1-P6).

## Models Compared

- **Multinomial Naive Bayes** (TF-IDF unigrams + bigrams)
- **Linear SVM** (TF-IDF unigrams + bigrams)
- **LSTM (learned embeddings)** (64-dim embeddings, 64 units)
- **LSTM (GloVe embeddings)** (100-dim GloVe 6B, 64 units)

## Main Results (80/20 Stratified Split, n_test = 600)

| model | accuracy | precision | recall | f1 | roc_auc | mse | total_time_s | model_size_kb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NB | 0.8317 | 0.8467 | 0.8100 | 0.8279 | 0.9007 | 0.1706 | 0.0083 | 814.8213 |
| SVM | 0.8383 | 0.8691 | 0.7967 | 0.8313 | 0.9129 | 0.1817 | 0.0142 | 204.1553 |
| LSTM (learned) | 0.8067 | 0.8151 | 0.7933 | 0.8041 | 0.8746 | 0.1425 | 28.0970 | 1447.5039 |
| LSTM (GloVe) | 0.8317 | 0.8024 | 0.8800 | 0.8394 | 0.9214 | 0.1174 | 11.5876 | 2225.0195 |

## Key Visualisations

![Binary Accuracy Comparison](results/figures/fig_02a_compare_accuracy.png)

![Metric Coverage Across Papers](results/figures/fig_01_metric_coverage.png)

All 45 figures and tables across the six reference papers (P1-P6) are represented and verified in `results/figure_coverage_audit.csv` (0 unrepresented).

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
│   └── 01_sentiment_analysis_experiment.ipynb
├── src/
│   └── experiment_utils.py
└── results/
    ├── experiment_results.csv
    ├── per_source_results.csv
    ├── bootstrap_ci.csv
    ├── mcnemar_tests.csv
    ├── figure_coverage_audit.csv
    └── figures/
        └── fig_01_*.png ... fig_13_*.png
```

## Quick Start

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_sentiment_analysis_experiment.ipynb
```

GloVe embeddings (`glove.6B.100d.txt`) are downloaded automatically on first run and excluded from git via `.gitignore`.
