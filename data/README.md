# Data Folder

This folder holds the small text datasets and the literature comparison table:

- `imdb_labelled.txt`, `amazon_cells_labelled.txt`, `yelp_labelled.txt`:
  UCI Sentiment Labelled Sentences dataset (Kotzias et al., 2015), 1,000 sentences per source (3,000 total).
  Source: https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences
- `papers_data.csv`:
  Long-format table containing all figures and tables extracted from the six reference papers (P1-P6).
  Every row includes `paper_id`, `citation`, `doi_url`, `source_type`, `source_location`, and `metric_status` (`reported`, `derived`, or `not_reported`).
- Pre-trained GloVe embeddings (`glove.6B.100d.txt`, ~860 MB zip) are excluded via `.gitignore` and downloaded automatically when the notebook runs.
