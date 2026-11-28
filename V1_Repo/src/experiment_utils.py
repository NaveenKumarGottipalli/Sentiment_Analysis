"""Reusable helper functions for the sentiment analysis notebooks."""
import os
import re
import time
import pickle
import zipfile
import urllib.request
from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, mean_squared_error,
)

TOKEN_RE = r"[a-z0-9']+|[!?]"


def clean_text(text):
    text = str(text).lower().strip()
    return re.sub(r"\s+", " ", text)


def tokenize(text):
    return re.findall(TOKEN_RE, text)


def load_uci_data(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    files = {
        "imdb": "imdb_labelled.txt",
        "amazon": "amazon_cells_labelled.txt",
        "yelp": "yelp_labelled.txt",
    }
    if not all(os.path.exists(os.path.join(data_dir, f)) for f in files.values()):
        url = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"
        zip_path = os.path.join(data_dir, "uci_sentiment.zip")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                base = os.path.basename(member)
                if base in files.values():
                    with zf.open(member) as src, open(os.path.join(data_dir, base), "wb") as dst:
                        dst.write(src.read())
    rows = []
    for source, fname in files.items():
        with open(os.path.join(data_dir, fname), encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if "\t" in line:
                    sentence, label = line.rsplit("\t", 1)
                    rows.append({"text": sentence, "label": int(label), "source": source})
    return pd.DataFrame(rows)


def build_vocab(texts, max_words=10000):
    counts = Counter()
    for t in texts:
        counts.update(tokenize(t))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in counts.most_common(max_words - 2):
        vocab[word] = len(vocab)
    return vocab


def texts_to_padded(texts, vocab, max_len):
    arr = np.zeros((len(texts), max_len), dtype="int32")
    for i, t in enumerate(texts):
        ids = [vocab.get(w, 1) for w in tokenize(t)[:max_len]]
        if ids:
            arr[i, :len(ids)] = ids
    return arr


def eval_preds(y_true, y_pred, y_score):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "mse": mean_squared_error(y_true, y_score),
    }


def mcnemar_test(y_true, pred_a, pred_b):
    a_ok = (pred_a == y_true)
    b_ok = (pred_b == y_true)
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    if b + c == 0:
        return 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return float(1 - chi2.cdf(stat, df=1))
