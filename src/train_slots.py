"""
Stage 2: Slot tagger.

Trains a per-token logistic regression classifier with simple context
features (current token, previous token, next token, position).f
Predicts BIO labels: O, B-ITEM, I-ITEM, B-ZONE, I-ZONE, B-QTY.
"""


from __future__ import annotations
import json
import pickle
from pathlib import Path
from typing import List, Dict

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline


DATA_PATH  = Path(__file__).parent.parent / "data" / "commands.jsonl"
MODEL_PATH = Path(__file__).parent.parent / "models" / "slot_tagger.pkl"


# ---------------------------------------------------------------------------
# Feature extractio
# ---------------------------------------------------------------------------

def token_features(tokens: List[str], i: int) -> Dict[str, str]:
    tok = tokens[i].lower()
    feats = {
        "tok":       tok,
        "is_digit":  tok.isdigit(),
        "prefix2":   tok[:2],
        "suffix2":   tok[-2:],
        "is_first":  i == 0,
        "is_last":   i == len(tokens) - 1,
        "prev_tok":  tokens[i - 1].lower() if i > 0 else "<S>",
        "next_tok":  tokens[i + 1].lower() if i < len(tokens) - 1 else "</S>",
    }

    return feats


def featurise(rows):
    """Flatten dataset into per-token feature dicts and labels."""
    X, y = [], []
    for row in rows:
        tokens = row["tokens"]
        labels = row["labels"]

        for i in range(len(tokens)):
            X.append(token_features(tokens, i))
            y.append(labels[i])

    return X, y


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def build_pipeline() -> Pipeline:

    return Pipeline([
        ("vec", DictVectorizer(sparse=True)),
        ("clf", LogisticRegression(
            max_iter=2000,
            C=2.0,
            class_weight="balanced",
        )),
    ])


def load_dataset(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def main():
    rows = load_dataset(DATA_PATH)

    train_rows, test_rows = train_test_split(
        rows, test_size=0.2, random_state=42,
    )

    X_train, y_train = featurise(train_rows)
    X_test,  y_test  = featurise(test_rows)

    print(f"Token-level dataset: {len(X_train)} train tokens, {len(X_test)} test tokens")

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)

    print(f"{'='*55}")
    print("  SLOT TAGGER  —  per-token report")
    print(f"{'='*55}")
    print(classification_report(y_test, y_pred, zero_division=0))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipe, f)
    print(f"Saved model to {MODEL_PATH}")

    # sentence-level samples
    print()
    print("Sentence-level predictions on test set (first 6):")

    for row in test_rows[:6]:
        toks = row["tokens"]
        feats = [token_features(toks, i) for i in range(len(toks))]
        preds = pipe.predict(feats)
        
        print(f"  text  : {row['text']}")
        print(f"  gold  : {row['labels']}")
        print(f"  pred  : {list(preds)}")
        print()


if __name__ == "__main__":
    main()
