"""
Stage 2: Intent classifier.

Trains a logistic regression model with TF-IDF features over the
synthetic dataset, then evaluates on a held-out split.
"""
from pathlib import Path
import json
from __future__ import annotations

import pickle


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline


DATA_PATH  = Path(__file__).parent.parent / "data" / "commands.jsonl"
MODEL_PATH = Path(__file__).parent.parent / "models" / "intent_clf.pkl"


def load_dataset(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            lowercase=True,
            min_df=1,
            analyzer="word",
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=2.0,
            class_weight="balanced",
        )),
    ])


def main():
    rows = load_dataset(DATA_PATH)
    texts   = [r["text"]   for r in rows]
    intents = [r["intent"] for r in rows]

    X_train, X_test, y_train, y_test = train_test_split(
        texts, intents,
        test_size=0.2,
        random_state=42,
        stratify=intents,
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"{'='*55}")
    print(f"  INTENT CLASSIFIER  —  test accuracy: {acc:.3f}")
    print(f"{'='*55}")
    print()

    print(classification_report(y_test, y_pred, zero_division=0))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipe, f)
    print(f"Saved model to {MODEL_PATH}")

    # quick sanity test on novel paraphrases
    print()
    print("Sanity checks on out-of-dataset paraphrases:")

    samples = [
        "i wanna go to the woods",
        "please chop down the pine tree",
        "could you craft me a bed",
        "lemme eat something",
        "fight that monster now",
        "what stuff do i have",
        "drop two stones",
    ]
    for s in samples:
        pred = pipe.predict([s])[0]

        print(f"  {s:<45} -> {pred}")


if __name__ == "__main__":
    main()
