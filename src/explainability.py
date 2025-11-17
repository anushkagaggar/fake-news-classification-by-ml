import pickle
import pandas as pd
import numpy as np

from sklearn.metrics import confusion_matrix

LABELS = [
    "barely-true",
    "false",
    "half-true",
    "mostly-true",
    "pants-fire",
    "true"
]

def load_model_vectorizer():
    with open("models/best_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("models/tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


def top_words_per_class(model, vectorizer, n=20):
    feature_names = vectorizer.get_feature_names_out()
    coefs = model.coef_

    class_top_words = {}

    for i, label in enumerate(LABELS):
        top_idx = np.argsort(coefs[i])[::-1][:n]
        top_features = [(feature_names[j], coefs[i][j]) for j in top_idx]
        class_top_words[label] = top_features

    return class_top_words


def misclassified_examples(model, vectorizer, df, n=10):
    X = vectorizer.transform(df["clean_text"])
    preds = model.predict(X)

    df["pred"] = preds
    wrong = df[df["pred"] != df["target"]]

    # Return n hardest examples
    return wrong.sample(min(n, len(wrong)))


def compute_confusion(model, vectorizer, df):
    X = vectorizer.transform(df["clean_text"])
    preds = model.predict(X)
    return confusion_matrix(df["target"], preds, labels=LABELS)


if __name__ == "__main__":
    print("Loading model + vectorizer...")
    model, vectorizer = load_model_vectorizer()

    print("\nLoading validation set...")
    df_val = pd.read_csv("data/processed/val.csv")

    print("\nTop predictive words per class:")
    df_val["clean_text"] = df_val["text"]
    top_words = top_words_per_class(model, vectorizer)
    for lbl, words in top_words.items():
        print(f"\n===== {lbl.upper()} =====")
        for w, s in words:
            print(f"{w}: {s:.4f}")

    print("\nMisclassified examples:")
    print(misclassified_examples(model, vectorizer, df_val, n=10))
