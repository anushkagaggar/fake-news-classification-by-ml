import os
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_vectorizer():
    """
    Creates a TF-IDF vectorizer for:
    - unigrams + bigrams
    - sublinear TF scaling (log normalization)
    - 50k max features
    """
    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )
    return vectorizer


def fit_vectorizer(train_df, save_path="models/tfidf_vectorizer.pkl"):
    """
    Fits the TF-IDF vectorizer ONLY on train data (no leakage).
    Saves the vectorizer.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    vectorizer = build_tfidf_vectorizer()
    X_train = vectorizer.fit_transform(train_df["clean_text"])

    with open(save_path, "wb") as f:
        pickle.dump(vectorizer, f)

    return vectorizer, X_train


def load_vectorizer(path="models/tfidf_vectorizer.pkl"):
    """
    Loads a saved TF-IDF vectorizer for inference.
    """
    with open(path, "rb") as f:
        return pickle.load(f)


def transform_text(df, vectorizer):
    """
    Transforms text into TF-IDF vectors using the fitted vectorizer.
    Works for train/val/test.
    """
    return vectorizer.transform(df["clean_text"])
