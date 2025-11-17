import re
import spacy
import pandas as pd

# Load small spaCy English model
nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])


def clean_text(text):
    """
    Basic cleaning: lowercase, remove HTML, URLs, punctuation, numbers.
    """
    text = text.lower()
    text = re.sub(r"<.*?>", " ", text)              # remove HTML tags
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)   # remove URLs
    text = re.sub(r"[^a-zA-Z\s]", " ", text)        # keep only letters
    text = re.sub(r"\s+", " ", text).strip()        # clean extra spaces
    return text


def lemmatize_text(text):
    """
    Lemmatizes text using spaCy, removes stopwords.
    """
    doc = nlp(text)
    tokens = [
        token.lemma_
        for token in doc
        if not token.is_stop
        and token.is_alpha
        and len(token) > 2
    ]
    return " ".join(tokens)


def preprocess_text(text):
    """
    Full preprocessing pipeline for one string.
    """
    cleaned = clean_text(text)
    lemmatized = lemmatize_text(cleaned)
    return lemmatized


def preprocess_dataframe(df):
    """
    Applies preprocessing to the entire dataset.
    Creates a new column 'clean_text' with processed text.
    """
    df["clean_text"] = df["text"].apply(preprocess_text)
    return df
