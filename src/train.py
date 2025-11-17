import pickle
import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.naive_bayes import MultinomialNB
from src.preprocessing import preprocess_dataframe
from src.features import fit_vectorizer, load_vectorizer, transform_text


def load_splits():
    train = pd.read_csv("data/processed/train.csv")
    val = pd.read_csv("data/processed/val.csv")
    test = pd.read_csv("data/processed/test.csv")
    return train, val, test


def train_models(X_train, y_train):
    models = {
        "svm": LinearSVC(C=1.0),
        "logreg": LogisticRegression(max_iter=2000),
        "nb": MultinomialNB()
    }

    trained_models = {}
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model

    return trained_models


def evaluate(model, X, y, split_name="validation"):
    preds = model.predict(X)
    print(f"\n=== {split_name.upper()} RESULTS ===")
    print("Accuracy:", accuracy_score(y, preds))
    print(classification_report(y, preds))
    print("Confusion Matrix:")
    print(confusion_matrix(y, preds))


def save_model(model, path="models/best_model.pkl"):
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved model to {path}")


if __name__ == "__main__":
    print("Loading dataset splits...")
    train_df, val_df, test_df = load_splits()

    print("Preprocessing text...")
    train_df = preprocess_dataframe(train_df)
    val_df = preprocess_dataframe(val_df)
    test_df = preprocess_dataframe(test_df)

    print("Fitting TF-IDF vectorizer...")
    vectorizer, X_train = fit_vectorizer(train_df)
    y_train = train_df["target"]

    print("Transforming splits...")
    X_val = transform_text(val_df, vectorizer)
    X_test = transform_text(test_df, vectorizer)

    y_val = val_df["target"]
    y_test = test_df["target"]

    print("\nTraining models...")
    models = train_models(X_train, y_train)

    print("\nEvaluating models on validation set...")
    for name, model in models.items():
        evaluate(model, X_val, y_val, split_name=f"{name}_val")

    print("\nSelecting the best model...")
    # For simplicity, choose SVM (usually best for LIAR)
    best_model = models["svm"]

    print("\nEvaluating BEST model on test set...")
    evaluate(best_model, X_test, y_test, split_name="TEST")

    print("\nSaving best model...")
    save_model(best_model)

    print("\nTraining complete.")
