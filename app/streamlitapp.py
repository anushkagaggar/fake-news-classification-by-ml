import sys, os
# Add project root to Python path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT_DIR)
import streamlit as st
import pickle
import pandas as pd
from src.preprocessing import preprocess_text
from src.features import load_vectorizer

LABELS = [
    "barely-true",
    "false",
    "half-true",
    "mostly-true",
    "pants-fire",
    "true"
]

@st.cache_resource
def load_model():
    with open("models/best_model.pkl", "rb") as f:
        model = pickle.load(f)
    vectorizer = load_vectorizer("models/tfidf_vectorizer.pkl")
    return model, vectorizer


def classify_claim(text, model, vectorizer):
    clean = preprocess_text(text)
    X = vectorizer.transform([clean])
    pred = model.predict(X)[0]
    return pred


def classify_dataframe(df, model, vectorizer):
    df["clean_text"] = df["Statement"].apply(preprocess_text)
    X = vectorizer.transform(df["clean_text"])
    df["Prediction"] = model.predict(X)
    return df


def main():
    st.title("Fake News Classifier (LIAR Dataset)")
    st.write("Predict truthfulness of political statements.")

    model, vectorizer = load_model()

    st.header("Single Text Prediction")
    
    user_input = st.text_area("Enter a political claim:")
    if st.button("Predict"):
        if user_input.strip():
            pred = classify_claim(user_input, model, vectorizer)
            st.success(f"**Prediction:** {pred}")
        else:
            st.warning("Please enter a statement.")

    st.header("Bulk Prediction (Upload CSV)")
    st.write("CSV should contain a column named **Statement**.")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)

        if "Statement" not in df.columns:
            st.error("CSV must contain a 'Statement' column.")
        else:
            result_df = classify_dataframe(df, model, vectorizer)
            st.write(result_df)

            csv = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Predictions CSV",
                data=csv,
                file_name="predictions.csv",
                mime="text/csv"
            )


if __name__ == "__main__":
    main()
