import os
import pandas as pd
from sklearn.model_selection import train_test_split

def download_liar_dataset(save_path="data/raw/liar.csv"):
    """
    Loads LIAR dataset from local UCSB TSV files.
    Combines train, test, valid splits into one CSV.
    """
    print("Loading LIAR dataset from local UCSB files...")

    train_path = "data/raw/train.tsv"
    val_path   = "data/raw/valid.tsv"
    test_path  = "data/raw/test.tsv"

    for p in [train_path, val_path, test_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing file: {p}")

    # Correct UCSB LIAR column names
    colnames = [
        "id", "label", "statement", "subject", "speaker", "speaker_job",
        "state_info", "party", "barely_true_ct", "false_ct", "half_true_ct",
        "mostly_true_ct", "pants_on_fire_ct", "context"
    ]

    train = pd.read_csv(train_path, sep="\t", names=colnames)
    val   = pd.read_csv(val_path,   sep="\t", names=colnames)
    test  = pd.read_csv(test_path,  sep="\t", names=colnames)

    df = pd.concat([train, val, test], ignore_index=True)
    df.to_csv(save_path, index=False)

    print(f"Merged dataset saved to {save_path}")
    return df



def load_raw_dataset(path="data/raw/liar.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}. Run script first.")
    return pd.read_csv(path)


def preprocess_core(df):
    df = df.rename(columns={"label": "target", "statement": "text"})
    df = df[["text", "target"]]
    df = df.dropna(subset=["text", "target"])
    df = df[df["text"].str.strip() != ""]
    df.reset_index(drop=True, inplace=True)
    return df


def split_dataset(df, save_dir="data/processed"):
    os.makedirs(save_dir, exist_ok=True)

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["target"], random_state=42
    )

    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["target"], random_state=42
    )

    train_df.to_csv(f"{save_dir}/train.csv", index=False)
    val_df.to_csv(f"{save_dir}/val.csv", index=False)
    test_df.to_csv(f"{save_dir}/test.csv", index=False)

    print(f"Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")
    print(f"Saved splits in: {save_dir}")


if __name__ == "__main__":
    df_raw = download_liar_dataset()
    df_clean = preprocess_core(df_raw)
    split_dataset(df_clean)
    print("Dataset preparation completed successfully.")
