import pandas as pd
import json
from sklearn.model_selection import train_test_split
from collections import Counter

from config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    ARTIFACTS_DIR,
    TEXT_COLUMN,
    LABEL_COLUMN,
    TEST_SIZE,
    VAL_SIZE,
    RANDOM_SEED,
)


def load_raw_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)

    # Basic validation
    if TEXT_COLUMN not in df.columns or LABEL_COLUMN not in df.columns:
        raise ValueError(f"Dataset must contain '{TEXT_COLUMN}' and '{LABEL_COLUMN}' columns")

    # Drop missing
    df = df.dropna(subset=[TEXT_COLUMN, LABEL_COLUMN])

    return df


def create_splits(df: pd.DataFrame):
    """
    Train / Val / Test split
    """

    train_df, test_df = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=df[LABEL_COLUMN],
    )

    train_df, val_df = train_test_split(
        train_df,
        test_size=VAL_SIZE,
        random_state=RANDOM_SEED,
        stratify=train_df[LABEL_COLUMN],
    )

    return train_df, val_df, test_df


def encode_labels(df: pd.DataFrame):
    """
    Convert string labels → integer IDs
    """

    unique_labels = sorted(df[LABEL_COLUMN].unique())

    label2id = {label: i for i, label in enumerate(unique_labels)}
    id2label = {i: label for label, i in label2id.items()}

    df["label_id"] = df[LABEL_COLUMN].map(label2id)

    return df, label2id, id2label


def save_splits(train_df, val_df, test_df):
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(PROCESSED_DATA_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DATA_DIR / "val.csv", index=False)
    test_df.to_csv(PROCESSED_DATA_DIR / "test.csv", index=False)


def save_label_mapping(label2id, id2label):
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(ARTIFACTS_DIR / "label2id.json", "w") as f:
        json.dump(label2id, f, indent=2)

    with open(ARTIFACTS_DIR / "id2label.json", "w") as f:
        json.dump(id2label, f, indent=2)


def save_class_distribution(df: pd.DataFrame):
    counts = Counter(df[LABEL_COLUMN])

    dist_df = pd.DataFrame(counts.items(), columns=["label", "count"])
    dist_df = dist_df.sort_values(by="count", ascending=False)

    dist_df.to_csv(ARTIFACTS_DIR / "class_distribution.csv", index=False)


def main():
    input_path = RAW_DATA_DIR / "synthetic_product_titles.csv"

    print("Loading data...")
    df = load_raw_data(input_path)

    print(f"Dataset size: {len(df)}")

    print("Creating splits...")
    train_df, val_df, test_df = create_splits(df)

    print("Encoding labels...")
    train_df, label2id, id2label = encode_labels(train_df)

    val_df["label_id"] = val_df[LABEL_COLUMN].map(label2id)
    test_df["label_id"] = test_df[LABEL_COLUMN].map(label2id)

    print("Saving outputs...")
    save_splits(train_df, val_df, test_df)
    save_label_mapping(label2id, id2label)
    save_class_distribution(df)

    print("Done.")


if __name__ == "__main__":
    main()