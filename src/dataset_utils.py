import pandas as pd
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

from config import (
    PROCESSED_DATA_DIR,
    TEXT_COLUMN,
    LABEL_ID_COLUMN,
    MODEL_NAME,
    MAX_LENGTH,
)


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DATA_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DATA_DIR / "test.csv")

    return train_df, val_df, test_df


def validate_split_columns(df: pd.DataFrame) -> None:
    required_columns = {TEXT_COLUMN, LABEL_ID_COLUMN}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def dataframe_to_hf_dataset(df: pd.DataFrame) -> Dataset:
    validate_split_columns(df)

    dataset_df = df[[TEXT_COLUMN, LABEL_ID_COLUMN]].copy()
    dataset_df = dataset_df.rename(columns={LABEL_ID_COLUMN: "labels"})

    return Dataset.from_pandas(dataset_df, preserve_index=False)


def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_batch(batch, tokenizer):
    return tokenizer(
        batch[TEXT_COLUMN],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )


def build_tokenized_datasets() -> tuple[DatasetDict, AutoTokenizer]:
    train_df, val_df, test_df = load_splits()

    train_dataset = dataframe_to_hf_dataset(train_df)
    val_dataset = dataframe_to_hf_dataset(val_df)
    test_dataset = dataframe_to_hf_dataset(test_df)

    dataset_dict = DatasetDict(
        {
            "train": train_dataset,
            "validation": val_dataset,
            "test": test_dataset,
        }
    )

    tokenizer = load_tokenizer()

    tokenized_datasets = dataset_dict.map(
        lambda batch: tokenize_batch(batch, tokenizer),
        batched=True,
    )

    return tokenized_datasets, tokenizer