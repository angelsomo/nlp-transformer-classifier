import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer

from config import (
    MODELS_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
    TEXT_COLUMN,
    LABEL_COLUMN,
    LABEL_ID_COLUMN,
)
from dataset_utils import dataframe_to_hf_dataset, tokenize_batch


def load_label_mappings():
    artifacts_dir = Path(__file__).resolve().parent.parent / "data" / "artifacts"

    with open(artifacts_dir / "label2id.json", "r", encoding="utf-8") as f:
        label2id = json.load(f)

    with open(artifacts_dir / "id2label.json", "r", encoding="utf-8") as f:
        id2label_raw = json.load(f)

    id2label = {int(k): v for k, v in id2label_raw.items()}
    return label2id, id2label


def load_test_dataframe() -> pd.DataFrame:
    test_path = PROCESSED_DATA_DIR / "test.csv"
    df = pd.read_csv(test_path)

    required_columns = {TEXT_COLUMN, LABEL_COLUMN, LABEL_ID_COLUMN}
    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns in test set: {missing}")

    return df


def build_test_dataset(test_df: pd.DataFrame, tokenizer):
    test_dataset = dataframe_to_hf_dataset(test_df)

    tokenized_test_dataset = test_dataset.map(
        lambda batch: tokenize_batch(batch, tokenizer),
        batched=True,
    )

    return tokenized_test_dataset


def compute_metrics_from_predictions(y_true, y_pred):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
    }
    return metrics


def save_json(data: dict, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main():
    final_model_dir = MODELS_DIR / "final_model"
    metrics_dir = REPORTS_DIR / "metrics"
    error_analysis_dir = REPORTS_DIR / "error_analysis"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    error_analysis_dir.mkdir(parents=True, exist_ok=True)

    print("Loading label mappings...")
    label2id, id2label = load_label_mappings()

    print("Loading test data...")
    test_df = load_test_dataframe()

    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(final_model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(final_model_dir)

    print("Building tokenized test dataset...")
    tokenized_test_dataset = build_test_dataset(test_df, tokenizer)

    trainer = Trainer(model=model)

    print("Running predictions on test set...")
    predictions_output = trainer.predict(tokenized_test_dataset)

    logits = predictions_output.predictions
    y_pred = np.argmax(logits, axis=1)
    y_true = test_df[LABEL_ID_COLUMN].to_numpy()

    print("Computing metrics...")
    metrics = compute_metrics_from_predictions(y_true, y_pred)

    metrics_path = metrics_dir / "transformer_metrics.json"
    save_json(metrics, metrics_path)

    print("Building classification report...")
    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=[id2label[i] for i in sorted(id2label.keys())],
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).transpose()
    report_df.to_csv(metrics_dir / "transformer_classification_report.csv", index=True)

    print("Saving predictions and errors...")
    results_df = test_df.copy()
    results_df["predicted_label_id"] = y_pred
    results_df["predicted_label"] = results_df["predicted_label_id"].map(id2label)
    results_df["correct"] = results_df[LABEL_ID_COLUMN] == results_df["predicted_label_id"]

    results_df.to_csv(error_analysis_dir / "transformer_test_predictions.csv", index=False)

    errors_df = results_df[~results_df["correct"]].copy()
    errors_df.to_csv(error_analysis_dir / "transformer_errors.csv", index=False)

    print("Done.")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Number of test errors: {len(errors_df)}")
    print("Test metrics:")
    for metric_name, value in metrics.items():
        print(f"  {metric_name}: {value:.4f}")


if __name__ == "__main__":
    main()