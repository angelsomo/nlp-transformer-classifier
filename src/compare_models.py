import json
from pathlib import Path

import pandas as pd

from config import REPORTS_DIR


# --------------------------------------------------
# Option A: put your Phase 3.5 baseline metrics here
# --------------------------------------------------
BASELINE_METRICS = {
    "model_name": "tfidf_logistic_regression",
    "accuracy": 0.9980,
    "macro_f1": 0.9980,
    "weighted_f1": 0.9980,
}


# --------------------------------------------------
# Option B: if you have a JSON file, set the path here
# Example:
# BASELINE_METRICS_PATH = Path("C:/Projects/phase35/reports/metrics/best_model_metrics.json")
# --------------------------------------------------
BASELINE_METRICS_PATH = None


def load_transformer_metrics():
    transformer_metrics_path = REPORTS_DIR / "metrics" / "transformer_metrics.json"

    with open(transformer_metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    return {
        "model_name": "distilbert_transformer",
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
    }


def load_baseline_metrics():
    if BASELINE_METRICS_PATH is not None:
        with open(BASELINE_METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

        return {
            "model_name": metrics.get("model_name", "phase35_baseline"),
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        }

    missing = [k for k, v in BASELINE_METRICS.items() if k != "model_name" and v is None]
    if missing:
        raise ValueError(
            "Baseline metrics are missing. Either fill BASELINE_METRICS manually "
            "or set BASELINE_METRICS_PATH to a JSON file."
        )

    return BASELINE_METRICS


def build_comparison_dataframe(baseline_metrics, transformer_metrics):
    comparison_df = pd.DataFrame([baseline_metrics, transformer_metrics])

    comparison_df["accuracy"] = comparison_df["accuracy"].astype(float)
    comparison_df["macro_f1"] = comparison_df["macro_f1"].astype(float)
    comparison_df["weighted_f1"] = comparison_df["weighted_f1"].astype(float)

    return comparison_df


def build_delta_dataframe(baseline_metrics, transformer_metrics):
    return pd.DataFrame(
        [
            {
                "metric": "accuracy",
                "baseline": baseline_metrics["accuracy"],
                "transformer": transformer_metrics["accuracy"],
                "delta_transformer_minus_baseline": transformer_metrics["accuracy"] - baseline_metrics["accuracy"],
            },
            {
                "metric": "macro_f1",
                "baseline": baseline_metrics["macro_f1"],
                "transformer": transformer_metrics["macro_f1"],
                "delta_transformer_minus_baseline": transformer_metrics["macro_f1"] - baseline_metrics["macro_f1"],
            },
            {
                "metric": "weighted_f1",
                "baseline": baseline_metrics["weighted_f1"],
                "transformer": transformer_metrics["weighted_f1"],
                "delta_transformer_minus_baseline": transformer_metrics["weighted_f1"] - baseline_metrics["weighted_f1"],
            },
        ]
    )


def save_summary_text(baseline_metrics, transformer_metrics, output_path: Path):
    lines = []

    lines.append("# Model Comparison Summary")
    lines.append("")
    lines.append(f"Baseline model: {baseline_metrics['model_name']}")
    lines.append(f"Transformer model: {transformer_metrics['model_name']}")
    lines.append("")

    for metric in ["accuracy", "macro_f1", "weighted_f1"]:
        baseline_value = baseline_metrics[metric]
        transformer_value = transformer_metrics[metric]
        delta = transformer_value - baseline_value

        if delta > 0:
            verdict = "Transformer performed better"
        elif delta < 0:
            verdict = "Baseline performed better"
        else:
            verdict = "Models performed equally"

        lines.append(
            f"- {metric}: baseline={baseline_value:.4f}, "
            f"transformer={transformer_value:.4f}, "
            f"delta={delta:.4f} -> {verdict}"
        )

    lines.append("")
    lines.append("Note: Results should be interpreted in the context of a synthetic product-title dataset.")
    lines.append("Very high or perfect scores may indicate that the task is relatively clean and separable.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    comparison_dir = REPORTS_DIR / "metrics"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    print("Loading baseline metrics...")
    baseline_metrics = load_baseline_metrics()

    print("Loading transformer metrics...")
    transformer_metrics = load_transformer_metrics()

    print("Building comparison tables...")
    comparison_df = build_comparison_dataframe(baseline_metrics, transformer_metrics)
    delta_df = build_delta_dataframe(baseline_metrics, transformer_metrics)

    comparison_path = comparison_dir / "comparison_summary.csv"
    delta_path = comparison_dir / "baseline_vs_transformer_deltas.csv"
    summary_txt_path = comparison_dir / "comparison_summary.txt"

    comparison_df.to_csv(comparison_path, index=False)
    delta_df.to_csv(delta_path, index=False)
    save_summary_text(baseline_metrics, transformer_metrics, summary_txt_path)

    print("Done.")
    print(f"Saved comparison table to: {comparison_path}")
    print(f"Saved delta table to: {delta_path}")
    print(f"Saved summary text to: {summary_txt_path}")
    print("")
    print("Comparison preview:")
    print(comparison_df)
    print("")
    print("Delta preview:")
    print(delta_df)


if __name__ == "__main__":
    main()