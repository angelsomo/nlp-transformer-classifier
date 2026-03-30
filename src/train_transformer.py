import json

import evaluate
from transformers import (
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from dataset_utils import build_tokenized_datasets
from config import (
    MODEL_NAME,
    MODELS_DIR,
    ARTIFACTS_DIR,
    NUM_EPOCHS,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
)

accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")


def load_label_mappings():
    with open(ARTIFACTS_DIR / "label2id.json", "r", encoding="utf-8") as f:
        label2id = json.load(f)

    with open(ARTIFACTS_DIR / "id2label.json", "r", encoding="utf-8") as f:
        id2label_raw = json.load(f)

    id2label = {int(k): v for k, v in id2label_raw.items()}
    return label2id, id2label


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)

    accuracy = accuracy_metric.compute(predictions=predictions, references=labels)
    macro_f1 = f1_metric.compute(
        predictions=predictions,
        references=labels,
        average="macro",
    )
    weighted_f1 = f1_metric.compute(
        predictions=predictions,
        references=labels,
        average="weighted",
    )

    return {
        "accuracy": accuracy["accuracy"],
        "macro_f1": macro_f1["f1"],
        "weighted_f1": weighted_f1["f1"],
    }


def main():
    print("Loading tokenized datasets...")
    tokenized_datasets, tokenizer = build_tokenized_datasets()

    print("Loading label mappings...")
    label2id, id2label = load_label_mappings()

    print("Loading model...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label2id),
        label2id=label2id,
        id2label=id2label,
    )

    output_dir = MODELS_DIR / "checkpoints"
    final_model_dir = MODELS_DIR / "final_model"

    training_args = TrainingArguments(
    output_dir=str(output_dir),
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_strategy="epoch",
    learning_rate=LEARNING_RATE,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=NUM_EPOCHS,
    weight_decay=WEIGHT_DECAY,
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    save_total_limit=2,
    report_to="none",
)

    trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    compute_metrics=compute_metrics,
)

    print("Starting training...")
    trainer.train()

    print("Saving final model...")
    final_model_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    print("Done.")
    print(f"Saved model to: {final_model_dir}")


if __name__ == "__main__":
    main()