# Transformer-Based Product Title Classification

## Overview

This project builds a **modern NLP text classification system using transformer models** and compares it against classical TF-IDF approaches, like the one developed in my **retail-title-classifier** repo.

The task is to classify **product titles** (synthetic dataset simulating Greek retail products in English) into predefined categories.

---

## Objectives

- Apply a transformer-based model (DistilBERT) to text classification
- Compare performance against classical NLP methods (TF-IDF + Logistic Regression)
- Evaluate trade-offs between:
  - performance
  - complexity
  - interpretability
  - computational cost

---

## Approaches Compared

### 1. Classical NLP (retail-title-classifier repo)
- TF-IDF vectorization
- Logistic Regression / Naive Bayes
- Sparse lexical features

### 2. Transformer-based NLP (this repo)
- DistilBERT (`distilbert-base-uncased`)
- Tokenization + contextual embeddings
- Fine-tuning on labeled dataset

---

## Pipeline

Raw Data  
→ Data Preparation (splits + label encoding)  
→ Tokenization (DistilBERT tokenizer)  
→ Model Training (fine-tuning)  
→ Evaluation (test set)  
→ Model Comparison  

---

## Results

| Model | Accuracy | Macro F1 | Weighted F1 |
|------|--------|---------|-------------|
| TF-IDF (LogReg) | 0.9980 | 0.9980 | 0.9980 |
| DistilBERT | 1.0000 | 1.0000 | 1.0000 |

### Key Insight

Transformer models achieved slightly higher performance, but the improvement was **marginal**.

---

## Interpretation

- Product titles are **short, structured, and keyword-driven**
- Classical TF-IDF models already capture most of the signal
- Transformers add:
  - contextual understanding
  - robustness to variation
- But at the cost of:
  - higher computational complexity
  - lower interpretability

In this task, **model simplicity vs performance trade-off is critical**

---

## Trade-offs

| Aspect | TF-IDF | Transformer |
|------|--------|-------------|
| Performance | Very high | Slightly higher |
| Training cost | Low | Moderate |
| Inference cost | Low | Higher |
| Interpretability | High | Low |
| Setup complexity | Low | Higher |

---

## Key Takeaways

- Modern NLP models are not always necessary for structured tasks
- Classical methods can remain highly competitive
- Model choice should be driven by:
  - data characteristics
  - business constraints
  - scalability requirements

---

## Project Structure

- `src/` → training, evaluation, comparison scripts  
- `data/` → processed datasets and label mappings  
- `models/` → saved transformer model  
- `reports/` → metrics, classification reports, error analysis  

---

## How to Run

```bash
# 1. Prepare data
python src/data_prep.py

# 2. Train transformer
python src/train_transformer.py

# 3. Evaluate
python src/evaluate_transformer.py

# 4. Compare with baseline
python src/compare_models.py
```

---

### Notes: 
- The dataset is synthetic and designed to simulate real product-title classification problems. Results should be interpreted accordingly
- Model weights are not included due to size constraints. Run the training script to reproduce results