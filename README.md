# DistilBERT Emotion Classifier

An end-to-end NLP pipeline for multi-class text emotion classification, fine-tuning `distilbert-base-uncased` on the `AdamCodd/emotion-balanced` dataset. 

This repository serves as an experimentation sandbox for robust transformer fine-tuning, focusing on clean data collation, custom evaluation metrics, and inference pipeline construction. 

## Model Performance
The model was trained for 2 epochs to classify text into 6 distinct emotional states: `sadness`, `joy`, `love`, `anger`, `fear`, and `surprise`.

* **Test Set Accuracy:** **94.00%**
* **Validation Loss:** 0.1998
* **Training Loss:** 0.1695

## Technical Architecture
* **Model:** `distilbert-base-uncased` (Chosen for an optimal balance of inference speed and classification accuracy).
* **Frameworks:** PyTorch, Hugging Face `transformers`, `datasets`, `evaluate`.
* **Preprocessing:** Dynamic padding via `DataCollatorWithPadding` for memory-efficient batching.
* **Trainer Config:** AdamW optimizer, learning rate `2e-5`, weight decay `0.01`, with evaluation mapped to training epochs.
