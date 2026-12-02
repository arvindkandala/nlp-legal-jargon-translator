# Legal Text Simplification

## Summary
Developed an NLP pipeline for translating complex legal language into plain English using paired legal and simplified text, data preprocessing, and sequence-to-sequence model training, including fine-tuning BART.

## Data and methodology
The repository includes real and synthetic sentence pairs, scripts for constructing and combining datasets, filtering, and deduplication. The BART experiment uses `facebook/bart-base` with a maximum sequence length of 256 tokens. The script treats the first 600 rows as real examples, holds out 15% of those for testing, and combines the remaining real pairs with synthetic pairs before splitting training and validation data.

The training configuration specifies 30 epochs, batch size 8, learning rate 6e-5, weight decay, label smoothing, gradient clipping, and checkpoint selection by validation loss.

## Repository structure
- `finetune_bart.py`: BART fine-tuning
- `train_translator.py`, `train_translator_notb.py`: additional training scripts
- `evaluate_model.py`, `test_model.py`: evaluation and testing
- `csv_combiner.py`, `data_filterer.py`, `remove_duplicates.py`: data preparation
- `data/`, `scripts/`: paired examples and dataset construction
- `requirements.txt`: dependencies

## Evaluation and limitations
The real-example holdout is intended to evaluate generalization beyond synthetic training examples. Numerical performance is not reported here because it has not been verified. Simplification may omit or alter legally important meaning; this is a research prototype, not legal advice. Dataset provenance and redistribution permissions should be verified.

## Technologies
Python, PyTorch, Hugging Face Transformers, BART, pandas, scikit-learn.
