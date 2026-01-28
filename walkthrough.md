# Fraud Detection Model Walkthrough

This document explains the technical details of the implementation.

## 1. Data Preprocessing (`src/data_preprocessing.py`)

We transform raw transaction data into sequences suitable for a Transformer.

### Feature Engineering
- **Cyclical Encoding**: We convert `hour` (0-23) into two features: $\sin(2\pi h/24)$ and $\cos(2\pi h/24)$. This ensures that 23:00 and 01:00 are close in vector space.
- **Log Transform**: Transaction amounts vary wildly. We use `log(amount + 1)` and then Standard Scaling to normalize distribution.
- **Label Encoding**: We convert strings (Merchant, City) into integers. **Crucially**, we shift all IDs by +1, reserving ID `0` for Padding.

### Sequence Generation
We group transactions by User (`cc_num`) and sort by time. We slice these histories into fixed-length windows (e.g., 32 transactions).
- **Padding**: If a user has fewer than 32 transactions, we pad with zeros.

## 2. Model Architecture (`src/model.py`)

The model is a **Transformer Encoder** adapted for tabular data.

### Input Layer (Fusion)
Unlike NLP where inputs are just words, we have multiple types of data.
1.  **Categorical**: Each feature (Merchant, Job) has its own `nn.Embedding`.
2.  **Numerical**: All numerical features are passed through a `nn.Linear` projection.
3.  **Fusion**: We concatenate all embeddings and project them to `d_model` (128).
4.  **Positional**: We add sine/cosine positional encodings so the model knows the order of transactions.

### Transformer Backbone
A standard stack of Transformer Encoder layers (Self-Attention + FeedForward). It allows every transaction to attend to every other transaction in the window.

## 3. Training Strategy (`src/train.py`)

### Phase 1: Self-Supervised Pre-training (SSL)
- **Goal**: Learn user behavior patterns without using fraud labels.
- **Task**: **Masked Transaction Modeling**.
    - We randomly mask 15% of transactions.
    - **Categorical Loss**: CrossEntropy (Model tries to guess the Merchant ID).
    - **Numerical Loss**: MSE (Model tries to guess the Amount).
- **Outcome**: The model learns that "Gas Station" often follows "Supermarket" on weekends.

### Phase 2: Supervised Fine-tuning
- **Goal**: Detect Fraud.
- **Task**: Binary Classification.
- **Loss**: **Weighted BCE**. We penalize missing a Fraud (Class 1) much more than misclassifying a Normal (Class 0) transaction, to handle the massive class imbalance.
- **Input**: We feed the *same* sequences, but now the model outputs a probability of fraud using the features learned in Phase 1.
