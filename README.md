# Self-Supervised Fraud Detection with Transformers

## Overview
This project implements a state-of-the-art **Fraud Detection System** using a **Transformer-based architecture**. It treats financial transactions as a sequence data problem, similar to Natural Language Processing (NLP). 

The model is designed to handle:
*   **Sequential Patterns**: Detecting fraud based on the history of user behavior (e.g., rapid-fire transactions).
*   **Time Awareness**: Using `Time2Vec` to learn periodic and linear time patterns.
*   **Extreme Class Imbalance**: Utilizing `Focal Loss` to focus training on rare fraud cases.
*   **User/Merchant Profiling**: Combining static user data with dynamic transaction history.

## Key Features

### 1. Advanced Time Encoding (`Time2Vec`)
Instead of just raw timestamps, we use a learnable vector representation for time intervals (`time_delta`). This allows the model to "understand" concepts like "rapid succession" or "periodicity" (e.g., recurring weekly payments).

### 2. Full-Sequence User History
Data is processed per User (`cc_num`). The model sees the entire available history of a user (up to 2048 recent transactions) in a single pass, enabling deep long-term dependency learning via Self-Attention.

### 3. Data-Efficient Training (Two-Stage)
*   **Stage 1: Self-Supervised Pre-training (SSL)**: The model learns to reconstruct masked transaction details (like Merchant or Amount) without needing fraud labels. This teaches it the "grammar" of normal spending. The stage employs encoder-only (bidirectional view) with 'masking transaction' step for learning **customer-specfic** behaviour (will be updated if there is a way to **system-centric** learning (I am testing some methods hehe!!!)).
*   **Stage 2: Supervised Fine-Tuning (SFT)**: The pre-trained encoder is utilized to detect fraud, trained with **Focal Loss** to handle the <1% fraud rate.

## Setup & Usage

### Prerequisites
*   Python 3.9+
*   PyTorch
*   Pandas, NumPy, Scikit-Learn

### 1. Data Processing
Converts raw CSV into user-grouped sequences with calculated time deltas.
```bash
python src/data_preprocessing.py
```
*Output*: `data/processed/sequences.pkl`

### 2. Training
Runs both SSL and SFT stages.
```bash
python src/train.py
```
*   **SSL**: Minimizes Reconstruction Loss.
*   **SFT**: Minimizes Focal Loss (Fraud Detection).

## Directory Structure
*   `src/data_preprocessing.py`: Feature engineering, time_delta calc, sequence generation.
*   `src/dataset.py`: PyTorch Dataset classes for SSL (Masking) and SFT.
*   `src/model.py`: Transformer architecture, Time2Vec, and Fusion Layer.
*   `src/train.py`: Training loops, Focal Loss implementation.
