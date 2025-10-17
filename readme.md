# Product Price Regressor (DeBERTa-v3)

## 🎯 Project Overview

This project implements a deep learning regression model based on the **DeBERTa-v3-base** transformer architecture to predict product prices from raw catalog content. The primary objective was to minimize the Symmetric Mean Absolute Percentage Error (SMAPE) through rigorous, multi-phase fine-tuning on a large, real-world dataset.

The model was trained over **30 epochs** across three distinct phases to ensure full data utilization and optimal generalization performance.

---

## 🚀 Key Results & Performance Metrics

| Metric | Initial Training (Epoch 15) | Final Retraining (Epoch 30) | Improvement |
| :--- | :--- | :--- | :--- |
| **Best Validation SMAPE** | $0.4561$ ($45.61\%$) | **$0.2173$ ($21.73\%$)** | **>$2x$ Reduction in Error** |
| Final Training Loss (SMAPE) | $0.2747$ | $0.1873$ | - |
| Validation MAE | \$11.06 | - | - |
| GPU Utilized | Tesla P100-PCIE-16GB | Tesla P100-PCIE-16GB | - |

---

## 🧠 Technical Architecture & Methodology

### 1. Model Architecture

* **Base Model:** **DeBERTa-v3-base** (a transformer model known for superior performance in NLP tasks).
* **Head:** Custom **BERTRegressor** class featuring an $\ell_2$ pooling layer, a dropout layer (rate $0.1$), and a dense linear regression head with a ReLU activation function to ensure non-negative price predictions.
* **Total Parameters:** $\sim 184$ million ($183,832,321$).

### 2. Training Strategy (30 Epochs)

The model underwent three phases of iterative fine-tuning to stabilize learning and maximize data exposure:

| Phase | Epochs | Data Used | Goal |
| :--- | :--- | :--- | :--- |
| **Phase 1: Initial Fine-Tuning** | 15 | 60k Train / 15k Val | Establish baseline performance and prevent catastrophic forgetting. |
| **Phase 2: Full Data Retraining** | 7 | 75k (Full Training Set) | Ensure full data coverage and continued loss reduction. |
| **Phase 3: Final Optimization** | 8 | 74k Train / 1k Val | Final optimization and validation monitoring against a small holdout set. |

### 3. Deep Learning Techniques

* **Loss Function:** Custom **SMAPELoss** (Symmetric Mean Absolute Percentage Error), aligned with the competition evaluation metric.
* **Optimization:** **AdamW** optimizer ($\text{lr}=2\text{e-}5$, $\text{weight\_decay}=0.01$) with a linear learning rate scheduler and 10% warmup steps.
* **Efficiency & Stability:**
    * **Automatic Mixed Precision (AMP):** Utilized to accelerate training and reduce GPU memory consumption by performing operations in 16-bit floating-point (float16) precision where possible.
    * **Gradient Clipping ($\text{max\_norm}=1.0$):** Implemented to prevent the **exploding gradient problem**, ensuring stable weight updates throughout the training process.

---

## 🛠️ Project Structure (Notebooks)

| Notebook | Description | Training Epochs |
| :--- | :--- | :--- |
| `mod-curr (6).ipynb` | **Phase 1:** Initial fine-tuning with validation split and implementation of core model architecture, SMAPE loss, AMP, and early stopping. | 1-15 |
| `mod-curr-retrain (2).ipynb` | **Phase 2:** Retraining on the entire 75k training dataset to further decrease loss and maximize data exposure. | 16-22 |
| `model-retrain-three (1).ipynb` | **Phase 3:** Final retraining with a new, small validation split (74k/1k) to confirm generalization and achieve the final best SMAPE score. | 23-30 |