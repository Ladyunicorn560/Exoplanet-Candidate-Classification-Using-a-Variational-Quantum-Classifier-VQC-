# Exoplanet Candidate Classification Using a Variational Quantum Classifier (VQC)

This project classifies Kepler Objects of Interest (KOI) into **Exoplanet Candidates** vs. **False Positives** using a 4-qubit Variational Quantum Classifier (VQC) implemented in Qiskit, and compares its performance against classical machine learning baselines (SVM and Logistic Regression).

## Workflow (`QC_Prac.ipynb`)

1. **Dataset & Preprocessing**:
   - Fetches the NASA Exoplanet Archive KOI cumulative table (`9,564` rows).
   - Filters to binary labels (`CANDIDATE` vs. `FALSE POSITIVE`), drops missing values (`6,455` samples remaining), and applies `np.log1p` to skewed features.
   - Uses `mutual_info_classif` on the training split to select the top 4 features (`koi_model_snr`, `koi_prad`, `koi_depth`, `koi_period`) for 4-qubit encoding.
   - Creates balanced train (`200` samples) and test (`300` samples) sets scaled to `[0, π]` via `MinMaxScaler`.

2. **Quantum Circuit & Training**:
   - **Feature Map**: 4-qubit `RY` angle encoding (`AngleEncoding`).
   - **Ansatz**: `RealAmplitudes(4, reps=2)` with 12 trainable parameters.
   - **Optimization**: `VQC` with Qiskit `Sampler`, cross-entropy loss, and `COBYLA` (`maxiter=100`).

3. **Evaluation Results (Test Set, 300 samples)**:

   | Model | Accuracy | Precision | Recall | F1 |
   | :--- | :---: | :---: | :---: | :---: |
   | **VQC** | 0.737 | 0.684 | 0.880 | 0.770 |
   | **SVM (RBF)** | 0.753 | 0.696 | 0.900 | 0.785 |
   | **Logistic Regression** | 0.717 | 0.668 | 0.860 | 0.752 |

## Requirements

```bash
pip install "qiskit>=1.2,<2.0" "qiskit-machine-learning>=0.8,<0.9" qiskit-algorithms qiskit-aer scikit-learn pandas matplotlib pylatexenc
```
