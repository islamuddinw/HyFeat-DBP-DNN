# HyFeat-DBP-DNN
A hybrid feature-based deep learning framework for DNA-binding protein prediction using GAAC, GDPC, DPC, and DDE descriptors, PCA-based dimensionality reduction, and a deep neural network classifier.
# HyFeat-DBP: Hybrid Feature-Based Deep Learning for DNA-Binding Protein Prediction

<p align="center">
  <b>HyFeat-DBP</b><br>
  A Hybrid Sequence and Evolutionary Feature-Based Deep Learning Framework for DNA-Binding Protein Identification
</p>

## Overview

HyFeat-DBP is a hybrid computational framework designed for the identification of DNA-binding proteins (DBPs) from protein sequences. The framework integrates multiple complementary protein-sequence descriptors with principal component analysis (PCA) and a deep neural network (DNN) classifier.

The proposed framework combines four feature extraction techniques:

1. **GAAC:** Grouped Amino Acid Composition.
2. **GDPC:** Grouped Dipeptide Composition.
3. **DPC:** Dipeptide Composition.
4. **DDE:** Dipeptide Deviation from Expected Mean.

The extracted descriptors are concatenated into an 830-dimensional hybrid feature representation. PCA is subsequently applied to reduce the dimensionality to 400 components before classification using the proposed deep neural network.

The repository also supports comparative evaluation using six conventional machine learning algorithms.

## Framework Architecture

The HyFeat-DBP workflow consists of the following stages:

```text
                 Protein Sequences
                         |
                         v
              Sequence Preprocessing
                         |
                         v
             Hybrid Feature Extraction
                         |
          +--------------+--------------+
          |              |              |
         GAAC           GDPC           DPC
          |              |              |
          +--------------+--------------+
                         |
                        DDE
                         |
                         v
             Feature Concatenation
                   830 Features
                         |
                         v
              Standardization
                         |
                         v
                 PCA Reduction
                   400 Features
                         |
                         v
              Deep Neural Network
                         |
                         v
              DBP Classification
                         |
                +--------+--------+
                |                 |
              DBP             Non-DBP
```

## Feature Representation

The framework extracts four complementary descriptors from each protein sequence.

| Feature descriptor | Description | Dimensions |
|---|---|---:|
| GAAC | Grouped amino acid composition | 5 |
| GDPC | Grouped dipeptide composition | 25 |
| DPC | Dipeptide composition | 400 |
| DDE | Dipeptide deviation from expected mean | 400 |
| **Hybrid representation** | **Concatenated feature vector** | **830** |

### 1. Grouped Amino Acid Composition (GAAC)

GAAC divides the 20 standard amino acids into five physicochemical groups.

| Group | Amino acids |
|---|---|
| G1 | GAVLMI |
| G2 | FYW |
| G3 | KRH |
| G4 | DE |
| G5 | STCPNQ |

The frequency of each group is calculated relative to the total sequence length.

### 2. Grouped Dipeptide Composition (GDPC)

GDPC calculates the frequencies of consecutive amino acid-group pairs. Five amino acid groups generate 25 possible ordered group pairs.

### 3. Dipeptide Composition (DPC)

DPC calculates the frequencies of all possible consecutive amino acid pairs.

For 20 standard amino acids:

\[
20 \times 20 = 400
\]

Therefore, DPC generates 400 features.

### 4. Dipeptide Deviation from Expected Mean (DDE)

DDE represents the standardized deviation between observed dipeptide frequencies and their theoretical expected frequencies. The expected frequencies are calculated using codon-degeneracy information.

**Implementation note:** The exact expected-value and variance conventions should be checked against the reference implementation used in the study before claiming exact software equivalence.

### Hybrid Feature Construction

The four descriptors are concatenated:

\[
F_{\mathrm{Hybrid}} =
F_{\mathrm{GAAC}} \oplus
F_{\mathrm{GDPC}} \oplus
F_{\mathrm{DPC}} \oplus
F_{\mathrm{DDE}}
\]

The resulting feature vector is:

\[
5+25+400+400=830
\]

## Proposed Deep Neural Network

The proposed HyFeat-DBP classifier uses PCA-reduced hybrid features.

### Network Architecture

```text
Input Layer: 400
       |
Dense Layer: 156
       |
Dropout: 0.40
       |
Dense Layer: 128
       |
Dense Layer: 64
       |
Dense Layer: 32
       |
Dense Layer: 16
       |
Dense Layer: 8
       |
Output Layer: 1
       |
Sigmoid Activation
       |
DBP / Non-DBP
```

### Hyperparameter Configuration

| Parameter | Configuration |
|---|---|
| Input dimensions | 400 |
| Hidden layers | 156, 128, 64, 32, 16, 8 |
| Output neurons | 1 |
| Hidden activation | ReLU |
| Output activation | Sigmoid |
| Dropout | 0.40 |
| L2 regularization | 0.001 |
| Kernel initializer | He Uniform |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Binary Cross-Entropy |
| Maximum epochs | 100 |
| Batch size | 16 |
| Random seed | 12345 |
| PCA components | 400 |
| Default classification threshold | 0.50 |

Early stopping and learning-rate reduction are included to help control overfitting during training.

## Comparative Machine Learning Models

Six conventional machine learning algorithms are included for comparative evaluation.

| No. | Algorithm | Abbreviation |
|---:|---|---|
| 1 | Naive Bayes | NB |
| 2 | K-Nearest Neighbors | KNN |
| 3 | Support Vector Machine | SVM |
| 4 | Random Forest | RF |
| 5 | Adaptive Boosting | AdaBoost |
| 6 | Extreme Gradient Boosting | XGBoost |
| 7 | Proposed Deep Neural Network | HyFeat-DBP |

## Repository Structure

```text
HyFeat-DBP-DNN/
│
├── README.md
├── requirements.txt
├── config.json
│
├── notebooks/
│   ├── NB.ipynb
│   ├── KNN.ipynb
│   ├── SVM.ipynb
│   ├── RF.ipynb
│   ├── AdaBoost.ipynb
│   ├── XGBoost.ipynb
│   └── HyFeat_DBP_DNN.ipynb
│
├── data/
│   ├── proteins.fasta
│   └── labels.csv
│
├── src/
│   ├── feature_extraction.py
│   ├── preprocessing.py
│   ├── model.py
│   └── evaluation.py
│
├── figures/
│
└── results/
```

The `data/`, `figures/`, and `results/` directories can be maintained locally and excluded from public version control when they contain restricted or unpublished material.

## Dataset Preparation

The framework accepts protein sequences in FASTA format.

### FASTA file

Example:

```text
>protein_001
MKWVTFISLLFLFSSAYS
>protein_002
MALWMRLLPLLALLALWG
```

These sequences are illustrative examples, not experimental dataset records.

### Label file

Prepare a CSV file named:

`labels.csv`

Required format:

```csv
Protein_ID,Label
protein_001,1
protein_002,0
```

Class definitions:

| Label | Class |
|---:|---|
| 1 | DNA-binding protein |
| 0 | Non-DNA-binding protein |

Every FASTA identifier must have exactly one corresponding verified label.

**Important:** The framework does not infer DBP or non-DBP labels from protein identifiers.

## Installation

### Requirements

- Python 3.8 or later
- Jupyter Notebook or JupyterLab
- NumPy
- Pandas
- Biopython
- Scikit-learn
- TensorFlow
- XGBoost
- Matplotlib
- Seaborn
- Joblib

### Install dependencies

```bash
pip install numpy pandas scipy biopython scikit-learn tensorflow xgboost matplotlib seaborn joblib openpyxl
```

### Clone the repository

```bash
git clone https://github.com/islamuddinw/HyFeat-DBP-DNN.git
```

### Navigate to the project directory

```bash
cd HyFeat-DBP-DNN
```

### Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the required notebook from the `notebooks/` directory.

## Running the Experiments

### Step 1: Prepare the dataset

Place the input files in the `data/` directory:

```text
data/
├── proteins.fasta
└── labels.csv
```

### Step 2: Extract hybrid features

Run the feature extraction cells in the notebook.

The framework extracts:

- 5 GAAC features
- 25 GDPC features
- 400 DPC features
- 400 DDE features

The final hybrid representation contains 830 features per protein sequence.

### Step 3: Preprocessing and dimensionality reduction

The preprocessing workflow includes:

1. Feature standardization.
2. PCA fitting on training data.
3. Transformation of validation and test data using the training-fitted PCA model.
4. Generation of 400-dimensional input vectors.

### Step 4: Train the proposed DNN

Open:

```text
notebooks/HyFeat_DBP_DNN.ipynb
```

Execute the notebook cells in order to train and evaluate the proposed model.

### Step 5: Evaluate conventional machine learning models

Run the following notebooks independently:

```text
NB.ipynb
KNN.ipynb
SVM.ipynb
RF.ipynb
AdaBoost.ipynb
XGBoost.ipynb
```

## Evaluation Metrics

The framework supports the following performance metrics:

| Metric | Abbreviation |
|---|---|
| Accuracy | ACC |
| Precision | PRE |
| Sensitivity | SN |
| Specificity | SP |
| F1-score | F1 |
| Matthews Correlation Coefficient | MCC |
| Area Under the ROC Curve | AUC |
| Area Under the Precision–Recall Curve | AUPRC |

The evaluation also generates:

- Confusion matrices
- ROC curves
- Precision–recall curves
- Training and validation loss plots
- Classification reports
- Prediction probability distributions

## Data Splitting and Reproducibility

The DNN notebook uses separate training, validation, and independent test partitions.

The default configuration uses:

- 80% training and validation data combined.
- 20% independent test data.
- A validation partition taken from the training and validation portion.

The random seed is set to 12345.

Scaling and PCA are fitted only on training data. The validation and test partitions are transformed using the fitted training objects.

For datasets containing homologous or related protein sequences, a similarity-aware or group-aware partitioning strategy is recommended to reduce potential data leakage.

## Results and Outputs

After successful execution, the DNN notebook saves the following outputs:

```text
outputs/
└── HyFeat_DBP_DNN/
    ├── HyFeat_DBP_DNN_final.keras
    ├── standard_scaler.joblib
    ├── pca_400.joblib
    ├── configuration.json
    ├── selected_threshold.json
    ├── training_history.csv
    ├── independent_test_metrics.csv
    ├── independent_test_predictions.csv
    ├── test_prediction_error_analysis.csv
    ├── data_audit.json
    └── run_manifest.json
```

These files support reproducibility, performance analysis, and subsequent model inspection.

## Scientific Reproducibility and Limitations

To support reliable experimental reporting:

1. Use verified protein class labels.
2. Document the dataset source and preprocessing procedures.
3. Confirm the feature extraction implementation.
4. Verify the DDE formula against the selected reference implementation.
5. Prevent information leakage during scaling and PCA.
6. Keep related protein sequences within the same partition when appropriate.
7. Report actual experimental results generated by the notebooks.
8. Perform external validation before making broad generalization claims.

The repository provides an experimental implementation. Performance values should be reported only after the corresponding experiments have been executed and verified.

## Future Work

Potential future extensions include:

- Protein language model embeddings.
- Transformer-based protein sequence representations.
- Explainable artificial intelligence for feature interpretation.
- Homology-aware independent validation.
- Distributed feature extraction using Apache Spark.
- Integration of evolutionary and structural protein information.
- External dataset validation.

## Author

**Islam Uddin**

Department of Computer Science

Research Area: Machine Learning, Deep Learning, Bioinformatics, and Computational Protein Analysis.

## Citation

If you use this framework in academic research, please cite the associated publication when it becomes available.

A suggested citation format can be added here after the manuscript publication details are finalized.

## License

This project is distributed under the MIT License, subject to the license file included in the repository.

## Acknowledgements

We acknowledge the developers of the open-source scientific computing libraries used in this project, including NumPy, Pandas, Biopython, Scikit-learn, TensorFlow, XGBoost, Matplotlib, and Seaborn.
