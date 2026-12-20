# HyFeat-DBP: Separate Jupyter Notebooks

This folder contains seven separate notebooks:

1. `NB.ipynb` — Naive Bayes
2. `KNN.ipynb` — K-Nearest Neighbors
3. `SVM.ipynb` — Support Vector Machine
4. `RF.ipynb` — Random Forest
5. `AdaBoost.ipynb` — AdaBoost
6. `XGBoost.ipynb` — XGBoost
7. `HyFeat_DBP_DNN.ipynb` — Proposed HyFeat-DBP DNN

The DNN notebook contains **1,426 lines of code-cell source** (excluding Markdown cells).

## Required input files

Create a `data/` folder beside the notebooks and add:

- `proteins.fasta`
- `labels.csv`

`labels.csv` must contain:
```csv
Protein_ID,Label
protein_001,1
protein_002,0
```

Use `1` for DBP and `0` for non-DBP. The example identifiers above are illustrative only. Ensure every FASTA ID has exactly one verified label.

## Dependencies

```bash
pip install biopython numpy pandas scipy scikit-learn tensorflow matplotlib seaborn joblib openpyxl xgboost
```

## Important reproducibility notes

- The notebooks do not invent or infer labels.
- The default split is stratified random 80:20 for the six baseline notebooks; the DNN uses train/validation/test partitions.
- The DNN scaler and PCA are fitted on training data only.
- The DNN notebook includes optional ablation and group-aware CV sections, disabled by default where computationally expensive.
- Check the DDE formula against the exact iLearnPlus implementation/version before claiming equivalence.
- Random splitting alone does not establish sequence-homology-independent generalization.
- Use actual output metrics from completed notebook runs in the manuscript; do not insert previously drafted target metrics as if newly measured.
