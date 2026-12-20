"""Leakage-aware data loading and preprocessing utilities."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from feature_extraction import extract_feature_table

def load_labeled_dataset(fasta_path, labels_path, feature_csv=None):
    labels = pd.read_csv(labels_path)
    required = {"Protein_ID", "Label"}
    if not required.issubset(labels.columns):
        raise ValueError("labels.csv must contain Protein_ID and Label.")
    if labels["Protein_ID"].duplicated().any():
        raise ValueError("Duplicate IDs in labels.csv.")
    if feature_csv and Path(feature_csv).exists():
        features = pd.read_csv(feature_csv)
    else:
        features = extract_feature_table(fasta_path, feature_csv)
    merged = features.merge(labels[["Protein_ID", "Label"]],
                            on="Protein_ID", how="inner", validate="one_to_one")
    if len(merged) != len(features) or len(merged) != len(labels):
        raise ValueError("FASTA feature IDs and label IDs must match exactly.")
    y = merged["Label"].astype(int).to_numpy()
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Labels must include both 0 and 1.")
    metadata = merged[["Protein_ID", "Length"]].copy()
    columns = [c for c in merged.columns if c not in {"Protein_ID", "Length", "Label"}]
    X = merged[columns].to_numpy(dtype=float)
    if X.shape[1] != 830 or not np.isfinite(X).all():
        raise ValueError("Feature matrix must be finite and have 830 columns.")
    return X, y, metadata, columns

def stratified_train_validation_test_split(X, y, seed=12345,
                                           test_size=0.20,
                                           validation_fraction_of_trainval=0.1875):
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=validation_fraction_of_trainval,
        random_state=seed, stratify=y_trainval
    )
    return X_train, X_val, X_test, y_train, y_val, y_test

def fit_training_preprocessing(X_train, X_validation, X_test, n_components=400, seed=12345):
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(X_train)
    validation_scaled = scaler.transform(X_validation)
    test_scaled = scaler.transform(X_test)
    pca = PCA(n_components=n_components, random_state=seed)
    train_pca = pca.fit_transform(train_scaled)
    validation_pca = pca.transform(validation_scaled)
    test_pca = pca.transform(test_scaled)
    return train_pca, validation_pca, test_pca, scaler, pca
