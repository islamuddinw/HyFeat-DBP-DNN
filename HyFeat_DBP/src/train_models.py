"""Train conventional baselines and the proposed HyFeat-DBP DNN."""
from __future__ import annotations
import argparse, json, os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, matthews_corrcoef, roc_auc_score,
                             confusion_matrix)
from xgboost import XGBClassifier
from evaluate import metric_row

def build_dnn(input_dim, seed=12345):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=(input_dim,))])
    for units, idx in zip([156,128,64,32,16,8], range(6)):
        model.add(tf.keras.layers.Dense(
            units, activation="relu",
            kernel_initializer="he_uniform",
            kernel_regularizer=tf.keras.regularizers.l2(0.001)))
        if idx == 0:
            model.add(tf.keras.layers.Dropout(0.40))
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--test-size", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=12345)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    features = pd.read_csv(args.features)
    labels = pd.read_csv(args.labels)
    if not {"Protein_ID", "Label"}.issubset(labels.columns):
        raise SystemExit("labels.csv must contain Protein_ID and Label columns.")
    data = features.merge(labels[["Protein_ID","Label"]], on="Protein_ID", validate="one_to_one")
    if len(data) != len(features):
        raise SystemExit("Some feature records have no matching label.")
    if set(data["Label"].unique()) != {0,1}:
        raise SystemExit("Labels must be binary 0/1 and both classes must be present.")

    # Use only the 830 descriptor columns; exclude ID and sequence length metadata.
    feat_cols = [c for c in data.columns if c.startswith(("GAAC_", "GDPC_", "DPC_", "DDE_"))]
    if len(feat_cols) != 830:
        raise SystemExit(f"Expected 830 descriptor columns, found {len(feat_cols)}.")
    X = data[feat_cols].to_numpy(dtype=np.float32)
    y = data["Label"].to_numpy(dtype=int)
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, data["Protein_ID"].to_numpy(), test_size=args.test_size,
        random_state=args.seed, stratify=y)

    models = {
        "NB": GaussianNB(),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(C=1.0, kernel="rbf", probability=True, random_state=args.seed),
        "RF": RandomForestClassifier(n_estimators=300, random_state=args.seed,
                                     class_weight="balanced", n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(n_estimators=100, learning_rate=0.5,
                                       random_state=args.seed),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                                 subsample=0.9, colsample_bytree=0.9,
                                 eval_metric="logloss", random_state=args.seed,
                                 n_jobs=-1)
    }

    result_rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:,1]
        pred = (prob >= 0.5).astype(int)
        result_rows.append(metric_row(name, y_test, pred, prob))
        pd.DataFrame({"Protein_ID":id_test, "y_true":y_test,
                      "y_pred":pred, "probability":prob}).to_csv(
            os.path.join(args.output_dir, f"predictions_{name}.csv"), index=False)

    # Proposed HyFeat-DBP: train-only scaling and PCA to 400 components.
    scaler = StandardScaler()
    Xtr_scaled = scaler.fit_transform(X_train)
    Xte_scaled = scaler.transform(X_test)
    pca = PCA(n_components=400, random_state=args.seed)
    Xtr_pca = pca.fit_transform(Xtr_scaled)
    Xte_pca = pca.transform(Xte_scaled)
    joblib.dump(scaler, os.path.join(args.output_dir, "scaler.joblib"))
    joblib.dump(pca, os.path.join(args.output_dir, "pca.joblib"))

    import tensorflow as tf
    dnn = build_dnn(400, args.seed)
    dnn.fit(Xtr_pca, y_train, epochs=100, batch_size=16,
            verbose=1, validation_split=0.10, shuffle=True)
    prob = dnn.predict(Xte_pca, verbose=0).ravel()
    pred = (prob >= 0.5).astype(int)
    result_rows.append(metric_row("Proposed HyFeat-DBP", y_test, pred, prob))
    dnn.save(os.path.join(args.output_dir, "proposed_hyfeat_dbp.keras"))
    pd.DataFrame({"Protein_ID":id_test, "y_true":y_test,
                  "y_pred":pred, "probability":prob}).to_csv(
        os.path.join(args.output_dir, "predictions_Proposed_HyFeat_DBP.csv"), index=False)

    pd.DataFrame(result_rows).to_csv(os.path.join(args.output_dir, "metrics.csv"), index=False)
    print(pd.DataFrame(result_rows).to_string(index=False))

if __name__ == "__main__":
    main()
