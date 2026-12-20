"""Binary classification evaluation utilities."""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, confusion_matrix, roc_auc_score,
    average_precision_score, balanced_accuracy_score,
)

def calculate_metrics(y_true, y_pred, y_score=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    result = {
        "ACC": accuracy_score(y_true, y_pred),
        "PRE": precision_score(y_true, y_pred, zero_division=0),
        "SN": recall_score(y_true, y_pred, zero_division=0),
        "SP": tn / (tn + fp) if tn + fp else np.nan,
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "Balanced_ACC": balanced_accuracy_score(y_true, y_pred),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }
    if y_score is not None:
        result["AUC"] = roc_auc_score(y_true, y_score)
        result["AUPRC"] = average_precision_score(y_true, y_score)
    return result

def metrics_frame(y_true, y_pred, y_score=None):
    return pd.DataFrame([calculate_metrics(y_true, y_pred, y_score)])
