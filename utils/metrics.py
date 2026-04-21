from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def compute_classification_metrics(y_true: List[int], y_pred: List[int], y_prob: Optional[np.ndarray] = None, average: str = "macro", num_classes: Optional[int] = None) -> Dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
    }
    if y_prob is not None and num_classes is not None:
        try:
            y_true_one_hot = np.eye(num_classes)[np.asarray(y_true)]
            metrics["auc"] = float(roc_auc_score(y_true_one_hot, y_prob, average=average, multi_class="ovr"))
        except Exception:
            metrics["auc"] = float("nan")
    else:
        metrics["auc"] = float("nan")
    return metrics


def compute_classwise_accuracy(y_true: List[int], y_pred: List[int], class_names: List[str]) -> Dict[str, float]:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    class_acc = {}
    for i, name in enumerate(class_names):
        total = cm[i].sum()
        class_acc[name] = float(cm[i, i] / total) if total > 0 else 0.0
    return class_acc


def get_confusion_matrix(y_true: List[int], y_pred: List[int], num_classes: int) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
