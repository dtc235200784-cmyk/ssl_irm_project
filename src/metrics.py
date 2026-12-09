"""Bước 4 - Chỉ số đánh giá: Macro-F1, recall từng lớp, recall trung bình 3 lớp ít ảnh, ma trận nhầm lẫn."""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .data import FEW_CLASSES, GROUPS, NUM_CLASSES


def classification_metrics(y_true, y_pred, num_classes: int = NUM_CLASSES) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    support = cm.sum(axis=1)
    recall = np.divide(np.diag(cm), support, out=np.zeros(num_classes), where=support > 0)
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1.mean()),
        "f1_per_class": f1.tolist(),
        "recall_per_class": recall.tolist(),
        "few_recall_mean": float(recall[FEW_CLASSES].mean()),            # ngựa, tàu thủy, xe tải
        "group_recall": {g: float(recall[c].mean()) for g, c in GROUPS.items()},
        "confusion_matrix": cm.tolist(),
    }
