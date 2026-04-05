"""
Evaluation metrics for cost-sensitive classification.

Provides:
- ``cost_loss``: computes the total misclassification cost given a per-sample
  cost matrix (used internally by the cost-sensitive decision tree).
- ``evaluate``: computes accuracy, precision, recall, F1, and total cost
  from a 2x2 cost matrix (used for experiment reporting).
"""

import numpy as np
from sklearn.utils import column_or_1d
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)


def cost_loss(y_true, y_pred, cost_mat):
    """Cost classification loss.

    Calculates the cost of using y_pred on y_true with cost-matrix cost_mat.

    Parameters
    ----------
    y_true : array-like
        Ground truth (correct) labels.
    y_pred : array-like
        Predicted labels, as returned by a classifier.
    cost_mat : array-like of shape [n_samples, 4]
        Cost matrix of the classification problem.
        Columns: false positives, false negatives, true positives, true negatives
        for each example.

    Returns
    -------
    loss : float
        Cost of using y_pred on y_true with cost-matrix cost_mat.
    """
    y_true = column_or_1d(y_true)
    y_true = (y_true == 1).astype(np.float32)
    y_pred = column_or_1d(y_pred)
    y_pred = (y_pred == 1).astype(np.float32)
    cost = y_true * ((1 - y_pred) * cost_mat[:, 1] + y_pred * cost_mat[:, 2])
    cost += (1 - y_true) * (y_pred * cost_mat[:, 0] + (1 - y_pred) * cost_mat[:, 3])
    return np.sum(cost)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, cost_matrix: np.ndarray):
    """Compute accuracy, precision, recall, f1, and cost.

    Parameters
    ----------
    y_true : np.ndarray
        Ground truth labels.
    y_pred : np.ndarray
        Predicted labels.
    cost_matrix : np.ndarray, shape (2, 2)
        2x2 cost matrix structured as:
            [[TN_cost, FP_cost],
             [FN_cost, TP_cost]]

    Returns
    -------
    output : dict with keys: cost, accuracy, precision, recall, f1
    """
    output = {}
    output["cost"] = (confusion_matrix(y_true, y_pred) * cost_matrix).sum()
    output["accuracy"] = accuracy_score(y_true, y_pred)
    output["precision"] = precision_score(y_true, y_pred, zero_division=0)
    output["recall"] = recall_score(y_true, y_pred, zero_division=0)
    output["f1"] = f1_score(y_true, y_pred, zero_division=0)
    return output
