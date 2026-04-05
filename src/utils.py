"""
Utility functions for the ACA-CC framework.

Includes helpers for:
- Constraint-aware prediction (selecting the top-k instances by score).
- Effective threshold computation.
- Per-sample cost matrix construction for the cost-sensitive tree.
"""

import numpy as np
import pandas as pd
from typing import Union


# ---------------------------------------------------------------------------
# Constraint-based prediction helpers
# ---------------------------------------------------------------------------

def prediction_up_to_constraint(y_pred: np.ndarray,
                                constraint: Union[float, int]):
    """Select the top-k instances as positive predictions.

    Parameters
    ----------
    y_pred : np.ndarray
        Predicted probabilities of the positive class.
    constraint : int or float
        If int: number of positive predictions to select.
        If float in [0, 1]: fraction of instances to select.

    Returns
    -------
    np.ndarray
        Binary predictions (1 for top-k, 0 otherwise).
    """
    if isinstance(constraint, int):
        assert constraint >= 1, "constraint must be a positive integer"

    if isinstance(constraint, float):
        assert 0 <= constraint <= 1.0, "constraint must be a number between 0 and 1"
        constraint = int(len(y_pred) * constraint)

    out = pd.Series(y_pred)
    n_largest = out.nlargest(constraint).index
    out = out.index.isin(n_largest).astype(float)
    return out


def find_effective_threshold(y_preds_prob: np.ndarray,
                             constraint: float,
                             t: float):
    """Find the effective threshold induced by the constraint.

    Returns the probability score of the k-th ranked instance, where k
    is determined by the constraint fraction.

    Parameters
    ----------
    y_preds_prob : np.ndarray
        Predicted probabilities of the positive class.
    constraint : float
        Fraction of instances to classify as positive (in [0, 1]).
    t : float
        Current classification threshold (in [0, 1]).

    Returns
    -------
    float
        The effective threshold (probability of the last selected instance).
    """
    assert 0 <= constraint <= 1.0, "constraint must be a number between 0 and 1"
    assert 0 <= t <= 1.0, "t must be a number between 0 and 1"
    constraint = int(len(y_preds_prob) * constraint)

    y_preds_prob = pd.Series(y_preds_prob).sort_values(ascending=False).head(constraint)
    t_last = y_preds_prob.iloc[-1]
    return t_last


# ---------------------------------------------------------------------------
# Cost matrix helper
# ---------------------------------------------------------------------------

def prepare_for_cost_cle(n, cost_matrix):
    """Create the per-sample cost matrix for CostSensitiveDecisionTreeClassifier.

    Parameters
    ----------
    n : int
        Number of samples.
    cost_matrix : np.ndarray, shape (2, 2)
        [[TN_cost, FP_cost],
         [FN_cost, TP_cost]]

    Returns
    -------
    np.ndarray, shape (n, 4)
        Columns: [FP_cost, FN_cost, 0, 0] repeated for each sample.
    """
    out = np.zeros((n, 4))
    out[:, 0] = cost_matrix[0, 1]  # FP cost
    out[:, 1] = cost_matrix[1, 0]  # FN cost
    return out
