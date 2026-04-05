"""
Predict-then-Optimize (PtO) baseline module.

Implements the PtO approach (Rabkin & Singer, 2024):
train a cost-sensitive classifier once (no iterative adjustment),
rank predictions by probability, and apply a top-k constraint.

This is essentially the "Initial model" from the ACA-CC framework
packaged as a standalone baseline for comparison.
"""

import numpy as np
from src.models import CostSensitiveDecisionTreeClassifier, CostSensitiveRandomForestClassifier
from src.utils import prepare_for_cost_cle, prediction_up_to_constraint


class PtOBaseline:
    """
    Predict-then-Optimize baseline.

    Parameters
    ----------
    cost_matrix : np.ndarray, shape (2, 2)
        [[TN_cost, FP_cost],
         [FN_cost, TP_cost]]
    constraint : float
        Maximum fraction of instances to predict as positive.
    which_model : str
        One of 'decision_tree' or 'random_forest'.
    **model_params
        Additional parameters forwarded to the classifier
        (e.g. criterion, max_depth, min_samples_leaf).
    """

    def __init__(self, cost_matrix, constraint, which_model='decision_tree',
                 **model_params):
        self.cost_matrix = cost_matrix
        self.constraint = constraint
        self.which_model = which_model
        self.model_params = model_params
        self.model_ = None

    def fit(self, X_train, y_train):
        """
        Train the cost-sensitive classifier once using sample weights
        derived from the cost matrix.

        Parameters
        ----------
        X_train : np.ndarray
            Training features.
        y_train : np.ndarray
            Training labels.
        """
        if self.which_model == 'decision_tree':
            self.model_ = CostSensitiveDecisionTreeClassifier()
        elif self.which_model == 'random_forest':
            self.model_ = CostSensitiveRandomForestClassifier()
        else:
            raise ValueError(f"Unknown model: {self.which_model}")

        if self.model_params:
            self.model_.set_params(**self.model_params)

        cost_mat = prepare_for_cost_cle(len(X_train), self.cost_matrix)
        self.model_.fit(X_train, y_train, cost_mat=cost_mat)
        return self

    def predict_proba(self, X):
        """Return probability of the positive class."""
        if self.model_ is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        return self.model_.predict_proba(X)[:, 1]

    def predict(self, X):
        """
        Predict labels with constraint enforcement.

        Ranks instances by predicted probability and assigns positive
        labels to the top-k, where k = constraint * len(X).

        Parameters
        ----------
        X : np.ndarray
            Test features.

        Returns
        -------
        y_pred : np.ndarray
            Binary predictions (0 or 1).
        """
        probs = self.predict_proba(X)
        return prediction_up_to_constraint(probs, self.constraint)
