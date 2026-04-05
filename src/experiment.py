"""
Cross-validation experiment runner for the ACA-CC framework.

Provides ``run_our_experiment``, which performs stratified k-fold
cross-validation for any ACA-CC method (bisection, fixed cost change,
adaptive cost change, or initial model) and returns per-fold evaluation
metrics (cost, accuracy, precision, recall, F1).
"""

import numpy as np
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

from src.models import ConstrainedCS
from src.metrics import evaluate


def run_our_experiment(
        X,
        y,
        cost_matrix,
        constraint,
        method,
        which_model='random_forest',
        random_state=42,
        n_splits=10,
        gamma=0.5,
        epsilon=1,
        tolerance=0.01,
        lower_bound=0,
        upper_bound=100,
        initial_cfp=None,
        max_iter=100,
        **model_params):
    """
    Run stratified k-fold cross-validation for a given method and model.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Labels.
    cost_matrix : np.ndarray, shape (2, 2)
        [[TN_cost, FP_cost],
         [FN_cost, TP_cost]]
    constraint : float
        Maximum ratio of positive predictions allowed.
    method : str
        One of: 'bisection', 'fixed_cost_change', 'adaptive_cost_change',
        'initial_model'.
    which_model : str
        One of: 'decision_tree', 'random_forest'.
    random_state : int
    n_splits : int
        Number of cross-validation folds.
    gamma : float
        Sensitivity parameter for adaptive_cost_change.
    epsilon : float
        Step size for fixed_cost_change.
    tolerance : float
        Convergence tolerance for bisection method.
    lower_bound : float
        Lower bound for bisection search.
    upper_bound : float
        Upper bound for bisection search.
    initial_cfp : float or None
        Starting false-positive cost. If None, uses cost_matrix[0][1].
    max_iter : int
        Maximum number of iterations.
    **model_params
        Hyper-parameters forwarded to the underlying classifier.

    Returns
    -------
    final : list of dict
        One dict per fold with keys:
        cost, accuracy, precision, recall, f1, iterations, final_cfp.
    """
    positive_ratio = np.sum(y == 1) / len(y)
    negative_ratio = np.sum(y == 0) / len(y)

    class_distribution = np.zeros_like(y, dtype=int)
    class_distribution[y == 1] = int(positive_ratio * 100)
    class_distribution[y == 0] = int(negative_ratio * 100)

    stratified_kfold = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = list(stratified_kfold.split(X, class_distribution))

    # Determine starting cfp: use provided value, or default from cost matrix
    cfp_start = initial_cfp if initial_cfp is not None else cost_matrix[0][1]

    def _run_fold(i, train_index, test_index):
        print(f"  fold {i}", end='\r')
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        model = ConstrainedCS(
            constraint=constraint,
            method=method,
            which_model=which_model,
            **model_params
        )
        final_cfp, iterations = model.fit_model(
            X_test, X_train, y_train,
            cfp=cfp_start,
            cfn=cost_matrix[1][0],
            gamma=gamma,
            epsilon=epsilon,
            tolerance=tolerance,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            max_iter=max_iter,
        )
        y_pred = model.predict(X_test)
        fold_result = evaluate(y_test, y_pred, cost_matrix)
        fold_result['iterations'] = iterations
        fold_result['final_cfp']  = final_cfp
        return fold_result

    final = Parallel(n_jobs=-1)(
        delayed(_run_fold)(i, train_index, test_index)
        for i, (train_index, test_index) in enumerate(folds)
    )

    print()
    return final
