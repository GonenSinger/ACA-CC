"""
Combined baseline runner for Experiment 2 — PtO, SPO+, and TUBE-CS.

Usage
-----
  # Single baseline on one dataset:
  python run_baselines.py --method pto --dataset booking --model decision_tree

  # SPO+ on one dataset (no --model needed):
  python run_baselines.py --method spo_plus --dataset booking

  # TUBE-CS on one dataset:
  python run_baselines.py --method tube_cs --dataset booking --model random_forest

  # Run ALL baselines on ALL datasets:
  python run_baselines.py --run_all
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from joblib import Parallel, delayed

from src.models import CostSensitiveDecisionTreeClassifier, CostSensitiveRandomForestClassifier
from src.spo_baseline import SPOPlusBaseline
from src.tube_baseline import TUBECSBaseline
from src.utils import prepare_for_cost_cle, prediction_up_to_constraint
from src.metrics import evaluate


# ---------------------------------------------------------------------------
# Constants — match the paper exactly
# ---------------------------------------------------------------------------
COST_FALSE_NEGATIVE = 10
COST_FALSE_POSITIVE = 1
COST_MATRIX = np.array([[0, COST_FALSE_POSITIVE],
                         [COST_FALSE_NEGATIVE, 0]])

CONSTRAINT_FRACTIONS = [0.2, 0.5, 0.7, 0.9]

CS_BEST_PARAMS = {
    'criterion': 'entropy',
    'max_depth': 15,
    'min_samples_leaf': 30,
}

DATASETS = ['bankMarketing', 'booking', 'smoking', 'uci_credit', 'online_shoppers']

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def _checkpoint_path(dataset, method, model=None):
    os.makedirs('checkpoints', exist_ok=True)
    if method == 'pto':
        return os.path.join('checkpoints', f'{dataset}_{model}_baseline.json')
    elif method == 'spo_plus':
        return os.path.join('checkpoints', f'{dataset}_spo_baseline.json')
    elif method == 'tube_cs':
        return os.path.join('checkpoints', f'{dataset}_tube_baseline.json')
    else:
        raise ValueError(f"Unknown method: {method}")


def load_checkpoint(dataset, method, model=None):
    path = _checkpoint_path(dataset, method, model)
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        print(f"[checkpoint] Resuming from {path}")
        return data
    return {}


def save_checkpoint(dataset, method, all_results, model=None):
    path = _checkpoint_path(dataset, method, model)
    serialisable = {str(k): v for k, v in all_results.items()}
    with open(path, 'w') as f:
        json.dump(serialisable, f, cls=_NumpyEncoder)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_dataset(dataset_name: str):
    base = os.path.join(DATA_DIR, dataset_name)
    X = pd.read_csv(os.path.join(base, 'X_train.csv'))
    y = pd.read_csv(os.path.join(base, 'y_train.csv'))
    return X.values.astype(np.float64), y.values.ravel()


def fmt(mean, std):
    return f"{mean:.3f} +/- {std:.3f}"


# ---------------------------------------------------------------------------
# PtO baseline — Predict-then-Optimize (Rabkin & Singer, 2024)
# ---------------------------------------------------------------------------
def run_pto_experiment(X, y, cost_matrix, constraint, which_model,
                       n_splits=10, **model_params):
    """Train a cost-sensitive classifier once, rank by probability, apply top-k."""
    positive_ratio = np.sum(y == 1) / len(y)
    negative_ratio = np.sum(y == 0) / len(y)

    class_distribution = np.zeros_like(y, dtype=int)
    class_distribution[y == 1] = int(positive_ratio * 100)
    class_distribution[y == 0] = int(negative_ratio * 100)

    stratified_kfold = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                        random_state=42)
    folds = list(stratified_kfold.split(X, class_distribution))

    def _run_fold(i, train_index, test_index):
        print(f"  fold {i}", end='\r')
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        if which_model == 'decision_tree':
            model = CostSensitiveDecisionTreeClassifier()
        else:
            model = CostSensitiveRandomForestClassifier()

        model.set_params(**model_params)
        cost_mat = prepare_for_cost_cle(len(X_train), cost_matrix)
        model.fit(X_train, y_train, cost_mat=cost_mat)

        probs = model.predict_proba(X_test)[:, 1]
        y_pred = prediction_up_to_constraint(probs, constraint)

        fold_result = evaluate(y_test, y_pred, cost_matrix)
        fold_result['iterations'] = 1
        fold_result['final_cfp'] = cost_matrix[0, 1]
        return fold_result

    final = Parallel(n_jobs=-1)(
        delayed(_run_fold)(i, train_index, test_index)
        for i, (train_index, test_index) in enumerate(folds)
    )
    print()
    return final


# ---------------------------------------------------------------------------
# SPO+ baseline — (Elmachtoub & Grigas, 2022)
# ---------------------------------------------------------------------------
def run_spo_experiment(X, y, cost_matrix, constraint, n_splits=10):
    """Train an SPO+ surrogate loss model with constraint enforcement."""
    positive_ratio = np.sum(y == 1) / len(y)
    negative_ratio = np.sum(y == 0) / len(y)

    class_distribution = np.zeros_like(y, dtype=int)
    class_distribution[y == 1] = int(positive_ratio * 100)
    class_distribution[y == 0] = int(negative_ratio * 100)

    stratified_kfold = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                        random_state=42)
    folds = list(stratified_kfold.split(X, class_distribution))

    results = []
    for i, (train_index, test_index) in enumerate(folds):
        print(f"  fold {i}", end=' ', flush=True)
        X_train_full, X_test = X[train_index], X[test_index]
        y_train_full, y_test = y[train_index], y[test_index]

        # Split training into train + validation for early stopping
        val_kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        train_idx, val_idx = next(val_kfold.split(
            X_train_full,
            (y_train_full * 100).astype(int)
        ))
        X_train = X_train_full[train_idx]
        y_train = y_train_full[train_idx]

        model = SPOPlusBaseline(
            cost_matrix=cost_matrix,
            constraint=constraint,
            hidden_dim=64,
            n_epochs=100,
            lr=0.01,
            batch_size=512,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        fold_result = evaluate(y_test, y_pred, cost_matrix)
        fold_result['iterations'] = 1
        fold_result['final_cfp'] = cost_matrix[0, 1]
        results.append(fold_result)

    print()
    return results


# ---------------------------------------------------------------------------
# TUBE-CS baseline — (Li, Tong & Li, 2020)
# ---------------------------------------------------------------------------
def run_tube_experiment(X, y, cost_matrix, constraint, which_model, n_splits=10):
    """Run TUBE-CS baseline on stratified k-fold CV."""
    positive_ratio = np.sum(y == 1) / len(y)
    negative_ratio = np.sum(y == 0) / len(y)

    class_distribution = np.zeros_like(y, dtype=int)
    class_distribution[y == 1] = int(positive_ratio * 100)
    class_distribution[y == 0] = int(negative_ratio * 100)

    stratified_kfold = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                        random_state=42)
    folds = list(stratified_kfold.split(X, class_distribution))

    results = []
    for i, (train_index, test_index) in enumerate(folds):
        print(f"  fold {i}", end=' ', flush=True)
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]

        model = TUBECSBaseline(
            cost_matrix=cost_matrix,
            constraint=constraint,
            which_model=which_model,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        fold_result = evaluate(y_test, y_pred, cost_matrix)
        fold_result['iterations'] = 1
        fold_result['final_cfp'] = cost_matrix[0, 1]
        results.append(fold_result)

    print()
    return results


# ---------------------------------------------------------------------------
# Results display
# ---------------------------------------------------------------------------
def print_results_table(all_results, dataset, method_name):
    header = f"\n{'='*90}"
    header += f"\n  Dataset: {dataset}   Baseline: {method_name}"
    header += f"\n{'='*90}"
    print(header)

    col_w = 22
    print(f"  {'Method':<28} {'Accuracy':>{col_w}} {'Precision':>{col_w}} "
          f"{'Total Cost':>{col_w}}")
    print(f"  {'-'*28} {'-'*col_w} {'-'*col_w} {'-'*col_w}")

    for constraint_frac in sorted(all_results.keys()):
        method_results = all_results[constraint_frac]
        print(f"\n  Constraint = {constraint_frac}")
        for label, folds in method_results.items():
            accs  = [f['accuracy']  for f in folds]
            precs = [f['precision'] for f in folds]
            costs = [f['cost']      for f in folds]
            print(f"  {label:<28} "
                  f"{fmt(np.mean(accs),  np.std(accs)):>{col_w}} "
                  f"{fmt(np.mean(precs), np.std(precs)):>{col_w}} "
                  f"{fmt(np.mean(costs), np.std(costs)):>{col_w}}")

    print(f"\n{'='*90}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Run baselines for Experiment 2 (PtO, SPO+, TUBE-CS)')
    parser.add_argument('--method', type=str, default='pto',
                        choices=['pto', 'spo_plus', 'tube_cs'],
                        help='Baseline method to run')
    parser.add_argument('--dataset', type=str, default='booking',
                        choices=DATASETS,
                        help='Dataset name')
    parser.add_argument('--model', type=str, default='decision_tree',
                        choices=['decision_tree', 'random_forest'],
                        help='Base classifier (only used by PtO and TUBE-CS)')
    parser.add_argument('--constraint_fraction', type=float, default=None,
                        help='Single constraint fraction. Omit for all four.')
    parser.add_argument('--run_all', action='store_true',
                        help='Run all baselines on all datasets.')
    args = parser.parse_args()

    fractions = ([args.constraint_fraction]
                 if args.constraint_fraction is not None
                 else CONSTRAINT_FRACTIONS)

    # Determine what to run
    if args.run_all:
        tasks = []
        for dataset in DATASETS:
            # PtO with DT and RF
            tasks.append(('pto', dataset, 'decision_tree'))
            tasks.append(('pto', dataset, 'random_forest'))
            # SPO+
            tasks.append(('spo_plus', dataset, None))
            # TUBE-CS with DT and RF
            tasks.append(('tube_cs', dataset, 'decision_tree'))
            tasks.append(('tube_cs', dataset, 'random_forest'))
    else:
        model = args.model if args.method != 'spo_plus' else None
        tasks = [(args.method, args.dataset, model)]

    for method, dataset, model in tasks:
        X, y = load_dataset(dataset)
        positive_ratio = (y == 1).sum() / len(y)

        # Determine label for this run
        if method == 'pto':
            method_name = f'PtO ({model})'
            label = f'PtO ({model[:2].upper()})'
        elif method == 'spo_plus':
            method_name = 'SPO+'
            label = 'SPO+'
        elif method == 'tube_cs':
            method_name = f'TUBE-CS ({model})'
            label = f'TUBE-CS ({model[:2].upper()})'
        else:
            raise ValueError(f"Unknown method: {method}")

        print(f"\nDataset        : {dataset}")
        print(f"Method         : {method_name}")
        print(f"Positive ratio : {positive_ratio:.3f}  |  N={len(y)}")

        checkpoint = load_checkpoint(dataset, method, model)
        all_results = {float(k): v for k, v in checkpoint.items()}

        for frac in fractions:
            constraint = positive_ratio * frac

            if frac not in all_results:
                all_results[frac] = {}

            if label in all_results[frac]:
                print(f"\n[constraint={frac}] {label} ... SKIPPED (checkpoint)")
                continue

            print(f"\n[constraint={frac}] {label} ...")

            if method == 'pto':
                folds = run_pto_experiment(
                    X, y,
                    cost_matrix=COST_MATRIX,
                    constraint=constraint,
                    which_model=model,
                    **CS_BEST_PARAMS,
                )
            elif method == 'spo_plus':
                folds = run_spo_experiment(
                    X, y,
                    cost_matrix=COST_MATRIX,
                    constraint=constraint,
                )
            elif method == 'tube_cs':
                folds = run_tube_experiment(
                    X, y,
                    cost_matrix=COST_MATRIX,
                    constraint=constraint,
                    which_model=model,
                )

            all_results[frac][label] = folds
            save_checkpoint(dataset, method, all_results, model)

        print_results_table(all_results, dataset, method_name)


if __name__ == '__main__':
    main()
