"""
Experiment 1: ACA-CC Convergence Comparison.

Compares the proposed adaptive cost change method (ACA-CC) against the fixed
cost change (AdaCSL-WRC) and bisection search methods for both cost-sensitive
decision tree (CS-DT) and cost-sensitive random forest (CS-RF) classifiers.

Usage
-----
  # Run all methods for one dataset+model:
  python run_experiment.py --dataset booking --model decision_tree --run_all

  # Single method:
  python run_experiment.py --dataset booking --method adaptive_cost_change --model decision_tree

  # Single constraint fraction:
  python run_experiment.py --dataset smoking --method adaptive_cost_change --model random_forest --constraint_fraction 0.2
"""

import argparse
import json
import os
import numpy as np
import pandas as pd

from src.experiment import run_our_experiment


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _checkpoint_path(dataset, model):
    os.makedirs('checkpoints', exist_ok=True)
    return os.path.join('checkpoints', f'{dataset}_{model}.json')


def load_checkpoint(dataset, model):
    path = _checkpoint_path(dataset, model)
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        print(f"[checkpoint] Resuming from {path} "
              f"({sum(len(v) for v in data.values())} method-constraint pairs done)")
        return data
    return {}


def save_checkpoint(dataset, model, all_results):
    path = _checkpoint_path(dataset, model)

    class _NumpyEncoder(json.JSONEncoder):
        def default(self, o):
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, (np.floating,)):
                return float(o)
            if isinstance(o, np.ndarray):
                return o.tolist()
            return super().default(o)

    serialisable = {str(k): v for k, v in all_results.items()}
    with open(path, 'w') as f:
        json.dump(serialisable, f, cls=_NumpyEncoder)


def _restore_results(checkpoint):
    """Convert checkpoint str-keys back to float keys."""
    return {float(k): v for k, v in checkpoint.items()}


# ---------------------------------------------------------------------------
# Constants (match the paper)
# ---------------------------------------------------------------------------
COST_FALSE_NEGATIVE = 10
COST_FALSE_POSITIVE = 1
COST_MATRIX = np.array([[0, COST_FALSE_POSITIVE],
                         [COST_FALSE_NEGATIVE, 0]])

CS_BEST_PARAMS = {
    'criterion': 'entropy',
    'max_depth': 15,
    'min_samples_leaf': 30,
}

CONSTRAINT_FRACTIONS = [0.2, 0.5, 0.7, 0.9]
GAMMA_BY_MODEL = {'decision_tree': 0.3, 'random_forest': 0.5}

ALL_METHODS = [
    dict(method='initial_model',       label='Initial model',        gamma=None, epsilon=None),
    dict(method='bisection',           label='Bisection method',     gamma=None, epsilon=None),
    dict(method='fixed_cost_change',   label='Fixed cost (eps=1)',   gamma=None, epsilon=1),
    dict(method='fixed_cost_change',   label='Fixed cost (eps=0.1)', gamma=None, epsilon=0.1),
    dict(method='adaptive_cost_change', label='Adaptive cost change', gamma=None, epsilon=None),
]

LABEL_BY_METHOD = {
    'initial_model': 'Initial model',
    'bisection': 'Bisection method',
    'fixed_cost_change': 'Fixed cost (eps=1)',
    'adaptive_cost_change': 'Adaptive cost change',
}

DATASETS = ['bankMarketing', 'booking', 'smoking', 'uci_credit', 'online_shoppers']
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_dataset(dataset_name: str):
    """Load preprocessed dataset from data/ directory."""
    base = os.path.join(DATA_DIR, dataset_name)
    X = pd.read_csv(os.path.join(base, 'X_train.csv'))
    y = pd.read_csv(os.path.join(base, 'y_train.csv'))
    return X.values.astype(np.float64), y.values.ravel()


def fmt(mean, std):
    return f"{mean:.3f} +/- {std:.3f}"


def print_results_table(all_results, dataset, model):
    """Print a comparison table of all methods."""
    header = f"\n{'='*90}"
    header += f"\n  Dataset: {dataset}   Model: {model}"
    header += f"\n{'='*90}"
    print(header)

    col_w = 22
    print(f"  {'Method':<28} {'Accuracy':>{col_w}} {'Precision':>{col_w}} "
          f"{'Total Cost':>{col_w}} {'Iterations':>{col_w}}")
    print(f"  {'-'*28} {'-'*col_w} {'-'*col_w} {'-'*col_w} {'-'*col_w}")

    for constraint_frac, method_results in all_results.items():
        print(f"\n  Constraint = {constraint_frac}")
        for label, folds in method_results.items():
            accs  = [f['accuracy']   for f in folds]
            precs = [f['precision']  for f in folds]
            costs = [f['cost']       for f in folds]
            iters = [f['iterations'] for f in folds]

            print(f"  {label:<28} "
                  f"{fmt(np.mean(accs),  np.std(accs)):>{col_w}} "
                  f"{fmt(np.mean(precs), np.std(precs)):>{col_w}} "
                  f"{fmt(np.mean(costs), np.std(costs)):>{col_w}} "
                  f"{fmt(np.mean(iters), np.std(iters)):>{col_w}}")

    print(f"\n{'='*90}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Experiment 1: ACA-CC convergence comparison')
    parser.add_argument('--dataset', type=str, default='booking',
                        choices=DATASETS, help='Dataset name')
    parser.add_argument('--method', type=str, default='adaptive_cost_change',
                        choices=['initial_model', 'fixed_cost_change',
                                 'adaptive_cost_change', 'bisection'],
                        help='Cost adjustment method (ignored when --run_all)')
    parser.add_argument('--model', type=str, default='decision_tree',
                        choices=['decision_tree', 'random_forest'],
                        help='Base classifier')
    parser.add_argument('--gamma', type=float, default=None,
                        help='Sensitivity parameter for adaptive method. '
                             'Default: 0.3 (DT) or 0.5 (RF).')
    parser.add_argument('--epsilon', type=float, default=1.0,
                        help='Step size for fixed_cost_change (default: 1).')
    parser.add_argument('--constraint_fraction', type=float, default=None,
                        help='Single constraint fraction. Omit for all four.')
    parser.add_argument('--run_all', action='store_true',
                        help='Run all methods for this dataset+model.')
    args = parser.parse_args()

    gamma = args.gamma if args.gamma is not None else GAMMA_BY_MODEL[args.model]

    X, y = load_dataset(args.dataset)
    positive_ratio = (y == 1).sum() / len(y)
    fractions = ([args.constraint_fraction]
                 if args.constraint_fraction is not None
                 else CONSTRAINT_FRACTIONS)

    # Auto-adjust initial cfp for imbalanced datasets
    default_cfp = COST_FALSE_POSITIVE
    default_threshold = default_cfp / (default_cfp + COST_FALSE_NEGATIVE)
    if default_threshold > positive_ratio:
        initial_cfp = 0.4
        print(f"\n[auto-adjust] Default threshold ({default_threshold:.3f}) > "
              f"positive rate ({positive_ratio:.3f})")
        print(f"[auto-adjust] Setting initial cfp = {initial_cfp}")
    else:
        initial_cfp = None

    print(f"\nDataset        : {args.dataset}")
    print(f"Model          : {args.model}")
    print(f"Positive ratio : {positive_ratio:.3f}  |  N={len(y)}")

    if args.run_all:
        checkpoint = load_checkpoint(args.dataset, args.model)
        all_results = _restore_results(checkpoint)

        for frac in fractions:
            constraint = positive_ratio * frac
            if frac not in all_results:
                all_results[frac] = {}
            for cfg in ALL_METHODS:
                g = gamma if cfg['method'] == 'adaptive_cost_change' else 0.5
                e = cfg['epsilon'] if cfg['epsilon'] is not None else 1.0
                label = cfg['label']

                if label in all_results[frac]:
                    print(f"\n[constraint={frac}] {label} ... SKIPPED (checkpoint)")
                    continue

                print(f"\n[constraint={frac}] {label} ...")
                folds = run_our_experiment(
                    X, y, cost_matrix=COST_MATRIX, constraint=constraint,
                    method=cfg['method'], which_model=args.model,
                    gamma=g, epsilon=e, initial_cfp=initial_cfp,
                    **CS_BEST_PARAMS
                )
                all_results[frac][label] = folds
                save_checkpoint(args.dataset, args.model, all_results)

        print_results_table(all_results, args.dataset, args.model)
    else:
        print(f"Method         : {args.method}")

        checkpoint = load_checkpoint(args.dataset, args.model)
        all_results = _restore_results(checkpoint)

        for frac in fractions:
            constraint = positive_ratio * frac
            if frac not in all_results:
                all_results[frac] = {}

            label = LABEL_BY_METHOD.get(args.method, args.method)
            if label in all_results[frac]:
                print(f"\n[constraint={frac}] {label} ... SKIPPED (checkpoint)")
                continue

            print(f"\n[constraint={frac}] running ...")
            folds = run_our_experiment(
                X, y, cost_matrix=COST_MATRIX, constraint=constraint,
                method=args.method, which_model=args.model,
                gamma=gamma, epsilon=args.epsilon, initial_cfp=initial_cfp,
                **CS_BEST_PARAMS
            )
            all_results[frac][label] = folds
            save_checkpoint(args.dataset, args.model, all_results)

        print_results_table(all_results, args.dataset, args.model)


if __name__ == '__main__':
    main()
