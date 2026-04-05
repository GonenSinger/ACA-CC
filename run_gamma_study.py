"""
Gamma sensitivity study — runs adaptive_cost_change with varying gamma values.

Usage
-----
  python run_gamma_study.py --dataset booking --model decision_tree
  python run_gamma_study.py --dataset booking --model random_forest
  python run_gamma_study.py --dataset booking --model decision_tree --gamma 0.3

Results are saved to checkpoints/<dataset>_<model>_gamma.json with labels
like "gamma=0.05", "gamma=0.1", etc.
"""

import argparse
import json
import os
import numpy as np
import pandas as pd

from src.experiment import run_our_experiment


# ---------------------------------------------------------------------------
# Constants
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
GAMMA_VALUES = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 2.0]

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


def _checkpoint_path(dataset, model):
    os.makedirs('checkpoints', exist_ok=True)
    return os.path.join('checkpoints', f'{dataset}_{model}_gamma.json')


def load_checkpoint(dataset, model):
    path = _checkpoint_path(dataset, model)
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        pairs = sum(len(v) for v in data.values())
        print(f"[checkpoint] Resuming from {path} ({pairs} gamma-constraint pairs done)")
        return data
    return {}


def save_checkpoint(dataset, model, all_results):
    path = _checkpoint_path(dataset, model)
    serialisable = {str(k): v for k, v in all_results.items()}
    with open(path, 'w') as f:
        json.dump(serialisable, f, cls=_NumpyEncoder)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_dataset(dataset_name: str):
    base = os.path.join(DATA_DIR, dataset_name)
    X = pd.read_csv(os.path.join(base, 'X_train.csv'))
    y = pd.read_csv(os.path.join(base, 'y_train.csv'))
    return X.values.astype(np.float64), y.values.ravel()


def fmt(mean, std):
    return f"{mean:.3f} +/- {std:.3f}"


def print_results_table(all_results, dataset, model):
    header = f"\n{'='*120}"
    header += f"\n  Gamma Sensitivity Study -- Dataset: {dataset}   Model: {model}"
    header += f"\n{'='*120}"
    print(header)

    col_w = 22
    print(f"  {'Gamma':<12} {'Accuracy':>{col_w}} {'Precision':>{col_w}} "
          f"{'Total Cost':>{col_w}} {'Iterations':>{col_w}}")
    print(f"  {'-'*12} {'-'*col_w} {'-'*col_w} {'-'*col_w} {'-'*col_w}")

    for frac, gamma_results in sorted(all_results.items()):
        print(f"\n  Constraint = {frac}")
        for label in sorted(gamma_results.keys(),
                            key=lambda x: float(x.replace('gamma=', ''))):
            folds = gamma_results[label]
            accs  = [f['accuracy']   for f in folds]
            precs = [f['precision']  for f in folds]
            costs = [f['cost']       for f in folds]
            iters = [f['iterations'] for f in folds]

            print(f"  {label:<12} "
                  f"{fmt(np.mean(accs),  np.std(accs)):>{col_w}} "
                  f"{fmt(np.mean(precs), np.std(precs)):>{col_w}} "
                  f"{fmt(np.mean(costs), np.std(costs)):>{col_w}} "
                  f"{fmt(np.mean(iters), np.std(iters)):>{col_w}}")

    print(f"\n{'='*120}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Gamma sensitivity study for ACA-CC')
    parser.add_argument('--dataset', type=str, required=True,
                        choices=DATASETS,
                        help='Dataset name')
    parser.add_argument('--model', type=str, default='decision_tree',
                        choices=['decision_tree', 'random_forest'],
                        help='Base classifier')
    parser.add_argument('--gamma', type=float, default=None,
                        help='Run a single gamma value (default: run all)')
    args = parser.parse_args()

    gammas = [args.gamma] if args.gamma is not None else GAMMA_VALUES

    X, y = load_dataset(args.dataset)
    positive_ratio = (y == 1).sum() / len(y)

    # Auto-adjust initial cfp for highly imbalanced datasets
    default_cfp = COST_FALSE_POSITIVE
    default_threshold = default_cfp / (default_cfp + COST_FALSE_NEGATIVE)
    if default_threshold > positive_ratio:
        initial_cfp = 0.4
        print(f"\n[auto-adjust] Default threshold ({default_threshold:.3f}) > "
              f"positive rate ({positive_ratio:.3f})")
        print(f"[auto-adjust] Setting initial cfp = {initial_cfp} "
              f"(threshold ~ {initial_cfp/(initial_cfp+COST_FALSE_NEGATIVE):.4f})")
    else:
        initial_cfp = None

    print(f"\nDataset        : {args.dataset}")
    print(f"Model          : {args.model}")
    print(f"Positive ratio : {positive_ratio:.3f}  |  N={len(y)}")
    print(f"Gamma values   : {gammas}")

    checkpoint = load_checkpoint(args.dataset, args.model)
    all_results = {float(k): v for k, v in checkpoint.items()}

    for frac in CONSTRAINT_FRACTIONS:
        constraint = positive_ratio * frac
        if frac not in all_results:
            all_results[frac] = {}

        for gamma in gammas:
            label = f"gamma={gamma}"

            if label in all_results[frac]:
                print(f"\n[constraint={frac}] {label} ... SKIPPED (checkpoint)")
                continue

            print(f"\n[constraint={frac}] {label} ...")
            folds = run_our_experiment(
                X, y,
                cost_matrix=COST_MATRIX,
                constraint=constraint,
                method='adaptive_cost_change',
                which_model=args.model,
                gamma=gamma,
                epsilon=1.0,
                initial_cfp=initial_cfp,
                **CS_BEST_PARAMS
            )
            all_results[frac][label] = folds
            save_checkpoint(args.dataset, args.model, all_results)

    print_results_table(all_results, args.dataset, args.model)


if __name__ == '__main__':
    main()
