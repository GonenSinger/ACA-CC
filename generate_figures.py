"""
Generate Experiment 1 bar chart figures from checkpoint files.

Reads checkpoint files from checkpoints/ and generates bar charts for:
- Average cost (DT and RF)
- Number of iterations (DT and RF)
- Average accuracy (DT and RF)

Usage
-----
  python generate_figures.py                  # Generate all figures
  python generate_figures.py --figure cost    # Cost only (DT + RF)
  python generate_figures.py --figure iter    # Iterations only
  python generate_figures.py --figure acc     # Accuracy only
  python generate_figures.py --model decision_tree  # DT figures only
"""

import argparse
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASETS = ['bankMarketing', 'booking', 'smoking', 'uci_credit', 'online_shoppers']
DATASET_LABELS = {
    'bankMarketing': 'Bank Marketing',
    'booking': 'Booking',
    'smoking': 'Smoking',
    'uci_credit': 'Credit Card',
    'online_shoppers': 'Online Shoppers',
}

MODEL_LABELS = {
    'decision_tree': 'CS-DT',
    'random_forest': 'CS-RF',
}

CONSTRAINTS = ['0.2', '0.5', '0.7', '0.9']

# Method labels as they appear in checkpoint files (from run_experiment.py)
METHOD_LABELS = [
    'Bisection method',
    'Fixed cost (eps=1)',
    'Fixed cost (eps=0.1)',
    'Adaptive cost change',
]

# Display labels for figures
DISPLAY_LABELS = {
    'Bisection method': 'Bisection',
    'Fixed cost (eps=1)': 'Fixed \u03b5=1',
    'Fixed cost (eps=0.1)': 'Fixed \u03b5=0.1',
    'Adaptive cost change': 'Adaptive (ours)',
}

COLORS = {
    'Bisection method': '#5F9EA0',
    'Fixed cost (eps=1)': '#6B8E23',
    'Fixed cost (eps=0.1)': '#87CEEB',
    'Adaptive cost change': '#FFB6C1',
}

CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), 'checkpoints')
IMAGES_DIR = os.path.join(os.path.dirname(__file__), 'Images')


# ---------------------------------------------------------------------------
# Load checkpoint data
# ---------------------------------------------------------------------------
def load_experiment_checkpoint(dataset, model):
    """Load the main experiment checkpoint for a dataset+model pair.

    Checkpoint files are expected at:
      checkpoints/<dataset>_<model>.json
    """
    path = os.path.join(CHECKPOINT_DIR, f'{dataset}_{model}.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def extract_metric_stats(checkpoint_data, constraint_str, method_label, metric):
    """Extract (mean, std) for a given metric from checkpoint fold data.

    Parameters
    ----------
    checkpoint_data : dict
        Loaded checkpoint JSON keyed by constraint fraction string.
    constraint_str : str
        Constraint fraction as string, e.g. "0.2".
    method_label : str
        Method label in the checkpoint, e.g. "Bisection", "Adaptive (ours)".
    metric : str
        One of 'accuracy', 'cost', 'iterations'.

    Returns
    -------
    (mean, std) or None if data not available.
    """
    if constraint_str not in checkpoint_data:
        return None

    methods = checkpoint_data[constraint_str]
    if method_label not in methods:
        return None

    folds = methods[method_label]
    if metric == 'iterations':
        key = 'iterations'
    else:
        key = metric

    values = [f[key] for f in folds]
    return (np.mean(values), np.std(values))


def build_plot_data(model):
    """Build the full data structure for plotting from checkpoint files.

    Returns
    -------
    data : dict
        {dataset_label: {constraint: {method: {metric: (mean, std)}}}}
    missing : list
        List of (dataset, model) pairs that could not be loaded.
    """
    data = {}
    missing = []

    for dataset in DATASETS:
        ds_label = DATASET_LABELS[dataset]
        cp = load_experiment_checkpoint(dataset, model)
        if cp is None:
            missing.append(dataset)
            continue

        data[ds_label] = {}
        for c in CONSTRAINTS:
            data[ds_label][c] = {}
            for method in METHOD_LABELS:
                acc_stats = extract_metric_stats(cp, c, method, 'accuracy')
                cost_stats = extract_metric_stats(cp, c, method, 'cost')
                iter_stats = extract_metric_stats(cp, c, method, 'iterations')

                if acc_stats and cost_stats and iter_stats:
                    data[ds_label][c][method] = {
                        'acc': acc_stats,
                        'cost': cost_stats,
                        'iter': iter_stats,
                    }

    return data, missing


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def make_bar_figure(data, methods, colors, metric, ylabel, title, filename):
    """Generate a grouped bar chart across datasets and constraints."""
    ds_labels = [DATASET_LABELS[d] for d in DATASETS if DATASET_LABELS[d] in data]

    if not ds_labels:
        print(f"  SKIPPED {filename} -- no data available")
        return

    n_datasets = len(ds_labels)
    fig, axes = plt.subplots(1, n_datasets, figsize=(4.5 * n_datasets, 4.5))

    if n_datasets == 1:
        axes = [axes]

    bar_width = 0.18 if len(methods) == 4 else 0.22

    for ax_idx, ds in enumerate(ds_labels):
        ax = axes[ax_idx]
        x = np.arange(len(CONSTRAINTS))

        for m_idx, method in enumerate(methods):
            means = []
            stds = []
            for c in CONSTRAINTS:
                if method in data[ds].get(c, {}):
                    m, s = data[ds][c][method][metric]
                    means.append(m)
                    stds.append(s)
                else:
                    means.append(0)
                    stds.append(0)

            offset = (m_idx - (len(methods) - 1) / 2) * bar_width
            ax.bar(x + offset, means, bar_width * 0.9, yerr=stds,
                   color=colors[method], edgecolor='gray', linewidth=0.5,
                   capsize=3, label=DISPLAY_LABELS.get(method, method) if ax_idx == 0 else '')

        ax.set_title(ds, fontsize=14, fontweight='bold')
        ax.set_xlabel('Constraint', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(CONSTRAINTS, fontsize=13, fontweight='bold')
        ax.tick_params(axis='y', labelsize=13)
        for lbl in ax.get_yticklabels():
            lbl.set_fontweight('bold')
        if ax_idx == 0:
            ax.set_ylabel(ylabel, fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        # For accuracy, zoom in on the relevant range
        if metric == 'acc':
            all_vals = []
            for method in methods:
                for c in CONSTRAINTS:
                    if method in data[ds].get(c, {}):
                        m, s = data[ds][c][method][metric]
                        all_vals.extend([m - s, m + s])
            if all_vals:
                ymin = max(0, min(all_vals) - 0.02)
                ymax = min(1, max(all_vals) + 0.02)
                ax.set_ylim(ymin, ymax)

        # For iterations, use log scale
        if metric == 'iter':
            ax.set_yscale('log')
            if ax_idx == 0:
                ax.set_ylabel('Number of Iterations (log scale)',
                              fontsize=14, fontweight='bold')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(methods),
               fontsize=13, bbox_to_anchor=(0.5, -0.08),
               prop={'weight': 'bold', 'size': 13})

    plt.tight_layout()
    os.makedirs(IMAGES_DIR, exist_ok=True)
    filepath = os.path.join(IMAGES_DIR, filename)
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    print(f"  Saved: {filepath}")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Generate Experiment 1 bar chart figures from checkpoints')
    parser.add_argument('--figure', type=str, default=None,
                        choices=['cost', 'acc', 'iter'],
                        help='Generate a specific figure type (default: all)')
    parser.add_argument('--model', type=str, default=None,
                        choices=['decision_tree', 'random_forest'],
                        help='Generate for a specific model (default: both)')
    args = parser.parse_args()

    models = [args.model] if args.model else ['decision_tree', 'random_forest']
    figures = [args.figure] if args.figure else ['cost', 'acc', 'iter']

    figure_config = {
        'acc': ('Average Accuracy', 'accuracy'),
        'cost': ('Average Cost', 'cost'),
        'iter': ('Number of Iterations', 'iterations'),
    }

    for model in models:
        model_tag = 'DT' if model == 'decision_tree' else 'RF'
        model_label = MODEL_LABELS[model]

        print(f"\nLoading checkpoint data for {model_label} ...")
        data, missing = build_plot_data(model)

        if missing:
            print(f"  WARNING: Missing checkpoints for: {missing}")
        if not data:
            print(f"  No data found for {model_label}. Skipping.")
            continue

        for fig_type in figures:
            ylabel, _ = figure_config[fig_type]
            filename = f'{fig_type}_{model_tag}.png'
            title = f'Comparison of {ylabel} -- {model_label}'
            print(f"  Generating {filename} ...")
            make_bar_figure(data, METHOD_LABELS, COLORS, fig_type,
                            ylabel, title, filename)

    print('\nDone.')


if __name__ == '__main__':
    main()
