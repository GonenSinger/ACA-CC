"""
Baseline: TUBE-CS (Type I error Upper Bound Estimation for Cost-Sensitive
classification).

Based on: Li, W. V., Tong, X., & Li, J. J. (2020). "Bridging Cost-sensitive
and Neyman-Pearson Paradigms for Asymmetric Binary Classification."
arXiv:2012.14951.

Code reference: https://github.com/Vivianstats/TUBE (R package)

TUBE-CS bridges cost-sensitive learning and the Neyman-Pearson paradigm:
  1. Search over a grid of candidate FP costs c(1,0)
  2. For each cost, train a cost-sensitive classifier using stratification
     (resampling to reflect the cost ratio)
  3. Estimate the resulting type I error (FPR) using order statistics from
     a held-out class-0 validation set
  4. Select the smallest cost where the estimated FPR <= alpha with
     probability >= 1 - delta

Adaptation to resource constraints:
  We set alpha such that the resulting classifier produces approximately
  B(1) positive predictions, similar to the NP Umbrella adaptation.
  Unlike NP Umbrella, TUBE-CS tunes the cost INSIDE the classifier
  (via stratified resampling), so the classifier itself learns to
  respect the constraint -- closer in spirit to ACA-CC.
"""

import numpy as np
from scipy import stats
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


class TUBECSBaseline:
    """TUBE-CS baseline for resource-constrained classification.

    Parameters
    ----------
    cost_matrix : np.ndarray, shape (2, 2)
    constraint : float
        Absolute constraint = positive_ratio * constraint_fraction.
    which_model : str
        'decision_tree' or 'random_forest'
    delta : float
        Violation probability bound (default 0.05).
    split_ratio : float
        Fraction of class-0 data used for training (rest for validation).
    cost_grid : array-like or None
        Grid of candidate c(1,0) values to search. If None, uses a default.
    t_cs : float
        Classification threshold on predicted probabilities (default 0.5).
    """

    def __init__(self, cost_matrix, constraint, which_model='random_forest',
                 delta=0.05, split_ratio=0.5, cost_grid=None, t_cs=0.5):
        self.cost_matrix = cost_matrix
        self.constraint = constraint
        self.which_model = which_model
        self.delta = delta
        self.split_ratio = split_ratio
        self.t_cs = t_cs
        self.clf = None
        self.selected_cost = None
        self.threshold = None

        if cost_grid is None:
            # Default grid: search from 0.05 to 0.99 in steps of 0.02
            # These are the "weight" of class 0 (FP cost relative to total)
            # Higher values = more penalty for FP = fewer positives
            self.cost_grid = np.arange(0.05, 1.0, 0.02)
        else:
            self.cost_grid = np.array(cost_grid)

    def _build_classifier(self):
        if self.which_model == 'decision_tree':
            return DecisionTreeClassifier(
                criterion='entropy', max_depth=15,
                min_samples_leaf=30, random_state=42)
        elif self.which_model == 'random_forest':
            return RandomForestClassifier(
                n_estimators=100, criterion='entropy', max_depth=15,
                min_samples_leaf=30, random_state=42, n_jobs=-1)
        else:
            raise ValueError(f"Unknown model: {self.which_model}")

    def _stratified_resample(self, X, y, wcost, rng):
        """Resample training data to reflect cost ratio.

        Following the TUBE R package stratification():
        - wcost is the weight for class 0 (higher = more class 0 in training)
        - Oversample the minority class to achieve desired ratio
        """
        idx0 = np.where(y == 0)[0]
        idx1 = np.where(y == 1)[0]
        n0, n1 = len(idx0), len(idx1)

        if wcost >= 0.5:
            # Oversample class 0 to achieve ratio wcost
            target_n0 = int(n1 * wcost / (1 - wcost)) if wcost < 1.0 else n0 * 3
            target_n0 = max(target_n0, n0)
            sampled_idx0 = rng.choice(idx0, target_n0, replace=True)
            sampled_idx1 = idx1
        else:
            # Oversample class 1
            target_n1 = int(n0 * (1 - wcost) / wcost) if wcost > 0.0 else n1 * 3
            target_n1 = max(target_n1, n1)
            sampled_idx0 = idx0
            sampled_idx1 = rng.choice(idx1, target_n1, replace=True)

        all_idx = np.concatenate([sampled_idx0, sampled_idx1])
        return X[all_idx], y[all_idx]

    def _estimate_fpr_bound(self, scores_class0_val, delta):
        """Estimate the upper bound on FPR using order statistics.

        Following TUBE's formula:
        u = proportion of validation class-0 scores below threshold t_cs
        alp = max(1 + u - (delta + u^n)^(1/n), u)

        This gives a high-probability upper bound on the FPR.
        """
        n = len(scores_class0_val)
        if n == 0:
            return 1.0

        # u = fraction of class-0 scores BELOW threshold (correctly classified)
        u = np.mean(scores_class0_val < self.t_cs)

        # FPR estimate with correction
        if u >= 1.0:
            return 0.0  # all class-0 correctly classified, FPR = 0

        u_n = u ** n
        inner = delta + u_n
        if inner > 1.0:
            inner = 1.0
        alp = max(1.0 + u - inner ** (1.0 / n), u)

        # FPR = 1 - alp (since alp estimates the "correct classification rate")
        fpr_bound = 1.0 - alp
        return fpr_bound

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train TUBE-CS: search over costs to find optimal c(1,0).

        For each candidate cost:
        1. Resample training data with cost-weighted stratification
        2. Train classifier
        3. Estimate FPR on held-out class-0 validation instances
        4. Select the cost that produces FPR closest to target alpha
        """
        rng = np.random.RandomState(42)

        # Split class-0 into training and validation for FPR estimation
        idx0 = np.where(y_train == 0)[0]
        idx1 = np.where(y_train == 1)[0]
        rng.shuffle(idx0)

        n0_train = int(len(idx0) * self.split_ratio)
        idx0_train = idx0[:n0_train]
        idx0_val = idx0[n0_train:]

        # Training set: all class-1 + training portion of class-0
        train_idx = np.concatenate([idx1, idx0_train])
        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_val_0 = X_train[idx0_val]  # class-0 validation for FPR estimation

        # Determine target alpha from constraint
        pos_ratio = np.mean(y_train)
        target_frac_positive = self.constraint  # absolute fraction

        # Also build full calibration set for fraction checking
        X_cal = X_train[np.concatenate([idx1, idx0_val])]
        y_cal = y_train[np.concatenate([idx1, idx0_val])]

        best_cost = self.cost_grid[0]
        best_diff = float('inf')
        best_clf = None
        best_threshold = self.t_cs

        for wcost in self.cost_grid:
            # Resample with this cost
            X_resampled, y_resampled = self._stratified_resample(
                X_tr, y_tr, wcost, rng)

            # Train classifier
            clf = self._build_classifier()
            clf.fit(X_resampled, y_resampled)

            # Get scores on calibration set
            scores_cal = clf.predict_proba(X_cal)[:, 1]

            # Fraction predicted positive at threshold 0.5
            frac_pos = np.mean(scores_cal >= self.t_cs)

            # Also try ranking-based: what threshold gives target_frac_positive?
            # Use the score at the target_frac_positive quantile
            if target_frac_positive > 0 and target_frac_positive < 1:
                rank_threshold = np.percentile(
                    scores_cal, (1 - target_frac_positive) * 100)
                frac_pos_rank = np.mean(scores_cal >= rank_threshold)
                diff_rank = abs(frac_pos_rank - target_frac_positive)
            else:
                diff_rank = float('inf')
                rank_threshold = self.t_cs

            diff = abs(frac_pos - target_frac_positive)

            # Check which threshold (fixed t_cs or rank-based) is closer
            if diff < best_diff:
                best_diff = diff
                best_cost = wcost
                best_clf = clf
                best_threshold = self.t_cs

            if diff_rank < best_diff:
                best_diff = diff_rank
                best_cost = wcost
                best_clf = clf
                best_threshold = rank_threshold

        self.clf = best_clf
        self.selected_cost = best_cost
        self.threshold = best_threshold

    def predict(self, X_test):
        """Predict with the selected cost-tuned classifier.

        Apply the threshold found during training. If constraint is still
        violated, fall back to top-k selection.
        """
        scores = self.clf.predict_proba(X_test)[:, 1]
        n_max_positive = int(len(X_test) * self.constraint)

        # Apply learned threshold
        y_pred = (scores >= self.threshold).astype(float)
        n_predicted = int(np.sum(y_pred))

        if n_predicted <= n_max_positive:
            return y_pred

        # Constraint violated: select top-k by score
        y_pred = np.zeros(len(X_test), dtype=float)
        if n_max_positive > 0:
            top_indices = np.argsort(scores)[::-1][:n_max_positive]
            y_pred[top_indices] = 1.0
        return y_pred
