"""
Cost-sensitive classification models with resource constraints.

Implements the Adaptive Cost-sensitive Approach for Constrained Classification
(ACA-CC) framework:

- CostSensitiveDecisionTreeClassifier: a decision tree that splits based on
  misclassification costs rather than impurity.
- CostSensitiveRandomForestClassifier: an ensemble of cost-sensitive trees.
- ConstrainedCS: the ACA-CC wrapper that iteratively adjusts the cost matrix
  to satisfy a resource constraint on the number of positive predictions.
- Constrained: a thin wrapper for any sklearn classifier that adds
  constraint-aware prediction.
"""

import numpy as np
import copy
import numbers
import six
from copy import deepcopy
from sklearn.base import BaseEstimator, ClassifierMixin
from joblib import Parallel, delayed

from src.metrics import cost_loss
from src.utils import prepare_for_cost_cle, find_effective_threshold, prediction_up_to_constraint


# ---------------------------------------------------------------------------
# Cost-Sensitive Decision Tree
# ---------------------------------------------------------------------------

class CostSensitiveDecisionTreeClassifier(BaseEstimator):

    def __init__(self,
                 criterion='direct_cost',
                 criterion_weight=False,
                 num_pct=100,
                 max_features=None,
                 max_depth=None,
                 min_samples_split=2,
                 min_samples_leaf=1,
                 min_gain=0.001,
                 pruned=True):

        self.criterion = criterion
        self.criterion_weight = criterion_weight
        self.num_pct = num_pct
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = min_gain
        self.pruned = pruned

        self.n_features_ = None
        self.max_features_ = None
        self.tree_ = []

    def set_param(self, attribute, value):
        setattr(self, attribute, value)

    def _node_cost(self, y_true, cost_mat):
        n_samples = len(y_true)

        costs = np.zeros(2)
        costs[0] = cost_loss(y_true, np.zeros(y_true.shape), cost_mat)
        costs[1] = cost_loss(y_true, np.ones(y_true.shape), cost_mat)

        pi = np.array([1 - y_true.mean(), y_true.mean()])

        if self.criterion == 'direct_cost':
            costs = costs
        elif self.criterion == 'pi_cost':
            costs *= pi
        elif self.criterion == 'gini_cost':
            costs *= pi ** 2
        elif self.criterion in 'entropy_cost':
            if pi[0] == 0 or pi[1] == 0:
                costs *= 0
            else:
                costs *= -np.log(pi)

        y_pred = np.argmin(costs)

        n_positives = y_true.sum()
        y_prob = (n_positives + 1.0) / (n_samples + 2.0)

        return costs[y_pred], y_pred, y_prob

    def _calculate_gain(self, cost_base, y_true, X, cost_mat, split):
        if cost_base == 0.0:
            return 0.0, int(np.sign(y_true.mean() - 0.5) == 1)

        j, l = split
        filter_Xl = (X[:, j] <= l)
        filter_Xr = ~filter_Xl
        n_samples, n_features = X.shape

        if np.nonzero(filter_Xl)[0].shape[0] in [0, n_samples]:
            return 0.0, 0.0

        Xl_cost, Xl_pred, _ = self._node_cost(y_true[filter_Xl], cost_mat[filter_Xl, :])
        Xr_cost, _, _ = self._node_cost(y_true[filter_Xr], cost_mat[filter_Xr, :])

        if self.criterion_weight:
            n_samples_Xl = np.nonzero(filter_Xl)[0].shape[0]
            Xl_w = n_samples_Xl * 1.0 / n_samples
            Xr_w = 1 - Xl_w
            gain = round((cost_base - (Xl_w * Xl_cost + Xr_w * Xr_cost)) / cost_base, 6)
        else:
            gain = round((cost_base - (Xl_cost + Xr_cost)) / cost_base, 6)

        return gain, Xl_pred

    def _best_split(self, y_true, X, cost_mat):
        n_samples, n_features = X.shape
        num_pct = self.num_pct

        cost_base, y_pred, y_prob = self._node_cost(y_true, cost_mat)

        gains = np.zeros((n_features, num_pct))
        pred = np.zeros((n_features, num_pct))
        splits = np.zeros((n_features, num_pct))

        selected_features = np.arange(0, self.n_features_)
        np.random.shuffle(selected_features)
        selected_features = selected_features[:self.max_features_]
        selected_features.sort()

        for j in selected_features:
            splits[j, :] = np.percentile(X[:, j], np.arange(0, 100, 100.0 / num_pct).tolist())

            for l in range(num_pct):
                if l == 0 or (l > 0 and splits[j, l] != splits[j, l - 1]):
                    split = (j, splits[j, l])
                    gains[j, l], pred[j, l] = self._calculate_gain(
                        cost_base, y_true, X, cost_mat, split
                    )

        best_split = np.unravel_index(gains.argmax(), gains.shape)
        return (best_split[0], splits[best_split]), gains.max(), pred[best_split], y_pred, y_prob

    def _tree_grow(self, y_true, X, cost_mat, level=0):
        if len(X.shape) == 1:
            tree = dict(y_pred=y_true, y_prob=0.5, level=level, split=-1, n_samples=1, gain=0)
            return tree

        split, gain, Xl_pred, y_pred, y_prob = self._best_split(y_true, X, cost_mat)
        n_samples, n_features = X.shape

        tree = dict(y_pred=y_pred, y_prob=y_prob, level=level, split=-1,
                    n_samples=n_samples, gain=gain)

        if gain < self.min_gain:
            return tree
        if self.max_depth is not None:
            if level >= self.max_depth:
                return tree
        if n_samples <= self.min_samples_split:
            return tree

        j, l = split
        filter_Xl = (X[:, j] <= l)
        filter_Xr = ~filter_Xl
        n_samples_Xl = np.nonzero(filter_Xl)[0].shape[0]
        n_samples_Xr = np.nonzero(filter_Xr)[0].shape[0]

        if min(n_samples_Xl, n_samples_Xr) <= self.min_samples_leaf:
            return tree

        tree['split'] = split
        tree['node'] = self.tree_.n_nodes
        self.tree_.n_nodes += 1

        tree['sl'] = self._tree_grow(y_true[filter_Xl], X[filter_Xl], cost_mat[filter_Xl], level + 1)
        tree['sr'] = self._tree_grow(y_true[filter_Xr], X[filter_Xr], cost_mat[filter_Xr], level + 1)

        return tree

    class _tree_class:
        def __init__(self):
            self.n_nodes = 0
            self.tree = dict()
            self.tree_pruned = dict()
            self.nodes = []
            self.n_nodes_pruned = 0

    def fit(self, X, y, cost_mat, check_input=False):
        n_samples, self.n_features_ = X.shape
        self.tree_ = self._tree_class()

        if isinstance(self.max_features, six.string_types):
            if self.max_features == "auto":
                max_features = max(1, int(np.sqrt(self.n_features_)))
            elif self.max_features == "sqrt":
                max_features = max(1, int(np.sqrt(self.n_features_)))
            elif self.max_features == "log2":
                max_features = max(1, int(np.log2(self.n_features_)))
            else:
                raise ValueError(
                    'Invalid value for max_features. Allowed string '
                    'values are "auto", "sqrt" or "log2".')
        elif self.max_features is None:
            max_features = self.n_features_
        elif isinstance(self.max_features, (numbers.Integral, np.integer)):
            max_features = self.max_features
        else:
            if self.max_features > 0.0:
                max_features = max(1, int(self.max_features * self.n_features_))
            else:
                max_features = 1

        self.max_features_ = max_features
        self.tree_.tree = self._tree_grow(y, X, cost_mat)

        if self.pruned:
            self.pruning(X, y, cost_mat)

        self.classes_ = np.array([0, 1])
        return self

    def _nodes(self, tree):
        def recourse(temp_tree_, nodes):
            if isinstance(temp_tree_, dict):
                if temp_tree_['split'] != -1:
                    nodes.append(temp_tree_['node'])
                    if temp_tree_['split'] != -1:
                        for k in ['sl', 'sr']:
                            recourse(temp_tree_[k], nodes)
            return None

        nodes_ = []
        recourse(tree, nodes_)
        return nodes_

    def _classify(self, X, tree, proba=False):
        n_samples, n_features = X.shape
        predicted = np.ones(n_samples)

        if tree['split'] == -1:
            if not proba:
                predicted = predicted * tree['y_pred']
            else:
                predicted = predicted * tree['y_prob']
        else:
            j, l = tree['split']
            filter_Xl = (X[:, j] <= l)
            filter_Xr = ~filter_Xl
            n_samples_Xl = np.nonzero(filter_Xl)[0].shape[0]
            n_samples_Xr = np.nonzero(filter_Xr)[0].shape[0]

            if n_samples_Xl == 0:
                predicted[filter_Xr] = self._classify(X[filter_Xr, :], tree['sr'], proba)
            elif n_samples_Xr == 0:
                predicted[filter_Xl] = self._classify(X[filter_Xl, :], tree['sl'], proba)
            else:
                predicted[filter_Xl] = self._classify(X[filter_Xl, :], tree['sl'], proba)
                predicted[filter_Xr] = self._classify(X[filter_Xr, :], tree['sr'], proba)

        return predicted

    def predict(self, X):
        if self.pruned:
            tree_ = self.tree_.tree_pruned
        else:
            tree_ = self.tree_.tree
        return self._classify(X, tree_, proba=False)

    def predict_proba(self, X):
        n_samples, n_features = X.shape
        prob = np.zeros((n_samples, 2))

        if self.pruned:
            tree_ = self.tree_.tree_pruned
        else:
            tree_ = self.tree_.tree

        prob[:, 1] = self._classify(X, tree_, proba=True)
        prob[:, 0] = 1 - prob[:, 1]
        return prob

    def _delete_node(self, tree, node):
        temp_tree = copy.deepcopy(tree)

        def recourse(temp_tree_, del_node):
            if isinstance(temp_tree_, dict):
                if temp_tree_['split'] != -1:
                    if temp_tree_['node'] == del_node:
                        del temp_tree_['sr']
                        del temp_tree_['sl']
                        del temp_tree_['node']
                        temp_tree_['split'] = -1
                    else:
                        for k in ['sl', 'sr']:
                            recourse(temp_tree_[k], del_node)
            return None

        recourse(temp_tree, node)
        return temp_tree

    def _pruning(self, X, y_true, cost_mat):
        nodes = self._nodes(self.tree_.tree_pruned)
        n_nodes = len(nodes)
        gains = np.zeros(n_nodes)

        y_pred = self._classify(X, self.tree_.tree_pruned)
        cost_base = cost_loss(y_true, y_pred, cost_mat)

        for m, node in enumerate(nodes):
            temp_tree = self._delete_node(self.tree_.tree_pruned, node)
            y_pred = self._classify(X, temp_tree)
            nodes_pruned = self._nodes(temp_tree)

            gain = (cost_base - cost_loss(y_true, y_pred, cost_mat)) / cost_base
            gain_size = (len(nodes) - len(nodes_pruned)) * 1.0 / len(nodes)
            gains[m] = gain * gain_size

        best_gain = np.max(gains)
        best_node = nodes[int(np.argmax(gains))]

        if best_gain > self.min_gain:
            self.tree_.tree_pruned = self._delete_node(self.tree_.tree_pruned, best_node)
            if best_node != 0:
                self._pruning(X, y_true, cost_mat)

    def pruning(self, X, y, cost_mat):
        self.tree_.tree_pruned = copy.deepcopy(self.tree_.tree)
        if self.tree_.n_nodes > 0:
            self._pruning(X, y, cost_mat)
            nodes_pruned = self._nodes(self.tree_.tree_pruned)
            self.tree_.n_nodes_pruned = len(nodes_pruned)


# ---------------------------------------------------------------------------
# Cost-Sensitive Random Forest
# ---------------------------------------------------------------------------

class CostSensitiveRandomForestClassifier(BaseEstimator):

    def __init__(self,
                 n_estimators=100,
                 criterion='direct_cost',
                 criterion_weight=False,
                 num_pct=100,
                 max_features='sqrt',
                 max_depth=None,
                 min_samples_split=2,
                 min_samples_leaf=1,
                 min_gain=0.001,
                 pruned=True,
                 bootstrap=True,
                 n_jobs=None,
                 random_state=None):

        self.n_estimators = n_estimators
        self.criterion = criterion
        self.criterion_weight = criterion_weight
        self.num_pct = num_pct
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = min_gain
        self.pruned = pruned
        self.bootstrap = bootstrap
        self.n_jobs = n_jobs
        self.random_state = random_state

        self.trees_ = []
        self.classes_ = None

    def _bootstrap_sample(self, X, y, cost_mat):
        n_samples = X.shape[0]
        indices = np.random.choice(np.arange(n_samples), size=n_samples, replace=True)
        return X[indices], y[indices], cost_mat

    def fit(self, X, y, cost_mat):
        np.random.seed(self.random_state)
        self.classes_ = np.unique(y)

        self.trees_ = Parallel(n_jobs=self.n_jobs)(
            delayed(self._train_tree)(X, y, cost_mat, i)
            for i in range(self.n_estimators)
        )
        return self

    def _train_tree(self, X, y, cost_mat, tree_idx):
        if self.bootstrap:
            X_sample, y_sample, cost_mat_sample = self._bootstrap_sample(X, y, cost_mat)
        else:
            X_sample, y_sample, cost_mat_sample = X, y, cost_mat

        tree = CostSensitiveDecisionTreeClassifier(
            criterion=self.criterion,
            criterion_weight=self.criterion_weight,
            num_pct=self.num_pct,
            max_features=self.max_features,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            min_gain=self.min_gain,
            pruned=self.pruned
        )
        return tree.fit(X_sample, y_sample, cost_mat_sample)

    def predict(self, X):
        predictions = np.array([tree.predict(X) for tree in self.trees_])
        majority_predictions = (
            np.sum(predictions, axis=0) > (len(self.trees_) / 2)
        ).astype(int)
        return majority_predictions

    def predict_proba(self, X):
        probs = np.array([tree.predict_proba(X) for tree in self.trees_])
        return np.mean(probs, axis=0)


# ---------------------------------------------------------------------------
# ConstrainedCS -- ACA-CC and baselines wrapper
# ---------------------------------------------------------------------------

class ConstrainedCS(BaseEstimator):

    def __init__(self,
                 constraint: float,
                 method: str = '',
                 which_model: str = '',
                 **model_params):
        """
        Parameters
        ----------
        constraint : float in [0, 1]
            Maximum allowed ratio of positive predictions.
        method : str
            One of: 'bisection', 'fixed_cost_change', 'adaptive_cost_change',
            'initial_model'.
        which_model : str
            One of: 'decision_tree', 'random_forest'.
        **model_params
            Hyper-parameters forwarded to the underlying classifier.
        """
        assert 0 <= constraint <= 1, "Constraint must be between 0 and 1"
        assert method in ('bisection', 'fixed_cost_change',
                          'adaptive_cost_change', 'initial_model'), \
            "Method must be 'bisection', 'fixed_cost_change', " \
            "'adaptive_cost_change' or 'initial_model'"
        assert which_model in ('random_forest', 'decision_tree'), \
            "Model must be 'random_forest' or 'decision_tree'"

        self.method = method
        self.constraint = constraint
        self.model_params = model_params
        self.which_model = which_model

    def fit_model(self,
                  X_test: np.ndarray,
                  X: np.ndarray,
                  y: np.ndarray,
                  cfn: int,
                  cfp: int,
                  gamma: float = 0.5,
                  epsilon: float = 1,
                  tolerance: float = 0.01,
                  lower_bound: float = 0,
                  upper_bound: float = 100,
                  max_iter: int = 100):
        """
        Parameters
        ----------
        X_test : np.ndarray
            Validation dataset used to compute the effective threshold.
        X : np.ndarray
            Training dataset.
        y : np.ndarray
            Training labels.
        cfn : int
            Initial cost of false negatives.
        cfp : int
            Initial cost of false positives.
        gamma : float
            Sensitivity parameter for the adaptive cost change method.
        epsilon : float
            Step size for the fixed cost change method.
        tolerance, lower_bound, upper_bound : float
            Parameters for the bisection method.
        """
        threshold = 0.1
        effective_threshold = 1.0
        iter = 0

        delta_threshold = []
        models = []

        while True:
            # Bisection runs until the search interval is smaller than tolerance.
            # All other methods run until effective_threshold <= threshold.
            if iter > 0:
                if iter >= max_iter:
                    break
                if self.method == 'bisection':
                    if abs(effective_threshold - threshold) < tolerance or abs(upper_bound - lower_bound) < tolerance:
                        break
                else:
                    if effective_threshold - threshold <= 0:
                        break

            iter += 1
            threshold = max(min(cfp / (cfp + cfn), 1), 0)
            cost_matrix = np.array([[0, cfp],
                                    [cfn, 0]])

            if self.which_model == 'decision_tree':
                model_i = CostSensitiveDecisionTreeClassifier()
            else:
                model_i = CostSensitiveRandomForestClassifier()

            model_i.set_params(**self.model_params)
            model_i.fit(X, y, cost_mat=prepare_for_cost_cle(len(X), cost_matrix))

            if self.method == 'initial_model':
                break

            y_pred_train = model_i.predict_proba(X_test)[:, 1]
            effective_threshold = find_effective_threshold(y_pred_train, self.constraint, threshold)

            # Early exit: constraint already satisfied -- keep c(1,0) at its current value
            if self.method != 'bisection' and effective_threshold <= threshold:
                delta_threshold.append(effective_threshold - threshold)
                models.append(model_i)
                break

            if self.method == 'adaptive_cost_change':
                f = np.exp(-gamma * (threshold - effective_threshold) /
                           (threshold * (1 - threshold)))
                cfp = cfp * f
            if self.method == 'fixed_cost_change':
                cfp = cfp + epsilon
            if self.method == 'bisection':
                if effective_threshold <= threshold:
                    upper_bound = cfp
                    cfp = (cfp + lower_bound) / 2
                else:
                    lower_bound = cfp
                    cfp = (cfp + upper_bound) / 2

            delta_threshold.append(effective_threshold - threshold)
            models.append(model_i)

        if self.method == 'adaptive_cost_change':
            self.best_model_ = deepcopy(models[np.argmin(np.abs(delta_threshold))])
        else:
            self.best_model_ = deepcopy(model_i)

        self.cfp_ = cfp
        self.threshold_ = threshold
        return self.cfp_, iter

    def predict(self, X):
        y_pred = self.best_model_.predict_proba(X)[:, 1]
        y_pred = prediction_up_to_constraint(y_pred, self.constraint)
        return y_pred


# ---------------------------------------------------------------------------
# Constrained -- thin wrapper for any ClassifierMixin
# ---------------------------------------------------------------------------

class Constrained(BaseEstimator):

    def __init__(self, model: ClassifierMixin) -> None:
        self.model = model

    def fit(self, X, y=None, **fit_params):
        self.model_ = deepcopy(self.model)
        self.model_.fit(X, y, **fit_params)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict_constrained(self,
                            X: np.ndarray,
                            constraint: float) -> np.ndarray:
        y_pred = self.predict_proba(X)[:, 1]
        return prediction_up_to_constraint(y_pred, constraint)
