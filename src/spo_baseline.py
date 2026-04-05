"""
Baseline: Smart Predict-then-Optimize (SPO+) approach.

Based on: Elmachtoub & Grigas (2022), "Smart Predict, then Optimize",
Management Science, 68(1), 9-26.

Framework: Train a prediction model using the SPO+ surrogate loss, which
directly accounts for the downstream optimization problem (selecting top-k
instances under a resource constraint). The SPO+ loss measures decision
regret rather than prediction error, leading to predictions that produce
better decisions even if they are less accurate point estimates.

For our problem:
- Decision: select at most B(1) instances as positive
- Objective: minimize total misclassification cost
- SPO+ loss: penalizes predictions that lead to suboptimal selections

Since our optimization is a simple top-k selection (knapsack with unit
weights), the optimal solution is to select instances with highest
"benefit" = FN_cost * y_i - FP_cost * (1 - y_i).
"""

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _solve_top_k(scores, k):
    """Solve the top-k selection problem: select k items with highest scores.

    Returns a binary vector z where z[i] = 1 if instance i is selected.
    """
    z = np.zeros(len(scores), dtype=np.float32)
    if k > 0:
        top_idx = np.argsort(scores)[::-1][:k]
        z[top_idx] = 1.0
    return z


class SPOPlusBaseline:
    """SPO+ predict-then-optimize baseline.

    Uses a 2-layer MLP trained with the SPO+ surrogate loss for
    top-k selection under a resource constraint.

    Parameters
    ----------
    cost_matrix : np.ndarray, shape (2, 2)
        Cost matrix: [[TN_cost, FP_cost], [FN_cost, TP_cost]]
    constraint : float
        Maximum fraction of positive predictions allowed.
    hidden_dim : int
        Hidden layer dimension for the MLP.
    n_epochs : int
        Number of training epochs.
    lr : float
        Learning rate.
    batch_size : int
        Training batch size. If None, uses full batch.
    """

    def __init__(self, cost_matrix, constraint,
                 hidden_dim=64, n_epochs=100, lr=0.01,
                 batch_size=None):
        if not HAS_TORCH:
            raise ImportError(
                "PyTorch is required for SPO+. "
                "Install with: pip install torch")
        self.cost_matrix = cost_matrix
        self.constraint = constraint
        self.hidden_dim = hidden_dim
        self.n_epochs = n_epochs
        self.lr = lr
        self.batch_size = batch_size
        self.model = None
        self.scaler_mean = None
        self.scaler_std = None

    def _true_cost_vector(self, y):
        """Compute the true cost vector for the optimization.

        For each instance, the "value" of selecting it as positive:
        - If truly positive (y=1): we avoid FN cost, so benefit = FN_cost
        - If truly negative (y=0): we incur FP cost, so benefit = -FP_cost

        We want to MAXIMIZE total benefit, so the cost vector c_i is:
          c_i = FN_cost * y_i - FP_cost * (1 - y_i)

        Higher c_i = more valuable to select as positive.
        """
        fn_cost = self.cost_matrix[1, 0]
        fp_cost = self.cost_matrix[0, 1]
        c = fn_cost * y - fp_cost * (1 - y)
        return c.astype(np.float32)

    def _spo_plus_loss(self, c_pred, c_true, k):
        """Compute SPO+ surrogate loss for a batch.

        SPO+ loss = max_z { (2*c_pred - c_true)^T z } - c_pred^T z*(c_true)

        where z*(c) = argmax_z c^T z s.t. sum(z) <= k

        For top-k selection, z*(c) just selects the k highest-scoring items.

        Parameters
        ----------
        c_pred : torch.Tensor, shape (batch, n)
            Predicted cost/benefit vectors.
        c_true : torch.Tensor, shape (batch, n)
            True cost/benefit vectors.
        k : int
            Number of items to select.

        Returns
        -------
        loss : torch.Tensor, scalar
        """
        batch_size = c_pred.shape[0]
        total_loss = torch.tensor(0.0, requires_grad=True)

        c_pred_np = c_pred.detach().cpu().numpy()
        c_true_np = c_true.detach().cpu().numpy()

        for i in range(batch_size):
            # z*(c_true): optimal solution under true costs
            z_star = _solve_top_k(c_true_np[i], k)
            z_star_t = torch.tensor(z_star, dtype=torch.float32)

            # z_spo = argmax (2*c_pred - c_true)^T z
            spo_costs = 2.0 * c_pred_np[i] - c_true_np[i]
            z_spo = _solve_top_k(spo_costs, k)
            z_spo_t = torch.tensor(z_spo, dtype=torch.float32)

            # SPO+ loss for this sample
            term1 = torch.dot(2.0 * c_pred[i] - c_true[i], z_spo_t)
            term2 = torch.dot(c_pred[i], z_star_t)
            total_loss = total_loss + term1 - term2

        return total_loss / batch_size

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train the SPO+ model.

        Uses full-batch training on the validation set as the "optimization
        instances" -- for each fold, we predict costs for the validation
        instances and optimize the top-k selection.
        """
        # Standardize features
        self.scaler_mean = X_train.mean(axis=0)
        self.scaler_std = X_train.std(axis=0) + 1e-8
        X_train_s = (X_train - self.scaler_mean) / self.scaler_std

        n_features = X_train_s.shape[1]
        k = int(len(X_train_s) * self.constraint)

        # True cost vector
        c_true = self._true_cost_vector(y_train)

        # Build MLP: input -> hidden -> output (one score per instance)
        self.model = nn.Sequential(
            nn.Linear(n_features, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(self.hidden_dim // 2, 1),
        )

        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

        X_tensor = torch.tensor(X_train_s, dtype=torch.float32)
        c_tensor = torch.tensor(c_true, dtype=torch.float32)

        bs = self.batch_size or len(X_train_s)
        n_batches = max(1, len(X_train_s) // bs)

        self.model.train()
        for epoch in range(self.n_epochs):
            # Shuffle
            perm = np.random.permutation(len(X_train_s))
            epoch_loss = 0.0

            for b in range(n_batches):
                idx = perm[b * bs: (b + 1) * bs]
                X_batch = X_tensor[idx]
                c_batch = c_tensor[idx]

                # Predict scores
                c_pred = self.model(X_batch).squeeze(-1)

                # Batch-level k
                k_batch = max(1, int(len(idx) * self.constraint))

                # SPO+ loss
                loss = self._spo_plus_loss(
                    c_pred.unsqueeze(0), c_batch.unsqueeze(0), k_batch
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

        self.model.eval()

    def predict_scores(self, X):
        """Return predicted benefit scores."""
        X_s = (X - self.scaler_mean) / self.scaler_std
        X_tensor = torch.tensor(X_s, dtype=torch.float32)
        with torch.no_grad():
            scores = self.model(X_tensor).squeeze(-1).numpy()
        return scores

    def predict(self, X):
        """Predict with resource constraint via ranking predicted benefits."""
        scores = self.predict_scores(X)
        n_positive = int(len(X) * self.constraint)

        y_pred = np.zeros(len(X), dtype=float)
        if n_positive > 0:
            top_indices = np.argsort(scores)[::-1][:n_positive]
            y_pred[top_indices] = 1.0
        return y_pred
