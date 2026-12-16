import numpy as np
from scipy.special import expit
from sklearn.tree import DecisionTreeRegressor


class MyGradientBoostingClassifier:
    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        subsample=1.0,
        random_state=42,
        patience=None,
        tol=1e-5,
        min_samples_leaf=5,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.random_state = random_state
        self.patience = patience
        self.tol = tol
        self.min_samples_leaf = min_samples_leaf

    @staticmethod
    def loss(y, raw_prediction):
        return np.mean(np.logaddexp(0.0, (1 - 2 * y) * raw_prediction))

    def fit(self, X, y, X_val=None, y_val=None):
        X, y = np.asarray(X), np.asarray(y, dtype=float)
        valid_parameters = 0 < self.subsample <= 1 and self.learning_rate > 0 and self.n_estimators >= 1
        if not np.all(np.isin(y, [0, 1])) or not valid_parameters:
            raise ValueError("Invalid data or parameters")
        if (X_val is None) != (y_val is None) or (self.patience is not None and X_val is None):
            raise ValueError("Early stopping requires validation data")
        rng = np.random.default_rng(self.random_state)
        prior = np.clip(y.mean(), 1e-12, 1 - 1e-12)
        self.initial_ = np.log(prior / (1 - prior))
        self.classes_ = np.array([0, 1])
        raw = np.full(len(y), self.initial_)
        validate = X_val is not None
        if validate:
            X_val, y_val = np.asarray(X_val), np.asarray(y_val, dtype=float)
            raw_val = np.full(len(y_val), self.initial_)
        self.estimators_ = []
        self.train_loss_ = [self.loss(y, raw)]
        self.val_loss_ = [self.loss(y_val, raw_val)] if validate else []
        best_loss = self.val_loss_[0] if validate else np.inf
        best_iteration, wait = 0, 0
        for iteration in range(self.n_estimators):
            probability = expit(raw)
            residual = y - probability
            if self.subsample < 1:
                size = max(1, int(len(y) * self.subsample))
                indices = rng.choice(len(y), size=size, replace=False)
            else:
                indices = np.arange(len(y))
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=int(rng.integers(2**31 - 1)),
            ).fit(X[indices], residual[indices])
            leaves = tree.apply(X[indices])
            node_count = tree.tree_.node_count
            numerator = np.bincount(leaves, weights=residual[indices], minlength=node_count)
            denominator = np.bincount(
                leaves, weights=probability[indices] * (1 - probability[indices]), minlength=node_count
            )
            gamma = np.clip(numerator / np.maximum(denominator, 1e-12), -10, 10)
            self.estimators_.append((tree, gamma))
            raw += self.learning_rate * gamma[tree.apply(X)]
            self.train_loss_.append(self.loss(y, raw))
            if validate:
                raw_val += self.learning_rate * gamma[tree.apply(X_val)]
                loss = self.loss(y_val, raw_val)
                self.val_loss_.append(loss)
                if loss < best_loss:
                    improvement = best_loss - loss
                    best_loss, best_iteration = loss, iteration + 1
                    wait = 0 if improvement > self.tol else wait + 1
                else:
                    wait += 1
                if self.patience is not None and wait >= self.patience:
                    break
        self.best_iteration_ = best_iteration if validate and self.patience is not None else len(self.estimators_)
        self.estimators_ = self.estimators_[: self.best_iteration_]
        return self

    def decision_function(self, X):
        X = np.asarray(X)
        raw = np.full(len(X), self.initial_)
        for tree, gamma in self.estimators_:
            raw += self.learning_rate * gamma[tree.apply(X)]
        return raw

    def predict_proba(self, X):
        positive = expit(self.decision_function(X))
        return np.column_stack([1 - positive, positive])

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
