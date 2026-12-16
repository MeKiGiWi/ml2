import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier


class MyBaggingClassifier:
    def __init__(
        self,
        base_estimator=None,
        n_estimators=50,
        max_samples=1.0,
        max_features=1.0,
        random_state=42,
    ):
        self.base_estimator = base_estimator or DecisionTreeClassifier()
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_features = max_features
        self.random_state = random_state

    @staticmethod
    def _size(value, total):
        size = int(value * total) if isinstance(value, (float, np.floating)) else int(value)
        if not 1 <= size <= total:
            raise ValueError("Invalid subsample size")
        return size

    def _proba(self, model, X):
        result = np.zeros((len(X), len(self.classes_)))
        result[:, np.searchsorted(self.classes_, model.classes_)] = model.predict_proba(X)
        return result

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        n_samples, n_features = X.shape
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be positive")
        sample_size = self._size(self.max_samples, n_samples)
        feature_size = self._size(self.max_features, n_features)
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        self.estimators_, self.features_ = [], []
        probability_sum = np.zeros((n_samples, len(self.classes_)))
        self.oob_counts_ = np.zeros(n_samples, dtype=int)
        for _ in range(self.n_estimators):
            rows = rng.choice(n_samples, size=sample_size, replace=True)
            columns = rng.choice(n_features, size=feature_size, replace=False)
            model = clone(self.base_estimator)
            if "random_state" in model.get_params():
                model.set_params(random_state=int(rng.integers(2**31 - 1)))
            model.fit(X[rows][:, columns], y[rows])
            self.estimators_.append(model)
            self.features_.append(columns)
            oob = np.flatnonzero(np.bincount(rows, minlength=n_samples) == 0)
            if len(oob):
                probability_sum[oob] += self._proba(model, X[oob][:, columns])
                self.oob_counts_[oob] += 1
        valid = self.oob_counts_ > 0
        self.oob_decision_function_ = np.full_like(probability_sum, np.nan)
        self.oob_decision_function_[valid] = probability_sum[valid] / self.oob_counts_[valid, None]
        self.oob_score_ = (
            np.mean(y[valid] == self.classes_[probability_sum[valid].argmax(axis=1)])
            if valid.any() else np.nan
        )
        has_both_classes = len(np.unique(y[valid])) == 2
        self.oob_auc_ = (
            roc_auc_score(y[valid], self.oob_decision_function_[valid, 1])
            if len(self.classes_) == 2 and has_both_classes else np.nan
        )
        return self

    def predict_proba(self, X):
        X = np.asarray(X)
        if not self.estimators_:
            raise ValueError("The model is not fitted")
        return np.mean([
            self._proba(model, X[:, columns])
            for model, columns in zip(self.estimators_, self.features_)
        ], axis=0)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
