from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .data import SEED, encoder


def boosting_models():
    return {
        "sklearn": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=SEED
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=4, num_leaves=15,
            random_state=SEED, n_jobs=1, verbosity=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=4, tree_method="hist",
            eval_metric="logloss", random_state=SEED, n_jobs=1
        ),
        "CatBoost": CatBoostClassifier(
            iterations=100, learning_rate=0.1, depth=4, verbose=False,
            random_seed=SEED, thread_count=1, allow_writing_files=False
        ),
    }


def make_pipeline(model, X):
    return Pipeline([("preprocess", encoder(X)), ("model", clone(model))])


def tuned_catboost(X):
    model = CatBoostClassifier(
        iterations=100, learning_rate=0.15, depth=5, verbose=False,
        random_seed=SEED, thread_count=1, allow_writing_files=False
    )
    return make_pipeline(model, X)
