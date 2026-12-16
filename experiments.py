import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.tree import DecisionTreeClassifier

from .data import SEED, encoder, load_data
from .metrics import classification_metrics, validate_metrics
from .model_zoo import boosting_models, make_pipeline
from .models import MyBaggingClassifier, MyGradientBoostingClassifier


def timer_fit(model, X, y, *args):
    started = perf_counter()
    model.fit(X, y, *args)
    return model, perf_counter() - started


def run_bagging(A, ya, B, yb):
    base = DecisionTreeClassifier(max_depth=6, min_samples_leaf=5)
    rows = []
    for n_estimators in [10, 30, 60]:
        for fraction in [0.6, 1.0]:
            model = MyBaggingClassifier(base, n_estimators, fraction, 0.8, SEED)
            model, fit_seconds = timer_fit(model, A, ya)
            rows.append({
                "n": n_estimators, "max_samples": fraction,
                "ROC_AUC": classification_metrics(yb, model.predict_proba(B)[:, 1])["ROC_AUC"],
                "OOB_AUC": model.oob_auc_, "OOB_accuracy": model.oob_score_,
                "OOB_coverage": float((model.oob_counts_ > 0).mean()), "fit_s": fit_seconds,
            })
    comparison = []
    models = [
        ("MyBagging", MyBaggingClassifier(base, 60, 0.6, 0.8, SEED)),
        ("sklearn", BaggingClassifier(
            estimator=base, n_estimators=60, max_samples=0.6, max_features=0.8,
            bootstrap=True, oob_score=True, random_state=SEED, n_jobs=1
        )),
    ]
    for name, model in models:
        model, fit_seconds = timer_fit(model, A, ya)
        oob = model.oob_decision_function_
        valid = np.isfinite(oob).all(axis=1) & (oob.sum(axis=1) > 0)
        comparison.append({
            "model": name,
            "ROC_AUC": classification_metrics(yb, model.predict_proba(B)[:, 1])["ROC_AUC"],
            "OOB_AUC": classification_metrics(ya[valid], oob[valid, 1])["ROC_AUC"],
            "OOB_accuracy": float(np.mean(ya[valid] == model.classes_[oob[valid].argmax(axis=1)])),
            "OOB_coverage": float(valid.mean()), "fit_s": fit_seconds,
        })
    small = MyBaggingClassifier(n_estimators=1, random_state=SEED).fit(A[:20], ya[:20])
    assert np.isnan(small.oob_decision_function_[small.oob_counts_ == 0]).all()
    first = MyBaggingClassifier(base, 3, 0.6, 0.8, SEED).fit(A, ya)
    second = MyBaggingClassifier(base, 3, 0.6, 0.8, SEED).fit(A, ya)
    np.testing.assert_allclose(first.predict_proba(B), second.predict_proba(B))
    return {"parameter_study": rows, "sklearn_comparison": comparison}


def run_boosting(A, ya, B, yb):
    settings = [(3, 0.1, 0.8), (1, 0.1, 0.8), (5, 0.1, 0.8), (3, 0.05, 0.8), (3, 0.2, 0.8), (3, 0.1, 0.5), (3, 0.1, 1.0)]
    rows, models = [], {}
    for depth, learning_rate, subsample in settings:
        model = MyGradientBoostingClassifier(100, learning_rate, depth, subsample, SEED, patience=12)
        model, fit_seconds = timer_fit(model, A, ya, B, yb)
        rows.append({
            "depth": depth, "learning_rate": learning_rate, "subsample": subsample,
            "ROC_AUC": classification_metrics(yb, model.predict_proba(B)[:, 1])["ROC_AUC"],
            "attempted": len(model.val_loss_) - 1, "best_iteration": model.best_iteration_,
            "val_loss": min(model.val_loss_), "fit_s": fit_seconds,
        })
        models[(depth, learning_rate, subsample)] = model
    comparison = []
    candidates = [
        ("MyGB", MyGradientBoostingClassifier(80, 0.1, 3, 0.8, SEED)),
        ("sklearn GB", GradientBoostingClassifier(
            n_estimators=80, learning_rate=0.1, max_depth=3, subsample=0.8,
            min_samples_leaf=5, random_state=SEED
        )),
    ]
    for name, model in candidates:
        model, fit_seconds = timer_fit(model, A, ya)
        comparison.append({
            "model": name, "fit_s": fit_seconds,
            "ROC_AUC": classification_metrics(yb, model.predict_proba(B)[:, 1])["ROC_AUC"],
        })
    for model in models.values():
        assert np.isclose(model.loss(yb, model.decision_function(B)), min(model.val_loss_))
    stopped = MyGradientBoostingClassifier(n_estimators=30, patience=3).fit(A, ya, B, 1 - yb)
    assert len(stopped.val_loss_) - 1 < 30
    assert np.isclose(stopped.loss(1 - yb, stopped.decision_function(B)), min(stopped.val_loss_))
    assert np.isfinite(MyGradientBoostingClassifier.loss(np.array([0, 1]), np.array([1000.0, -1000.0])))
    return {"parameter_study": rows, "sklearn_comparison": comparison}


def compare_libraries(X, y):
    cv = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED).split(X, y))
    rows = []
    for name, model in boosting_models().items():
        for fold, (train, valid) in enumerate(cv, 1):
            pipeline = make_pipeline(model, X)
            pipeline, fit_seconds = timer_fit(pipeline, X.iloc[train], y[train])
            started = perf_counter()
            probability = pipeline.predict_proba(X.iloc[valid])[:, 1]
            predict_seconds = perf_counter() - started
            rows.append({
                "model": name, "fold": fold, **classification_metrics(y[valid], probability),
                "fit_s": fit_seconds, "predict_s": predict_seconds,
            })
    return cv, rows


def search_hyperparameters(X, y, cv, selected):
    models = boosting_models()
    count_name = "iterations" if selected == "CatBoost" else "n_estimators"
    depth_name = "depth" if selected == "CatBoost" else "max_depth"
    count, depth, learning_rate = ["model__" + name for name in [count_name, depth_name, "learning_rate"]]
    grid = {count: [100, 200], depth: [3, 5], learning_rate: [0.05, 0.15]}
    space = {
        count: [80, 100, 150, 200, 300], depth: [2, 3, 4, 5, 6],
        learning_rate: [0.03, 0.05, 0.08, 0.1, 0.15, 0.2],
    }
    base = make_pipeline(models[selected], X)
    results = []
    searches = [
        ("GridSearch", GridSearchCV(base, grid, scoring="roc_auc", cv=cv, n_jobs=1, refit=False, error_score="raise")),
        ("RandomSearch", RandomizedSearchCV(base, space, n_iter=8, scoring="roc_auc", cv=cv, n_jobs=1, refit=False, random_state=SEED, error_score="raise")),
    ]
    for name, search in searches:
        search, seconds = timer_fit(search, X, y)
        results.append({
            "method": name, "params": search.best_params_, "ROC_AUC": search.best_score_,
            "configurations": len(search.cv_results_["params"]), "search_s": seconds,
        })
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {key: trial.suggest_categorical(key, values) for key, values in space.items()}
        model = clone(base).set_params(**params)
        return cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=1, error_score="raise").mean()

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=4)
    )
    started = perf_counter()
    study.optimize(objective, n_trials=8)
    results.append({
        "method": "Optuna", "params": study.best_params, "ROC_AUC": study.best_value,
        "configurations": len(study.trials), "search_s": perf_counter() - started,
    })
    return results


def main():
    parser = argparse.ArgumentParser(description="Reproduce lab2 experiments")
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "artifacts")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(args.data)
    X_dev, y_dev = data["X_dev"], data["y_dev"]
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED
    )
    transform = encoder(X_train).fit(X_train)
    A, B = transform.transform(X_train), transform.transform(X_valid)
    results = {"bagging": run_bagging(A, y_train, B, y_valid)}
    print("Bagging completed")
    results["gradient_boosting"] = run_boosting(A, y_train, B, y_valid)
    print("Gradient boosting completed")
    cv, comparison = compare_libraries(X_dev, y_dev)
    results["library_comparison"] = comparison
    selected = pd.DataFrame(comparison).groupby("model")["ROC_AUC"].mean().idxmax()
    results["selected_model"] = selected
    print(f"Library comparison completed; selected {selected}")
    results["hyperparameter_search"] = search_hyperparameters(X_dev, y_dev, cv, selected)
    results["metric_tests"], results["curve_tests"] = validate_metrics()
    print("Hyperparameter search and metric tests completed")
    (args.output_dir / "experiments.json").write_text(json.dumps(results, indent=2) + "\n")
    print(pd.DataFrame(comparison).groupby("model")["ROC_AUC"].agg(["mean", "std"]))
    print(pd.DataFrame(results["hyperparameter_search"]))


if __name__ == "__main__":
    main()
