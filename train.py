import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .data import TARGET, load_data
from .metrics import classification_metrics, validate_metrics
from .model_zoo import tuned_catboost


def main():
    parser = argparse.ArgumentParser(description="Train final lab2 classifiers and create Kaggle submissions")
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "artifacts")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = load_data(args.data)
    X_dev, y_dev = data["X_dev"], data["y_dev"]
    X_hold, y_hold = data["X_hold"], data["y_hold"]
    final = tuned_catboost(X_dev)
    started = perf_counter()
    final.fit(X_dev, y_dev)
    fit_seconds = perf_counter() - started
    started = perf_counter()
    holdout_probability = final.predict_proba(X_hold)[:, 1]
    predict_seconds = perf_counter() - started
    holdout = classification_metrics(y_hold, holdout_probability)
    holdout["fit_s"] = fit_seconds
    holdout["predict_s"] = predict_seconds
    validate_metrics(y_hold, holdout_probability)
    print("Tuned CatBoost holdout:")
    print(json.dumps(holdout, indent=2))

    all_X = pd.concat([X_dev, X_hold], ignore_index=True)
    all_y = np.r_[y_dev, y_hold]
    final.fit(all_X, all_y)
    catboost_probability = final.predict_proba(data["X_test"])[:, 1]
    example = data["example"]
    catboost_submission = pd.DataFrame({"ID": data["test"]["ID"], TARGET: catboost_probability})
    catboost_submission = catboost_submission.set_index("ID").loc[example["ID"]].reset_index()[example.columns]
    final_path = args.output_dir / "submission_final.csv"
    catboost_submission.to_csv(final_path, index=False)

    metrics = {"catboost_holdout": holdout, "kaggle_submission": "CatBoost"}
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Saved final CatBoost submission to {final_path}")


if __name__ == "__main__":
    main()
