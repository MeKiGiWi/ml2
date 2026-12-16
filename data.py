from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

SEED = 42
TARGET = "LoanApproved"


def restore(df, validate=False):
    df = df.copy()
    rate = df["InterestRate"] / 12
    duration = df["LoanDuration"]
    payment = df["MonthlyLoanPayment"]
    amount = payment * duration
    positive = (rate > 0) & (duration > 0)
    amount.loc[positive] = (
        payment.loc[positive]
        * -np.expm1(-duration.loc[positive] * np.log1p(rate.loc[positive]))
        / rate.loc[positive]
    )
    amount = amount.where((rate >= 0) & (duration > 0))
    debt = df["TotalDebtToIncomeRatio"] * df["MonthlyIncome"] - payment
    for column, values in {"LoanAmount": amount, "MonthlyDebtPayments": debt}.items():
        known = df[column].notna() & values.notna()
        if validate:
            agreement = np.isclose(
                df.loc[known, column], values[known], atol=1e-5, rtol=0
            ).mean()
            if agreement <= 0.999:
                raise ValueError(f"Formula for {column} is not reliable")
        missing = df[column].isna() & values.notna()
        df.loc[missing, column] = values[missing].round()
    return df


def features(df):
    X = df.drop(columns=[TARGET, "ID"], errors="ignore").copy()
    dates = pd.to_datetime(X.pop("ApplicationDate"), errors="coerce")
    X["ApplicationYear"] = dates.dt.year
    X["ApplicationMonth"] = dates.dt.month
    X["ApplicationDay"] = dates.dt.day
    return X


def load_data(data_dir=Path("lab2/data")):
    data_dir = Path(data_dir)
    raw = pd.read_csv(data_dir / "train_c.csv")
    test = pd.read_csv(data_dir / "test_c.csv")
    example = pd.read_csv(data_dir / "ex_c.csv")
    train = raw.replace([np.inf, -np.inf], np.nan)
    train = train.loc[train[TARGET].isin([0, 1])]
    train = train.drop_duplicates().reset_index(drop=True)
    development_raw, holdout_raw = train_test_split(
        train, test_size=0.2, stratify=train[TARGET], random_state=SEED
    )
    development = restore(development_raw, validate=True).dropna().reset_index(drop=True)
    holdout = restore(holdout_raw).dropna().reset_index(drop=True)
    X_dev = features(development)
    X_hold = features(holdout)[X_dev.columns]
    X_test = features(restore(test))[X_dev.columns]
    if X_test.isna().any().any() or not test["ID"].is_unique:
        raise ValueError("Invalid Kaggle test data")
    return {
        "X_dev": X_dev,
        "y_dev": development[TARGET].astype(int).to_numpy(),
        "X_hold": X_hold,
        "y_hold": holdout[TARGET].astype(int).to_numpy(),
        "X_test": X_test,
        "test": test,
        "example": example,
    }


def encoder(X):
    categorical = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [column for column in X.columns if column not in categorical]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("num", "passthrough", numeric),
    ])

