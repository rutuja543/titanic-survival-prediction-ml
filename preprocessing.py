"""
Data preprocessing and feature engineering for the Titanic dataset.

This module loads raw passenger data, fills missing values, engineers
new features (FamilySize, IsAlone, Title, AgeGroup), encodes
categoricals and scales numerical fields. The output is a clean
feature matrix ready for model training or live prediction.
"""

import re
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


# Columns we never feed into the model directly
DROP_COLS = ["PassengerId", "Name", "Ticket", "Cabin"]

# Final feature list (order matters for the prediction form)
FEATURE_COLS = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked",
    "FamilySize",
    "IsAlone",
    "Title",
    "AgeGroup",
]


def load_data(path: str) -> pd.DataFrame:
    """Load the raw Titanic CSV from disk."""
    return pd.read_csv(path)


def _extract_title(name: str) -> str:
    """Pull the honorific (Mr, Mrs, Miss, ...) out of a passenger's name."""
    match = re.search(r" ([A-Za-z]+)\.", str(name))
    if not match:
        return "Rare"
    title = match.group(1)
    # Collapse rare or synonymous titles into broader buckets
    mapping = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
        "Lady": "Rare",
        "Countess": "Rare",
        "Capt": "Rare",
        "Col": "Rare",
        "Don": "Rare",
        "Dr": "Rare",
        "Major": "Rare",
        "Rev": "Rare",
        "Sir": "Rare",
        "Jonkheer": "Rare",
        "Dona": "Rare",
    }
    return mapping.get(title, title)


def _age_group(age: float) -> str:
    """Bucket an age into a coarse life-stage category."""
    if pd.isna(age):
        return "Unknown"
    if age < 12:
        return "Child"
    if age < 18:
        return "Teen"
    if age < 35:
        return "YoungAdult"
    if age < 60:
        return "Adult"
    return "Senior"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add FamilySize, IsAlone, Title and AgeGroup columns."""
    df = df.copy()
    df["FamilySize"] = df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    if "Name" in df.columns:
        df["Title"] = df["Name"].apply(_extract_title)
    else:
        df["Title"] = "Rare"
    df["AgeGroup"] = df["Age"].apply(_age_group)
    return df


def _fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing Age, Embarked and Fare values with sensible defaults."""
    df = df.copy()
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())
    df["Embarked"] = df["Embarked"].fillna(
        df["Embarked"].mode().iloc[0] if not df["Embarked"].mode().empty else "S"
    )
    return df


def preprocess(df: pd.DataFrame, scaler: StandardScaler | None = None,
               encoders: dict | None = None, fit: bool = True):
    """Full preprocessing pipeline.

    Parameters
    ----------
    df : DataFrame
        Raw passenger data (must include the columns the model expects).
    scaler : StandardScaler, optional
        Pre-fit scaler to reuse during inference. If ``None`` a new one
        is fit and returned.
    encoders : dict, optional
        Pre-built mapping of categorical -> {value: code} dictionaries.
        Required when ``fit`` is False.
    fit : bool
        When True, fit a new scaler/encoders. When False, reuse the ones
        provided.

    Returns
    -------
    X : DataFrame
        Numeric, scaled feature matrix.
    y : Series or None
        Target column ``Survived`` if present, otherwise None.
    scaler : StandardScaler
        The (possibly newly fit) scaler.
    encoders : dict
        Mapping used for categorical encoding.
    """
    df = _fill_missing(df)
    df = engineer_features(df)

    y = df["Survived"] if "Survived" in df.columns else None

    # Drop columns not used as features
    df = df.drop(columns=[c for c in DROP_COLS + ["Survived"] if c in df.columns])

    # Categorical encoding via stable label maps
    cat_cols = ["Sex", "Embarked", "Title", "AgeGroup"]
    if fit or encoders is None:
        encoders = {}
        for col in cat_cols:
            uniques = sorted(df[col].astype(str).unique().tolist())
            encoders[col] = {v: i for i, v in enumerate(uniques)}
    for col in cat_cols:
        mapping = encoders[col]
        # Unknown categories at inference time fall back to 0
        df[col] = df[col].astype(str).map(mapping).fillna(0).astype(int)

    # Make sure every expected feature is present and ordered consistently
    for col in FEATURE_COLS:
        if col not in df.columns:
            df[col] = 0
    df = df[FEATURE_COLS]

    # Scale numeric features
    if fit or scaler is None:
        scaler = StandardScaler()
        X = scaler.fit_transform(df)
    else:
        X = scaler.transform(df)

    X = pd.DataFrame(X, columns=FEATURE_COLS, index=df.index)
    return X, y, scaler, encoders


def preprocess_single(payload: dict, scaler: StandardScaler, encoders: dict) -> pd.DataFrame:
    """Convert a single user-supplied prediction payload into model input."""
    df = pd.DataFrame([payload])
    X, _, _, _ = preprocess(df, scaler=scaler, encoders=encoders, fit=False)
    return X
