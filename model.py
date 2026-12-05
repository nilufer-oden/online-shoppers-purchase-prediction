"""Modelleme defterinde seçilen Random Forest'ın demo için eğitimi."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).resolve().parent / "data/raw/online_shoppers_intention.csv"
CATEGORICAL = [
    "Month", "VisitorType", "Weekend", "OperatingSystems", "Browser", "Region", "TrafficType",
]
DURATIONS = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration"]
NUMERIC = ["Administrative", "Informational", "ProductRelated", "BounceRates", "ExitRates", "SpecialDay"]
FEATURES = NUMERIC + DURATIONS + CATEGORICAL


def train_demo_model():
    """Aynı %80 geliştirme bölümüyle seçilen pipeline'ı yeniden üret."""
    data = pd.read_csv(DATA_PATH).drop_duplicates()
    development, _ = train_test_split(
        data, test_size=0.20, stratify=data["Revenue"], random_state=42,
    )
    features = development[FEATURES]
    target = development["Revenue"].astype(int)

    log_then_scale = Pipeline([
        ("log", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("durations", log_then_scale, DURATIONS),
        ("numeric", StandardScaler(), NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    pipeline = Pipeline([
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(
            n_estimators=150, max_depth=8, class_weight="balanced", random_state=42, n_jobs=2,
        )),
    ])
    pipeline.fit(features, target)
    return pipeline, features
