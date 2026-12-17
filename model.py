"""Demo modelinin eğitimi ve defterlerin ortak veri ayırma kuralı."""

from pathlib import Path

import joblib
import numpy as np
import sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT = Path(__file__).resolve().parent
DATA_PATH = PROJECT / "data/raw/online_shoppers_intention.csv"
MODEL_PATH = PROJECT / "models/demo_model.joblib"
CATEGORICAL = [
    "Month", "VisitorType", "Weekend", "OperatingSystems", "Browser", "Region", "TrafficType",
]
DURATIONS = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration"]
NUMERIC = ["Administrative", "Informational", "ProductRelated", "BounceRates", "ExitRates", "SpecialDay"]
FEATURES = NUMERIC + DURATIONS + CATEGORICAL

# 07 numaralı defterdeki özellik seçimi. 01–06 defterleri yukarıdaki tam listeyi kullanır.
DROPPED = ["OperatingSystems", "Browser", "Region", "Weekend"]
SELECTED_CATEGORICAL = [name for name in CATEGORICAL if name not in DROPPED]
SELECTED_FEATURES = NUMERIC + DURATIONS + SELECTED_CATEGORICAL


def load_development_data():
    """İlk modelleme defterindeki %80 geliştirme bölümünü döndür."""
    data = pd.read_csv(DATA_PATH).drop_duplicates()
    development, _ = train_test_split(
        data, test_size=0.20, stratify=data["Revenue"], random_state=42,
    )
    return development[FEATURES], development["Revenue"].astype(int)


def make_pipeline(
    classifier, extra_numeric=(), categorical=CATEGORICAL, numeric=NUMERIC, durations=DURATIONS,
):
    log_then_scale = Pipeline([
        ("log", FunctionTransformer(np.log1p)),
        ("scale", StandardScaler()),
    ])
    preprocess = ColumnTransformer([
        ("durations", log_then_scale, list(durations)),
        ("numeric", StandardScaler(), [*numeric, *extra_numeric]),
        ("categories", OneHotEncoder(handle_unknown="ignore"), list(categorical)),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", classifier),
    ])


def make_random_forest():
    return RandomForestClassifier(
        n_estimators=150, max_depth=8, class_weight="balanced", random_state=42, n_jobs=2,
    )


def train_demo_model():
    """07 numaralı defterde seçilen 12 özellikli Random Forest'ı %80 geliştirme bölümüyle eğit."""
    features, target = load_development_data()
    features = features[SELECTED_FEATURES]
    pipeline = make_pipeline(make_random_forest(), categorical=SELECTED_CATEGORICAL)
    pipeline.fit(features, target)
    return pipeline, features


def save_demo_model(path=MODEL_PATH):
    """Demo modelini eğit ve ön işlemeyle birlikte tek bir joblib dosyasına kaydet."""
    pipeline, _ = train_demo_model()
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": pipeline,
        "features": SELECTED_FEATURES,
        "sklearn_version": sklearn.__version__,
    }, path, compress=3)
    return path


def load_demo_model(path=MODEL_PATH):
    """Kayıtlı pipeline'ı yükle. Dosya yoksa ya da scikit-learn sürümü farklıysa yeniden eğit.

    İkinci değer modelin nereden geldiğini söyler: "dosya" veya "yeniden eğitildi".
    """
    if path.is_file():
        bundle = joblib.load(path)
        if (bundle.get("sklearn_version") == sklearn.__version__
                and bundle.get("features") == SELECTED_FEATURES):
            return bundle["model"], "dosya"
    pipeline, _ = train_demo_model()
    return pipeline, "yeniden eğitildi"


if __name__ == "__main__":
    saved = save_demo_model()
    print(f"Model kaydedildi: {saved.relative_to(PROJECT)} (scikit-learn {sklearn.__version__})")
