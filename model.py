"""Model seçimi, eşik, kalibrasyon ve demo modelinin kaydı.

Çalıştırmak için proje klasöründe:  python model.py

Adımlar:
1. Veri tekrarları atılır, %80 geliştirme ve %20 test olarak bölünür (stratified, random_state=42).
2. Lojistik regresyon, Random Forest ve XGBoost aynı ön işleme ve aynı 5 katla
   GridSearchCV ile denenir. Seçim ölçüsü ROC-AUC'dir. Ana model Random Forest'tır:
   XGBoost ile farkı çok küçük olduğu için (yaklaşık 0,001 CV ROC-AUC) projede baştan beri
   kullanılan ve anlatması daha kolay olan Random Forest korunur. Ağaç sayısı 100'de sabit
   tutulur (25'ten sonra artırmak ROC-AUC'yi yalnızca yaklaşık 0,01 artırıyor), yalnızca
   derinlik aranır.
3. Seçilen model isotonic kalibrasyonla sarılır, böylece verdiği yüzde gerçek satın alma
   oranına yakın olur.
4. Karar eşiği, geliştirme verisindeki çapraz doğrulama tahminlerinde F1'i en yüksek yapan
   değer olarak %10–%90 arasında seçilir. Test verisi bu seçimde kullanılmaz.
5. Seçilen model test verisinde bir kez değerlendirilir. Aynı adımlar PageValues dahil
   sürüm için ek sonuç olarak tekrarlanır. Sonuçlar models/metrics.json dosyasına yazılır.
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

PROJECT = Path(__file__).resolve().parent
DATA_PATH = PROJECT / "data/raw/online_shoppers_intention.csv"
MODEL_PATH = PROJECT / "models/demo_model.joblib"
METRICS_PATH = PROJECT / "models/metrics.json"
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

RANDOM_STATE = 42
MAIN_FAMILY = "Random Forest"
MAIN_TREES = 100
MAIN_DEPTHS = [3, 5, 8, 12]
THRESHOLDS = np.round(np.arange(0.10, 0.901, 0.05), 2)


# ---------------------------------------------------------------- veri

def load_splits():
    """Tekrarları at ve %80 geliştirme / %20 test bölümlerini döndür (tüm sütunlarla)."""
    data = pd.read_csv(DATA_PATH).drop_duplicates()
    return train_test_split(
        data, test_size=0.20, stratify=data["Revenue"], random_state=RANDOM_STATE,
    )


def load_development_data():
    """İlk modelleme defterindeki %80 geliştirme bölümünü döndür (03–07 defterleri kullanır)."""
    development, _ = load_splits()
    return development[FEATURES], development["Revenue"].astype(int)


def feature_list(include_page_values=False):
    return SELECTED_FEATURES + (["PageValues"] if include_page_values else [])


# ---------------------------------------------------------------- pipeline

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
    """02–07 defterlerinde kullanılan ilk Random Forest ayarı."""
    return RandomForestClassifier(
        n_estimators=150, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=2,
    )


def make_selected_pipeline(include_page_values=False, classifier=None):
    """Seçilen 12 özellik (ve istenirse PageValues) için ön işleme + model."""
    durations = DURATIONS + (["PageValues"] if include_page_values else [])
    return make_pipeline(classifier, categorical=SELECTED_CATEGORICAL, durations=durations)


# Üç model ailesi aynı şartlarda denenir. Sınıf ağırlığı kullanılmaz: dengesizlik
# karar eşiğiyle ele alınır, böylece verilen yüzdeler şişmez.
CANDIDATES = {
    "Lojistik regresyon": (
        LogisticRegression(max_iter=2000),
        {"classifier__C": [0.01, 0.1, 1, 10]},
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=2),
        {"classifier__n_estimators": [25, 50, 100, 200], "classifier__max_depth": [3, 5, 8, 12]},
    ),
    "XGBoost": (
        XGBClassifier(learning_rate=0.1, random_state=RANDOM_STATE, n_jobs=2),
        {"classifier__n_estimators": [25, 50, 100, 200], "classifier__max_depth": [3, 5, 8, 12]},
    ),
}


def folds():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# ---------------------------------------------------------------- seçim, eşik, değerlendirme

def compare_models(X, y, include_page_values=False):
    """Her aile için GridSearchCV (ROC-AUC). En iyi ayarları ve skorları döndür."""
    results = []
    for name, (estimator, grid) in CANDIDATES.items():
        search = GridSearchCV(
            make_selected_pipeline(include_page_values, clone(estimator)), grid,
            scoring="roc_auc", cv=folds(), n_jobs=1,
        )
        search.fit(X, y)
        results.append({
            "model": name,
            "params": {k.replace("classifier__", ""): v for k, v in search.best_params_.items()},
            "cv_roc_auc": float(search.best_score_),
        })
    return sorted(results, key=lambda row: row["cv_roc_auc"], reverse=True)


def make_classifier(name, params):
    return clone(CANDIDATES[name][0]).set_params(**params)


def calibrated(pipeline):
    return CalibratedClassifierCV(pipeline, method="isotonic", cv=folds())


def choose_threshold(labels, scores):
    """%10–%90 arasında F1'i en yüksek yapan eşik."""
    f1s = [f1_score(labels, scores >= t, zero_division=0) for t in THRESHOLDS]
    best = int(np.argmax(f1s))
    return float(THRESHOLDS[best]), float(f1s[best])


def calibration_bins(labels, scores, edges=np.round(np.arange(0, 1.01, 0.1), 1)):
    """Tahmin yüzdesine göre gruplar: her grupta ziyaret sayısı, ortalama tahmin ve gerçek oran."""
    groups = np.clip(np.digitize(scores, edges[1:-1]), 0, len(edges) - 2)
    rows = []
    for i in range(len(edges) - 1):
        mask = groups == i
        rows.append({
            "aralik": [float(edges[i]), float(edges[i + 1])], "n": int(mask.sum()),
            "ortalama_tahmin": float(scores[mask].mean()) if mask.any() else None,
            "gercek_oran": float(labels[mask].mean()) if mask.any() else None,
        })
    return rows


def evaluate(labels, scores, threshold):
    predicted = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "f1": float(f1_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted)),
        "specificity": float(tn / (tn + fp)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "caught_buyers": int(tp), "missed_buyers": int(fn),
        "false_alarms": int(fp), "true_negatives": int(tn),
        "mean_score": float(scores.mean()), "actual_rate": float(labels.mean()),
        "brier": float(brier_score_loss(labels, scores)),
        "log_loss": float(log_loss(labels, np.clip(scores, 1e-6, 1 - 1e-6))),
        "baseline_accuracy_all_negative": float(1 - labels.mean()),
        "calibration_bins": calibration_bins(labels, scores),
    }


def build(include_page_values=False, params=None, evaluate_test=True):
    """Model seçer (ya da verilen ayarı kullanır), kalibre eder, eşiği seçer.

    evaluate_test=True ise test verisinde bir kez ölçer. Uygulamanın yedek eğitimi
    evaluate_test=False ile çalışır ve test verisine hiç bakmaz."""
    development, test = load_splits()
    features = feature_list(include_page_values)
    X, y = development[features], development["Revenue"].astype(int).values
    X_test, y_test = test[features], test["Revenue"].astype(int).values

    comparison = None
    if params is None:
        comparison = compare_models(X, y, include_page_values)
        search = GridSearchCV(
            make_selected_pipeline(include_page_values, make_classifier(MAIN_FAMILY, {"n_estimators": MAIN_TREES})),
            {"classifier__max_depth": MAIN_DEPTHS}, scoring="roc_auc", cv=folds(), n_jobs=1,
        ).fit(X, y)
        params = {
            "model": MAIN_FAMILY,
            "params": {"n_estimators": MAIN_TREES, "max_depth": search.best_params_["classifier__max_depth"]},
            # Kullanılan ayarın kendi (kalibrasyonsuz) 5 katlı CV ROC-AUC'si
            "cv_roc_auc": float(search.best_score_),
            "depth_search": {
                int(d): float(v) for d, v in zip(
                    search.cv_results_["param_classifier__max_depth"], search.cv_results_["mean_test_score"],
                )
            },
        }
    name, best_params = params["model"], params["params"]

    pipeline = make_selected_pipeline(include_page_values, make_classifier(name, best_params))
    dev_scores = cross_val_predict(calibrated(pipeline), X, y, cv=folds(), method="predict_proba")[:, 1]
    threshold, dev_f1 = choose_threshold(y, dev_scores)

    model = calibrated(pipeline).fit(X, y)
    report = {
        "run_id": f"{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{uuid.uuid4().hex[:6]}",
        "model": name, "params": best_params, "features": features, "threshold": threshold,
        "cv_roc_auc": params.get("cv_roc_auc"),
        "depth_search": params.get("depth_search"),
        # Eşik bu tahminlerle seçildiği için bu F1 iyimserdir (seçim skoru, bağımsız ölçüm değil).
        "development_f1_at_selected_threshold": dev_f1,
        "development_calibration_bins": calibration_bins(y, dev_scores),
    }
    if evaluate_test:
        report["test"] = evaluate(y_test, model.predict_proba(X_test)[:, 1], threshold)
    if comparison:
        report["comparison"] = comparison
    return model, report


# ---------------------------------------------------------------- kayıt ve yükleme

def save_demo_model():
    """Ana modeli (PageValues hariç) kaydet. PageValues dahil sürüm yalnızca ek sonuç olarak raporlanır."""
    model, main = build(include_page_values=False)
    _, extra = build(include_page_values=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model, "threshold": main["threshold"], "features": main["features"],
        "sklearn_version": sklearn.__version__, "run_id": main["run_id"],
    }, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(
        json.dumps({"ana_model": main, "page_values_dahil": extra}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return main, extra


def load_metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def load_demo_model(path=MODEL_PATH):
    """Uygulamanın modeli. Döndürür: (model, rapor, kaynak).

    Kayıtlı model, metrics.json ile aynı eğitim koşusundan geliyorsa (run_id) rapordaki test
    sonuçlarıyla birlikte döner. Dosya yoksa, açılamıyorsa ya da sürüm/koşu uyuşmuyorsa model
    metrics.json'daki ayarla yeniden eğitilir; eşik yeniden seçilir, test verisine bakılmaz ve
    dönen raporda test sonucu bulunmaz."""
    metrics = load_metrics()["ana_model"]
    try:
        bundle = joblib.load(path)
        if (bundle.get("sklearn_version") == sklearn.__version__
                and bundle.get("features") == SELECTED_FEATURES
                and bundle.get("run_id") == metrics.get("run_id")
                and "threshold" in bundle):
            return bundle["model"], metrics, "dosya"
    except Exception:  # dosya yok ya da bu sürümle açılamıyor
        pass
    model, report = build(include_page_values=False, params=metrics, evaluate_test=False)
    return model, report, "yeniden eğitildi"


if __name__ == "__main__":
    main, extra = save_demo_model()
    for title, report in [("Ana model (PageValues hariç)", main), ("Ek sonuç (PageValues dahil)", extra)]:
        test = report["test"]
        print(f"\n{title}: {report['model']} {report['params']} · eşik %{100 * report['threshold']:.0f}")
        print(f"  Kullanılan ayarın CV ROC-AUC'si: {report['cv_roc_auc']:.4f} · derinlik araması: {report['depth_search']}")
        for row in report["comparison"]:
            print(f"  CV ROC-AUC {row['cv_roc_auc']:.4f}  {row['model']} {row['params']}")
        print(
            f"  Test: ROC-AUC {test['roc_auc']:.4f} · F1 {test['f1']:.4f} · precision {test['precision']:.4f}"
            f" · recall {test['recall']:.4f} · yakalanan {test['caught_buyers']} · yanlış alarm {test['false_alarms']}"
            f" · ort. yüzde %{100 * test['mean_score']:.1f} (gerçek %{100 * test['actual_rate']:.1f})"
            f" · Brier {test['brier']:.4f}"
        )
    print(f"\nKaydedildi: {MODEL_PATH.relative_to(PROJECT)}, {METRICS_PATH.relative_to(PROJECT)}")
