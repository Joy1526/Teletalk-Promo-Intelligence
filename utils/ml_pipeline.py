import pandas as pd
import numpy as np
import pickle, os
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Real column names from SUBSCRIBER_USAGE_ANALYSIS ─────────────────────────
NUMERIC_FEATURES = [
    "VOICE_PAYG_REVENUE",
    "VOICE_RECURRING_REVENUE",
    "VOICE_REVENUE",
    "MO_DURATION_MINS",
    "MT_DURATION_MINS",
    "MO_CALL_COUNT",
    "MT_CALL_COUNT",
    "DATA_PAYG_REVENUE",
    "DATA_BUNDLE_REVENUE",
    "DATA_REVENUE",
    "DATA_USAGE_MB",
    "SMS_PAYG_REVENUE",
    "SMS_BUNDLE_REVENUE",
    "SMS_REVENUE",
    "MO_SMS_COUNT",
    "MT_SMS_COUNT",
    "COMBO_BUNDLE_REVENUE",
    "RECHARGE_AMOUNT",
    "ACTIVE_DAYS",       # derived: COUNT(DISTINCT DATE_KEY)
]

CATEGORICAL_FEATURES = [
    "PRODUCT_ID",
]


def aggregate_prediction_input(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse raw rows to one subscriber row before scoring."""
    if "MSISDN" not in df.columns or df.empty:
        return df.copy()

    df = df.copy()
    agg_spec = {}

    for col in NUMERIC_FEATURES:
        if col in df.columns and col != "ACTIVE_DAYS":
            agg_spec[col] = "sum"

    if "PRODUCT_ID" in df.columns:
        agg_spec["PRODUCT_ID"] = "max"

    if agg_spec:
        grouped = df.groupby("MSISDN", as_index=False).agg(agg_spec)
    else:
        grouped = df[["MSISDN"]].drop_duplicates().copy()

    if "DATE_KEY" in df.columns:
        active_days = df.groupby("MSISDN", as_index=False)["DATE_KEY"].nunique()
        active_days = active_days.rename(columns={"DATE_KEY": "ACTIVE_DAYS"})
        if "ACTIVE_DAYS" in grouped.columns:
            grouped = grouped.drop(columns=["ACTIVE_DAYS"])
        grouped = grouped.merge(active_days, on="MSISDN", how="left")
    elif "ACTIVE_DAYS" in df.columns and "ACTIVE_DAYS" not in grouped.columns:
        grouped["ACTIVE_DAYS"] = df.groupby("MSISDN")["ACTIVE_DAYS"].max().values

    return grouped


# ── Label engineering ─────────────────────────────────────────────────────────
def engineer_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label each aggregated subscriber row.

    'special_promo_needed' (1) if subscriber meets >= 2 of:
      - Low total revenue  (below 25th pct of VOICE_REVENUE + DATA_REVENUE + SMS_REVENUE)
      - Low data usage     (DATA_USAGE_MB below 25th pct)
      - Low recharge       (RECHARGE_AMOUNT below 25th pct)
      - Low activity       (ACTIVE_DAYS <= 7 out of 30)
      - Low call activity  (MO_CALL_COUNT below 25th pct)
    """
    df = df.copy()

    total_revenue = (
        df["VOICE_REVENUE"].fillna(0) +
        df["DATA_REVENUE"].fillna(0) +
        df["SMS_REVENUE"].fillna(0)
    )

    low_rev_thresh    = total_revenue.quantile(0.25)
    low_data_thresh   = df["DATA_USAGE_MB"].quantile(0.25)
    low_recharge_thresh = df["RECHARGE_AMOUNT"].quantile(0.25)
    low_calls_thresh  = df["MO_CALL_COUNT"].quantile(0.25)

    conditions = pd.DataFrame({
        "low_revenue":  (total_revenue <= low_rev_thresh).astype(int),
        "low_data":     (df["DATA_USAGE_MB"] <= low_data_thresh).astype(int),
        "low_recharge": (df["RECHARGE_AMOUNT"] <= low_recharge_thresh).astype(int),
        "low_activity": (df["ACTIVE_DAYS"].fillna(0) <= 7).astype(int),
        "low_calls":    (df["MO_CALL_COUNT"] <= low_calls_thresh).astype(int),
    })

    df["PROMO_NEEDED"] = (conditions.sum(axis=1) >= 2).astype(int)
    df["PROMO_LABEL"]  = df["PROMO_NEEDED"].map(
        {1: "special_promo_needed", 0: "not_needed"}
    )
    return df


# ── Preprocessing pipeline ────────────────────────────────────────────────────
def build_preprocessor():
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer,     NUMERIC_FEATURES),
        ("cat", categorical_transformer, CATEGORICAL_FEATURES),
    ])
    return preprocessor


# ── Model definitions ─────────────────────────────────────────────────────────
def get_models():
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=500, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight="balanced",
            n_jobs=-1, random_state=42
        ),
    }
    if XGB_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            eval_metric="logloss", random_state=42, n_jobs=-1
        )
    if LGBM_AVAILABLE:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            class_weight="balanced", random_state=42, n_jobs=-1, verbose=-1
        )
    return models


# ── Train & evaluate ──────────────────────────────────────────────────────────
def train_all_models(df: pd.DataFrame, test_size: float = 0.2):
    from sklearn.model_selection import train_test_split

    if "PROMO_NEEDED" not in df.columns:
        df = engineer_label(df)

    # Only use columns that actually exist in the dataframe
    avail_num = [c for c in NUMERIC_FEATURES     if c in df.columns]
    avail_cat = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    feature_cols = avail_num + avail_cat

    df_clean = df.dropna(subset=["PROMO_NEEDED"])
    X = df_clean[feature_cols]
    y = df_clean["PROMO_NEEDED"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    # Build preprocessor using only available columns
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.compose import ColumnTransformer

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    transformers = []
    if avail_num: transformers.append(("num", num_pipe, avail_num))
    if avail_cat: transformers.append(("cat", cat_pipe, avail_cat))
    preprocessor = ColumnTransformer(transformers)

    models  = get_models()
    results = {}

    for name, model in models.items():
        pipe = Pipeline([("pre", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        results[name] = {
            "pipeline":  pipe,
            "accuracy":  round(accuracy_score(y_test, y_pred), 4),
            "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
            "f1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
            "report":    classification_report(y_test, y_pred, output_dict=True),
            "confusion": confusion_matrix(y_test, y_pred).tolist(),
        }

    best_name = max(results, key=lambda k: results[k]["f1"])
    best_pipe = results[best_name]["pipeline"]

    save_path = os.path.join(MODEL_DIR, "best_model.pkl")
    with open(save_path, "wb") as f:
        pickle.dump({"name": best_name, "pipeline": best_pipe,
                     "feature_cols": feature_cols}, f)

    return results, best_name, best_pipe


# ── Load saved model ──────────────────────────────────────────────────────────
def load_best_model():
    save_path = os.path.join(MODEL_DIR, "best_model.pkl")
    if not os.path.exists(save_path):
        return None, None, None
    with open(save_path, "rb") as f:
        data = pickle.load(f)
    return data["name"], data["pipeline"], data["feature_cols"]


# ── Predict on new data ───────────────────────────────────────────────────────
def predict_promo(df: pd.DataFrame, pipeline, feature_cols: list) -> pd.DataFrame:
    df = aggregate_prediction_input(df)
    available = [c for c in feature_cols if c in df.columns]
    X = df[available]
    preds = pipeline.predict(X)
    try:
        probs = pipeline.predict_proba(X)[:, 1]
    except Exception:
        probs = preds.astype(float)

    result = df[["MSISDN"]].copy() if "MSISDN" in df.columns else df[[]].copy()
    result["PROMO_NEEDED"] = preds
    result["PROMO_PROB"]   = np.round(probs, 4)
    result["LABEL"]        = result["PROMO_NEEDED"].map(
        {1: "special_promo_needed", 0: "not_needed"}
    )
    return result
