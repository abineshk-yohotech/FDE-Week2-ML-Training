"""Reusable functions for the IBM Telco project. No fitting on held-out test data."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import precision_recall_curve, roc_auc_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

SOURCE = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
RAW_COLUMNS = ["gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
               "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
               "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
               "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
               "MonthlyCharges", "TotalCharges"]
SEED = 42

def load_dataset(project):
    path = Path(project) / "data" / "Day_5" / "Telco-Customer-Churn.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print("Downloading public IBM Telco sample dataset...")
        try:
            df = pd.read_csv(SOURCE, low_memory=False)
        except Exception as exc:
            raise RuntimeError("Download failed. Open the IBM source link in README, download the raw CSV, and save it as " + str(path)) from exc
        df.to_csv(path, index=False)
    df = pd.read_csv(path, low_memory=False)
    required = ["customerID", "Churn"] + RAW_COLUMNS
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Incorrect dataset schema; missing columns: {missing}")
    df["Churn"] = df["Churn"].astype(str).str.strip()
    if not df["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("Churn labels must be Yes or No.")
    # Remove exact duplicates before splitting so the same record cannot leak
    # into training and test. The original downloaded CSV is not modified.
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print("Exact duplicate rows removed before split:", before - len(df))
    if df["customerID"].duplicated().any():
        raise ValueError("Repeated customer identifiers remain; resolve them before splitting.")
    return df

def load_split(project):
    df = load_dataset(project)
    # Keep identifiers for traceability but never pass them as model features.
    dev, test = train_test_split(df, test_size=0.2, random_state=SEED,
                                 stratify=df["Churn"])
    train, val = train_test_split(dev, test_size=0.2, random_state=SEED,
                                  stratify=dev["Churn"])
    return train.copy(), val.copy(), test.copy()

def xy(df):
    return df[RAW_COLUMNS].copy(), df["Churn"].map({"No": 0, "Yes": 1}).astype(int)

def engineer(df):
    """Only row-wise transformations; no cross-row information is learned."""
    x = df[RAW_COLUMNS].copy()
    for col in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    for col in x.select_dtypes(exclude="number").columns:
        x[col] = x[col].astype("object")
        x[col] = x[col].map(lambda v: v.strip() if isinstance(v, str) else v)
        x[col] = x[col].replace("", np.nan)
    # Four new features, computed for each customer using existing information.
    x["tenure_group"] = pd.cut(x["tenure"], bins=[-1, 12, 24, 48, np.inf],
                              labels=["0-12", "13-24", "25-48", "49+"]).astype("object")
    services = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    x["service_count"] = x[services].eq("Yes").sum(axis=1)
    x["spend_per_tenure_month"] = x["TotalCharges"] / x["tenure"].replace(0, np.nan)
    x["monthly_vs_average_spend"] = x["MonthlyCharges"] - x["spend_per_tenure_month"]
    return x

def pipeline(model):
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]),
         make_column_selector(dtype_include=np.number)),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         make_column_selector(dtype_exclude=np.number))
    ])
    return Pipeline([("features", FunctionTransformer(engineer, validate=False)),
                     ("preprocess", prep), ("model", model)])

def models(y, include_xgb=False, include_dummy=False):
    result = {
        "Logistic Regression": pipeline(LogisticRegression(max_iter=2000, random_state=SEED)),
        "Random Forest": pipeline(RandomForestClassifier(n_estimators=100, min_samples_leaf=2,
                                                          random_state=SEED, n_jobs=1))
    }
    if include_xgb:
        from xgboost import XGBClassifier
        ratio = (y == 0).sum() / (y == 1).sum()
        result["XGBoost"] = pipeline(XGBClassifier(n_estimators=100, max_depth=3,
             learning_rate=0.1, scale_pos_weight=float(ratio), eval_metric="logloss",
             random_state=SEED, n_jobs=1, tree_method="hist"))
    if include_dummy:
        result["Dummy"] = pipeline(DummyClassifier(strategy="most_frequent"))
    return result

def cv_table(model_dict, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in model_dict.items():
        scores = cross_validate(model, X, y, cv=cv, scoring={"auc":"roc_auc", "f1":"f1"}, n_jobs=2)
        rows.append({"Model": name, "CV ROC-AUC": scores["test_auc"].mean(),
                     "CV F1": scores["test_f1"].mean()})
    return pd.DataFrame(rows).sort_values("CV ROC-AUC", ascending=False).reset_index(drop=True)

def best_threshold(y_true, proba, min_recall):
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    valid = np.flatnonzero(recall[:-1] >= min_recall)
    if len(valid) == 0:
        raise ValueError("No threshold meets the requested recall.")
    winner = valid[np.argmax(precision[:-1][valid])]
    return float(thresholds[winner])

def probabilities(model, X):
    return model.predict_proba(X)[:, 1]

def probability_scores(y, proba, threshold=0.5):
    return roc_auc_score(y, proba), f1_score(y, proba >= threshold, zero_division=0)

def business_note(feature):
    lower = feature.lower()
    for key, note in [
        ("contract", "Contract type reflects how easily customers may leave."),
        ("tenure", "Customer relationship length or spending history may relate to retention."),
        ("monthly", "Recurring charges or changes relative to spending history may reflect price sensitivity."),
        ("totalcharges", "Accumulated spending reflects customer history."),
        ("service_count", "Number of subscribed services reflects product engagement."),
        ("internetservice", "Internet service type may relate to experience or service needs."),
        ("paymentmethod", "Payment method may reflect customer billing preferences."),
        ("onlinesecurity", "Security subscription may reflect customer needs and engagement."),
        ("techsupport", "Support subscription may relate to service experience."),
        ("paperless", "Billing preferences may relate to customer behavior."),
    ]:
        if key in lower:
            return note
    return "This customer or service attribute is associated with the model's predictions."
