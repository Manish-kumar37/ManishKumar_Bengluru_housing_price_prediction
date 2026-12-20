import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
MODEL_PATH = BASE_DIR / "model.joblib"
METADATA_PATH = BASE_DIR / "metadata.json"

UNIT_TO_SQFT = {
    "sq. meter": 10.7639,
    "sq. yards": 9.0,
    "acres": 43560.0,
    "cents": 435.6,
    "guntha": 1089.0,
    "grounds": 2400.0,
    "perch": 272.25,
}


def parse_total_sqft(value: object) -> float:
    """Convert total_sqft strings (numbers, ranges, or area units) into square feet."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if "-" in text:
        parts = [p.strip() for p in text.split("-")]
        if len(parts) == 2:
            try:
                return (float(parts[0]) + float(parts[1])) / 2.0
            except ValueError:
                return np.nan
    try:
        return float(text)
    except ValueError:
        pass

    match = re.match(r"^([0-9]*\.?[0-9]+)\s*(.+)$", text, re.IGNORECASE)
    if not match:
        return np.nan
    number = float(match.group(1))
    unit = match.group(2).strip().lower()
    for unit_key, factor in UNIT_TO_SQFT.items():
        if unit.startswith(unit_key):
            return number * factor
    return np.nan


def parse_bhk(value: object) -> float:
    """Extract integer BHK/bedroom count from size strings like '2 BHK' or '1 RK'."""
    if pd.isna(value):
        return np.nan
    match = re.match(r"^(\d+)", str(value).strip())
    return float(match.group(1)) if match else np.nan


def load_and_clean_data(path: Path) -> tuple[pd.DataFrame, int]:
    """Load raw CSV data, parse messy columns, group rare locations, and filter anomalies."""
    raw_df = pd.read_csv(path)
    raw_rows = len(raw_df)

    df = raw_df.copy()
    df["total_sqft"] = df["total_sqft"].apply(parse_total_sqft)
    df["bhk"] = df["size"].apply(parse_bhk)
    df = df.dropna(subset=["location", "total_sqft", "bhk", "price"]).copy()

    df["location"] = df["location"].astype(str).str.strip()
    location_counts = df["location"].value_counts()
    rare_locations = set(location_counts[location_counts < 10].index)
    df["location"] = df["location"].apply(lambda loc: "Other" if loc in rare_locations else loc)

    # Remove clear data-entry anomalies (e.g., <300 sqft per room or extreme bath count)
    df = df[(df["total_sqft"] / df["bhk"]) >= 300]
    df = df[df["bath"].isna() | (df["bath"] <= df["bhk"] + 2)]

    # Trim extreme 0.5% tails of price per sqft so outliers do not skew predictions
    pps = df["price"] * 100000.0 / df["total_sqft"]
    low_q, high_q = pps.quantile([0.005, 0.995])
    df = df[(pps >= low_q) & (pps <= high_q)].copy()

    df["bhk"] = df["bhk"].astype(int)
    return df, raw_rows


def train() -> None:
    df, raw_rows = load_and_clean_data(DATA_PATH)

    feature_cols = ["location", "area_type", "bhk", "total_sqft", "bath", "balcony"]
    target_col = "price"

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    categorical_features = ["location", "area_type"]
    numeric_features = ["bhk", "total_sqft", "bath", "balcony"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
            ("num", SimpleImputer(strategy="median"), numeric_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.08,
                    max_depth=8,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    metrics = {
        "r2": round(float(r2_score(y_test, preds)), 4),
        "mae_lakhs": round(float(mean_absolute_error(y_test, preds)), 2),
        "rmse_lakhs": round(float(root_mean_squared_error(y_test, preds)), 2),
    }

    locations = sorted(loc for loc in df["location"].unique() if loc != "Other")
    locations.append("Other")
    area_types = sorted(df["area_type"].dropna().unique().tolist())

    metadata = {
        "raw_rows": raw_rows,
        "cleaned_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "metrics": metrics,
        "locations": locations,
        "area_types": area_types,
        "defaults": {
            "bhk": int(df["bhk"].median()),
            "total_sqft": round(float(df["total_sqft"].median()), 0),
            "bath": int(df["bath"].median()),
            "balcony": int(df["balcony"].median()),
        },
        "ranges": {
            "bhk_min": int(df["bhk"].min()),
            "bhk_max": int(df["bhk"].max()),
            "sqft_min": round(float(df["total_sqft"].min()), 0),
            "sqft_max": round(float(df["total_sqft"].max()), 0),
            "bath_max": int(df["bath"].max()),
            "balcony_max": int(df["balcony"].max()),
        },
    }

    joblib.dump(pipeline, MODEL_PATH)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Raw rows: {raw_rows} | Cleaned rows: {len(df)}")
    print(f"Locations: {len(locations)} | Area types: {len(area_types)}")
    print(f"Test R2: {metrics['r2']} | MAE: {metrics['mae_lakhs']} Lakhs | RMSE: {metrics['rmse_lakhs']} Lakhs")
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    train()
