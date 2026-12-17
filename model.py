
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def latih_model(df):

    target = "SalePrice"

    if target not in df.columns:
        raise ValueError("Kolom SalePrice tidak ditemukan!")

    df = df.dropna(subset=[target]).copy()

    X = df.drop(columns=[target])
    y = df[target]

    X = X.drop(
        columns=[
            c for c in X.columns
            if c.lower() in ["id", "pid"]
        ],
        errors="ignore"
    )

    numeric = X.select_dtypes(
        include=["number"]
    ).columns

    categorical = X.select_dtypes(
        exclude=["number"]
    ).columns

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        ("cat", categorical_pipeline, categorical)
    ])

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)

    prediksi = model.predict(X_test)

    return {
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "prediksi": prediksi,
        "MAE": mean_absolute_error(y_test, prediksi),
        "RMSE": np.sqrt(mean_squared_error(y_test, prediksi)),
        "R2": r2_score(y_test, prediksi)
    }
