"""
Trains all registered models and saves them to disk with joblib.
"""

from pathlib import Path

import joblib
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from src.preprocessing import load_data, split_data

MODEL_REGISTRY = {
    "linear_regression": LinearRegression(),
    "random_forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "gradient_boosting": GradientBoostingRegressor(random_state=42),
}


def train_models(data_path: str = "data/student_performance_data.csv",
                  models_dir: str = "models"):
    df = load_data(data_path)
    X_train, X_test, y_train, y_test = split_data(df)

    Path(models_dir).mkdir(parents=True, exist_ok=True)

    trained = {}
    for name, model in MODEL_REGISTRY.items():
        model.fit(X_train, y_train)
        joblib.dump(model, f"{models_dir}/{name}.joblib")
        trained[name] = model
        print(f"  - trained & saved: {name} -> {models_dir}/{name}.joblib")

    return trained, X_test, y_test


if __name__ == "__main__":
    train_models()
