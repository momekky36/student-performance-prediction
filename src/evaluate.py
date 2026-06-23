"""
Evaluates trained models on the test set and saves a comparison table.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_models(trained_models: dict, X_test, y_test,
                     save_path: str = "outputs/model_comparison_results.csv"):
    results = []
    predictions = {}

    for name, model in trained_models.items():
        preds = model.predict(X_test)
        predictions[name] = preds

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2 Score": r2})

    results_df = pd.DataFrame(results).sort_values("R2 Score", ascending=False)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(save_path, index=False)

    return results_df, predictions
