"""
Plotting utilities: predicted vs actual scatter + feature importance.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

COLORS = {
    "linear_regression": "#4C72B0",
    "random_forest": "#55A868",
    "gradient_boosting": "#C44E52",
}


def plot_results(y_test, predictions: dict, feature_importance=None, feature_names=None,
                  save_path: str = "outputs/results_plot.png"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for name, preds in predictions.items():
        axes[0].scatter(y_test, preds, alpha=0.5, label=name.replace("_", " ").title(),
                         color=COLORS.get(name), s=20)

    lims = [0, 100]
    axes[0].plot(lims, lims, "k--", linewidth=1, label="Perfect Prediction")
    axes[0].set_xlabel("Actual Score")
    axes[0].set_ylabel("Predicted Score")
    axes[0].set_title("Predicted vs Actual Final Score")
    axes[0].legend(fontsize=8)

    if feature_importance is not None and feature_names is not None:
        importance = pd.Series(feature_importance, index=feature_names).sort_values()
        axes[1].barh(importance.index, importance.values, color="#55A868")
        axes[1].set_title("Feature Importance (Random Forest)")
        axes[1].set_xlabel("Importance")
    else:
        axes[1].axis("off")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
