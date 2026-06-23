"""
Runs the full pipeline end-to-end:
    1. Generate dataset
    2. Train models
    3. Evaluate models
    4. Generate visualizations
"""

from src.data_generator import generate_data
from src.preprocessing import FEATURE_COLUMNS
from src.train import train_models
from src.evaluate import evaluate_models
from src.visualize import plot_results


def main():
    print("Step 1/4: Generating dataset...")
    generate_data()

    print("\nStep 2/4: Training models...")
    trained_models, X_test, y_test = train_models()

    print("\nStep 3/4: Evaluating models...")
    results_df, predictions = evaluate_models(trained_models, X_test, y_test)
    print(results_df.to_string(index=False))

    print("\nStep 4/4: Generating visualizations...")
    rf_model = trained_models["random_forest"]
    plot_results(
        y_test,
        predictions,
        feature_importance=rf_model.feature_importances_,
        feature_names=FEATURE_COLUMNS,
    )

    print("\nDone!")
    print("  - Dataset:        data/student_performance_data.csv")
    print("  - Trained models: models/*.joblib")
    print("  - Metrics table:  outputs/model_comparison_results.csv")
    print("  - Chart:          outputs/results_plot.png")


if __name__ == "__main__":
    main()
