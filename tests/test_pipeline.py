"""
Basic sanity tests. Run with: pytest tests/
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.data_generator import generate_data
from src.preprocessing import split_data, FEATURE_COLUMNS
from src.train import train_models
from src.evaluate import evaluate_models

TEST_DATA_PATH = "data/_test_data.csv"


def test_data_generation():
    df = generate_data(n_students=50, save_path=TEST_DATA_PATH)
    assert len(df) == 50
    assert "final_score" in df.columns
    assert df["final_score"].between(0, 100).all()
    assert list(df.columns[:-1]) == FEATURE_COLUMNS


def test_split_data():
    df = generate_data(n_students=50, save_path=TEST_DATA_PATH)
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.2)
    assert len(X_train) + len(X_test) == 50
    assert len(X_train) == len(y_train)


def test_train_and_evaluate():
    generate_data(n_students=100, save_path=TEST_DATA_PATH)
    trained_models, X_test, y_test = train_models(
        data_path=TEST_DATA_PATH, models_dir="models/_test_models"
    )
    assert set(trained_models.keys()) == {"linear_regression", "random_forest", "gradient_boosting"}

    results_df, predictions = evaluate_models(
        trained_models, X_test, y_test, save_path="outputs/_test_results.csv"
    )
    assert "R2 Score" in results_df.columns
    assert len(results_df) == 3
