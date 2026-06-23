"""
Loading and train/test splitting utilities.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = ["study_hours", "attendance", "homework", "participation"]
TARGET_COLUMN = "final_score"


def load_data(path: str = "data/student_performance_data.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
