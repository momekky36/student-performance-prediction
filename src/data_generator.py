"""
Generates a synthetic student performance dataset.
Replace this module with a real data loader once you have actual records
(just make sure the output has the same column names).
"""

from pathlib import Path

import numpy as np
import pandas as pd


def generate_data(n_students: int = 500, seed: int = 42,
                   save_path: str = "data/student_performance_data.csv") -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    study_hours = rng.normal(5, 2, n_students).clip(0, 14)
    attendance = rng.normal(80, 15, n_students).clip(30, 100)
    homework = rng.normal(75, 18, n_students).clip(0, 100)
    participation = rng.normal(70, 20, n_students).clip(0, 100)

    noise = rng.normal(0, 5, n_students)
    final_score = (
        study_hours * 4.5
        + attendance * 0.30
        + homework * 0.25
        + participation * 0.15
        + noise
    )
    final_score = np.clip(final_score, 0, 100)

    df = pd.DataFrame({
        "study_hours": study_hours,
        "attendance": attendance,
        "homework": homework,
        "participation": participation,
        "final_score": final_score,
    })

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    return df


if __name__ == "__main__":
    data = generate_data()
    print(f"Generated {len(data)} student records -> data/student_performance_data.csv")
    print(data.head())
