"""
Command-line prediction for a single student.

Example:
    python predict.py --study_hours 6 --attendance 90 --homework 85 --participation 70
    python predict.py --study_hours 6 --attendance 90 --homework 85 --participation 70 --model gradient_boosting
"""

import argparse

import joblib
import pandas as pd


def predict(study_hours: float, attendance: float, homework: float, participation: float,
            model_name: str = "random_forest", models_dir: str = "models") -> float:
    model = joblib.load(f"{models_dir}/{model_name}.joblib")
    X = pd.DataFrame([{
        "study_hours": study_hours,
        "attendance": attendance,
        "homework": homework,
        "participation": participation,
    }])
    return float(model.predict(X)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict a student's final score")
    parser.add_argument("--study_hours", type=float, required=True, help="Weekly study hours")
    parser.add_argument("--attendance", type=float, required=True, help="Attendance percentage")
    parser.add_argument("--homework", type=float, required=True, help="Homework score percentage")
    parser.add_argument("--participation", type=float, required=True, help="Participation score percentage")
    parser.add_argument("--model", type=str, default="random_forest",
                         choices=["linear_regression", "random_forest", "gradient_boosting"],
                         help="Which trained model to use")
    args = parser.parse_args()

    score = predict(args.study_hours, args.attendance, args.homework, args.participation, args.model)
    print(f"Predicted final score ({args.model.replace('_', ' ').title()}): {score:.2f} / 100")
