# 🎓 Student Performance Prediction

A complete, end-to-end machine learning project that predicts a student's
final score from four inputs: **study hours**, **attendance**, **homework**,
and **participation**.

Three regression models are trained and compared:

| # | Algorithm |
|---|---|
| 1 | Linear Regression |
| 2 | Random Forest Regressor |
| 3 | Gradient Boosting Regressor |

---

## 📁 Project Structure

```
student-performance-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── main.py                  # runs the full pipeline end-to-end
├── predict.py                # CLI: predict a single student's score
├── app.py                    # Streamlit interactive demo
├── data/
│   └── student_performance_data.csv   # generated dataset
├── src/
│   ├── data_generator.py     # creates the synthetic dataset
│   ├── preprocessing.py      # loading + train/test split
│   ├── train.py               # trains & saves models
│   ├── evaluate.py            # computes MAE / RMSE / R²
│   └── visualize.py           # plots & feature importance
├── models/                   # saved .joblib models (created after running main.py)
├── outputs/
│   ├── model_comparison_results.csv
│   └── results_plot.png
└── tests/
    └── test_pipeline.py       # pytest sanity checks
```

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

---

## 🚀 Usage

### 1. Run the full pipeline (generate data → train → evaluate → plot)

```bash
python main.py
```

This creates:
- `data/student_performance_data.csv` — the dataset
- `models/*.joblib` — the three trained models
- `outputs/model_comparison_results.csv` — metrics table
- `outputs/results_plot.png` — predicted-vs-actual chart + feature importance

### 2. Predict a single student from the command line

```bash
python predict.py --study_hours 6 --attendance 90 --homework 85 --participation 70
python predict.py --study_hours 6 --attendance 90 --homework 85 --participation 70 --model gradient_boosting
```

### 3. Launch the interactive demo

```bash
streamlit run app.py
```

Adjust the sliders for study hours, attendance, homework, and participation,
pick a model, and get a live predicted score.

### 4. Run the tests

```bash
pytest tests/
```

---

## 📊 Using Your Own Data

Replace the contents of `data/student_performance_data.csv` with real
records, keeping these column names:

```
study_hours, attendance, homework, participation, final_score
```

Then just run `python main.py` again — every downstream step (training,
evaluation, plotting) works unchanged.

---

## 📈 Example Results

| Model | MAE | RMSE | R² Score |
|---|---|---|---|
| Linear Regression | ~3.9 | ~4.9 | ~0.80 |
| Random Forest | ~4.2 | ~5.2 | ~0.78 |
| Gradient Boosting | ~4.2 | ~5.2 | ~0.78 |

*(Exact numbers vary by random seed and dataset — these come from the
included synthetic data.)*

---

## 🔮 Possible Extensions

- Add more algorithms (SVR, XGBoost, a small neural network)
- Hyperparameter tuning with `GridSearchCV` / `Optuna`
- Cross-validation instead of a single train/test split
- Feature engineering (e.g. interaction terms, historical trends)
- Deploy `app.py` to Streamlit Community Cloud for a public demo
