# 🚢 Titanic Survival Prediction

End-to-end Machine Learning project that predicts whether a Titanic passenger
would have survived, served through an interactive Streamlit application.

## Features

- **4-section UI** — Overview, Exploratory Data Analysis, Model Training, Live Prediction
- **Light / Dark mode** toggle with custom theming
- **Feature engineering** — FamilySize, IsAlone, Title extraction, AgeGroup buckets
- **Three classifiers** — Logistic Regression, Random Forest, XGBoost
- **Hyperparameter tuning** with `GridSearchCV` on the best candidate
- **Full evaluation** — Accuracy, Precision, Recall, F1, Confusion Matrix, ROC curve
- **Model persistence** with `joblib` (model + scaler + encoders bundled together)
- **Live prediction form** with probability output
- **Premium extras** — Model comparison chart, feature importance graph,
  sample predictions table, downloadable CSV results, loading spinners
- **Robust error handling** for missing data, bad inputs and untrained models

## Tech Stack

- Python 3.11
- Streamlit
- pandas / NumPy
- scikit-learn
- XGBoost
- Matplotlib / Seaborn
- joblib

## Project Structure

```
titanic_ml/
├── app.py                  # Streamlit entry point
├── data/
│   └── Titanic-Dataset.csv
├── models/                 # Saved model bundle (created after training)
├── src/
│   ├── preprocessing.py    # Cleaning + feature engineering pipeline
│   ├── model.py            # Training, tuning, evaluation, persistence
│   └── utils.py            # CSV download + theme CSS helpers
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
streamlit run app.py --server.port 5000
```

Then open the displayed URL in your browser, navigate to **Model Training**
and click **Train models** to fit the classifiers and persist the best one.
After that, head to **Prediction** to score new passengers.

## Results (typical)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | ~0.81 | ~0.78 | ~0.74 | ~0.76 |
| Random Forest       | ~0.83 | ~0.81 | ~0.76 | ~0.78 |
| XGBoost             | ~0.84 | ~0.82 | ~0.78 | ~0.80 |

(Exact numbers vary slightly with the train/test split.)
