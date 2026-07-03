# Customer Churn Prediction

Identify telecom customers likely to churn from contract, service and billing attributes.

## Dataset
**Source (Kaggle):** https://www.kaggle.com/datasets/blastchar/telco-customer-churn

7,043 customers x 21 columns. Target is `Churn` (Yes/No). Includes tenure, contract type, internet/phone services, payment method, monthly and total charges. `TotalCharges` contains blank strings for new customers and is coerced to numeric then imputed.

A schema-accurate **sample dataset** is included in `data/` so the project runs immediately. To use the full real dataset:
```bash
pip install kaggle          # then add ~/.kaggle/kaggle.json
python data/download_data.py
```

## Model / Approach
GradientBoostingClassifier in a Pipeline with scaling + one-hot encoding.

## Project structure
```
02_customer_churn/
├── data/
│   ├── telco_customer_churn.csv
│   └── download_data.py
├── src/
│   ├── data_preprocessing.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── train.py
├── models/          # trained model artifacts
├── outputs/         # plots, KPIs, reports
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run
1. Train the model
   ```bash
   python src/train.py
   ```
2. Evaluate + generate plots
   ```bash
   python src/evaluate.py
   ```
3. Predict for a sample customer
   ```bash
   python src/predict.py
   ```

## Notes
- Code is organized as importable modules under `src/` with a single responsibility each.
- Trained artifacts are written to `models/`; plots and reports to `outputs/`.
- The included sample data is synthetic and only meant to make the pipeline runnable end-to-end; metrics on the real Kaggle data will differ.
