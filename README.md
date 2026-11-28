# Credit Risk Scoring API

Scores how likely a credit card applicant is to become a high-risk customer (risk score + Low/Medium/High band).

- **Backend:** FastAPI + scikit-learn (Random Forest inside one Pipeline)
- **Frontend:** plain HTML / CSS / JavaScript form that calls the API

## Project structure

```
credit-risk-scoring-api/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── features.py        # feature engineering shared by training + API
│   │   ├── schemas.py         # request / response validation (Pydantic)
│   │   ├── model_service.py   # loads the model, runs predictions
│   │   └── main.py            # FastAPI app and endpoints
│   ├── data/                  # put application_record.csv + credit_record.csv here
│   ├── models/                # train_model.py writes the model here
│   ├── train_model.py
│   └── requirements.txt
└── frontend/
    ├── index.html
    ├── style.css
    └── script.js
```

## Setup

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

## 1. Train the model (once)

Download `application_record.csv` and `credit_record.csv` from the Kaggle
"Credit Card Approval Prediction" dataset into `backend/data/`, then:

```bash
python train_model.py
```

This creates `models/credit_risk_pipeline.joblib` and `models/model_metadata.json`.

## 2. Run the API

```bash
uvicorn app.main:app --reload
```

- Interactive docs: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

## 3. Run the frontend

In a second terminal:

```bash
cd frontend
python -m http.server 5500
```

Open http://127.0.0.1:5500 and submit the form.

## Example request

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "gender": "F", "owns_car": false, "owns_realty": true, "children": 1,
  "family_members": 3, "annual_income": 270000, "income_type": "Working",
  "education": "Higher education", "family_status": "Married",
  "housing_type": "House / apartment", "age": 34, "years_employed": 6,
  "has_work_phone": false, "has_phone": true, "has_email": false,
  "occupation": "Sales staff"
}'
```
