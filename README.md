# Heart Disease Prediction API

A FastAPI service that serves a scikit-learn model (StandardScaler + RandomForest) trained on the [Kaggle Heart Disease dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset). It predicts whether heart disease is present from 13 clinical features. The app is Dockerized and deployed on Render.

**Live URL:** https://heart-disease-prediction-ften.onrender.com (Swagger UI at `/docs`)

## Project structure

```
heart-disease-prediction/
├── app/
│   ├── __init__.py
│   ├── main.py          (FastAPI app and endpoints)
│   └── schemas.py       (Pydantic input/output models)
├── model/
│   └── heart_model.joblib
├── data/heart.csv
├── train.py             (trains and saves the model)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## Model

- Dataset: 1025 rows, reduced to 302 after dropping duplicate rows (so the same patient never appears in both train and test)
- Model: `StandardScaler` + `RandomForestClassifier(n_estimators=200)`
- Test accuracy: about 0.75, ROC AUC: about 0.87 (80/20 stratified split)

The goal of this project is deployment, not maximum accuracy.

## Run locally (without Docker)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

python train.py                 # creates model/heart_model.joblib
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs

## Run with Docker

```bash
docker-compose build
docker-compose up
```

Open http://localhost:8000/docs

## Endpoints

| Method | Path       | Description                         |
|--------|------------|-------------------------------------|
| GET    | `/health`  | Health check and model status       |
| GET    | `/info`    | Model type and feature list         |
| POST   | `/predict` | Returns `heart_disease: true/false` |

### Example request

```bash
curl -X POST https://heart-disease-prediction-ften.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"age":52,"sex":1,"cp":0,"trestbps":125,"chol":212,"fbs":0,"restecg":1,"thalach":168,"exang":0,"oldpeak":1.0,"slope":2,"ca":2,"thal":3}'
```

### Example response

```json
{"heart_disease": false, "probability": 0.12}
```
