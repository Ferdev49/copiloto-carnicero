"""
Copiloto Carnicero - modelo de demanda (SageMaker, contenedor SKLearn).

El mismo archivo sirve para:
  1) ENTRENAR: SageMaker lo ejecuta como training job (bloque __main__).
  2) SERVIR:   el endpoint usa model_fn / input_fn / predict_fn / output_fn.

Predice cuántos kg de cada producto venderá la carnicería en una fecha.
"""
import argparse
import json
import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = ["producto", "dia_semana", "dia_mes", "mes", "es_quincena", "es_festivo"]
TARGET = "kg_vendidos"


# ---------- ENTRENAMIENTO ----------
def entrenar(train_dir, model_dir):
    df = pd.read_csv(os.path.join(train_dir, "ventas_carniceria.csv"))
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    pre = ColumnTransformer(
        [("producto", OneHotEncoder(handle_unknown="ignore"), ["producto"])],
        remainder="passthrough",
    )
    modelo = Pipeline([
        ("pre", pre),
        ("gbr", GradientBoostingRegressor(n_estimators=300, max_depth=4, random_state=42)),
    ])
    modelo.fit(X_tr, y_tr)

    mae = mean_absolute_error(y_te, modelo.predict(X_te))
    print(f"MAE (error promedio): {mae:.2f} kg")  # SageMaker lo guarda en CloudWatch

    joblib.dump(modelo, os.path.join(model_dir, "model.joblib"))


# ---------- INFERENCIA (endpoint) ----------
def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(body, content_type):
    if content_type != "application/json":
        raise ValueError(f"Content-Type no soportado: {content_type}")
    datos = json.loads(body)
    return pd.DataFrame(datos["instancias"])


def predict_fn(df, modelo):
    preds = modelo.predict(df[FEATURES])
    return [max(0.0, round(float(p), 1)) for p in preds]


def output_fn(predicciones, accept):
    return json.dumps({"predicciones": predicciones})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "./modelo"))
    p.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "./datos"))
    a = p.parse_args()
    os.makedirs(a.model_dir, exist_ok=True)
    entrenar(a.train, a.model_dir)
