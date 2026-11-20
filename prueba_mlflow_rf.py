"""Prueba rápida: comparar 3 modelos con train/test registrados en MLflow.

Modelos: Random Forest, Regresión Logística y Gradient Boosting.

Ejecutar:
    uv run --no-project python prueba_mlflow_rf.py

Ver y comparar resultados:
    uv run --no-project mlflow ui
    (abrir http://127.0.0.1:5000, experimento "prueba_comparacion_modelos",
     seleccionar los runs y pulsar "Compare")
"""

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Datos de ejemplo (mismo split para todos los modelos)
X, y = load_breast_cancer(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# nombre -> (parámetros, constructor del modelo)
modelos = {
    "random_forest": (
        {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 2, "random_state": 42},
        lambda p: RandomForestClassifier(**p),
    ),
    "logistic_regression": (
        {"C": 1.0, "max_iter": 1000},
        # La regresión logística necesita escalar las variables
        lambda p: make_pipeline(StandardScaler(), LogisticRegression(**p)),
    ),
    "gradient_boosting": (
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "random_state": 42},
        lambda p: GradientBoostingClassifier(**p),
    ),
}

# Tipos que skops pide marcar como confiables al guardar (modelos creados por nosotros)
TIPOS_CONFIABLES = [
    "sklearn.tree._tree.Tree",
    "sklearn._loss.loss.HalfBinomialLoss",
    "sklearn._loss.link.LogitLink",
    "sklearn._loss.link.Interval",
]

mlflow.set_experiment("prueba_comparacion_modelos")

resultados = {}
for nombre, (params, crear_modelo) in modelos.items():
    with mlflow.start_run(run_name=nombre):
        model = crear_modelo(params)
        model.fit(X_train, y_train)

        pred_train = model.predict(X_train)
        pred_test = model.predict(X_test)
        proba_test = model.predict_proba(X_test)[:, 1]

        metrics = {
            "train_accuracy": accuracy_score(y_train, pred_train),
            "test_accuracy": accuracy_score(y_test, pred_test),
            "test_f1": f1_score(y_test, pred_test),
            "test_roc_auc": roc_auc_score(y_test, proba_test),
        }

        mlflow.set_tag("modelo", nombre)
        mlflow.log_param("model_name", nombre)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(X_train, pred_train),
            input_example=X_train.head(3),
            skops_trusted_types=TIPOS_CONFIABLES,
        )
        resultados[nombre] = metrics

# Tabla comparativa en consola
cols = ["train_accuracy", "test_accuracy", "test_f1", "test_roc_auc"]
print(f"\n{'modelo':<22}" + "".join(f"{c:>16}" for c in cols))
for nombre, m in sorted(resultados.items(), key=lambda kv: -kv[1]["test_roc_auc"]):
    print(f"{nombre:<22}" + "".join(f"{m[c]:>16.4f}" for c in cols))
