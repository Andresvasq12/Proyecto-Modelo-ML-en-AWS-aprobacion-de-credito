"""Funciones auxiliares del entrenamiento: modelos, métricas, gráficos, MLflow y artefactos."""
import json

import joblib
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from ..data_preparation.preprocessing import build_preprocessor  # noqa: E402
from . import config  # noqa: E402


# --- Construcción de modelos ---

def crear_estimador(*, nombre: str):
    """Clasificador (sin entrenar) definido en `config.MODELOS[nombre]`."""
    if nombre not in config.MODELOS:
        raise ValueError(
            f"Modelo desconocido: '{nombre}'. Disponibles: {list(config.MODELOS)}"
        )
    definicion = config.MODELOS[nombre]
    estimador = definicion['estimador'](**definicion['params'])
    if definicion.get('escalar', False):
        return Pipeline([('escalar', StandardScaler()), ('clf', estimador)])
    return estimador


def crear_pipeline(*, nombre: str) -> Pipeline:
    """Pipeline completo: datos crudos -> preprocesador -> modelo."""
    return Pipeline([
        ('preprocesador', build_preprocessor()),
        ('modelo', crear_estimador(nombre=nombre)),
    ])


# --- Evaluación ---

def validacion_cruzada(*, pipeline: Pipeline, X, y) -> dict:
    """CV estratificada sobre train; el preprocesador se ajusta dentro de cada fold."""
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring=config.METRICA, n_jobs=-1)
    return {
        f'cv_{config.METRICA}_mean': scores.mean(),
        f'cv_{config.METRICA}_std': scores.std(),
    }


def predecir(*, pipeline: Pipeline, X):
    """Devuelve (clases predichas, probabilidad de la clase positiva)."""
    return pipeline.predict(X), pipeline.predict_proba(X)[:, 1]


def calcular_metricas(*, y_true, y_pred, y_proba, prefijo: str) -> dict:
    return {
        f'{prefijo}_roc_auc': roc_auc_score(y_true, y_proba),
        f'{prefijo}_accuracy': accuracy_score(y_true, y_pred),
        f'{prefijo}_precision': precision_score(y_true, y_pred),
        f'{prefijo}_recall': recall_score(y_true, y_pred),
        f'{prefijo}_f1': f1_score(y_true, y_pred),
    }


def graficos_evaluacion(*, y_true, y_pred, y_proba, nombre: str):
    """Figura con matriz de confusión y curva ROC."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=config.ETIQUETAS_CLASES, cmap='Blues', ax=axes[0]
    )
    axes[0].set_title('Matriz de confusión (test)')
    RocCurveDisplay.from_predictions(y_true, y_proba, ax=axes[1], name=nombre)
    axes[1].plot([0, 1], [0, 1], 'k--', lw=1)
    axes[1].set_title('Curva ROC (test)')
    fig.tight_layout()
    return fig


# --- MLflow ---

def registrar_parametros(*, nombre: str, params: dict, extra: dict) -> None:
    mlflow.set_tag('modelo', nombre)
    mlflow.log_param('model_name', nombre)
    mlflow.log_params(params)
    mlflow.log_params(extra)


def registrar_figura(*, fig, nombre_archivo: str) -> None:
    mlflow.log_figure(fig, nombre_archivo)
    plt.close(fig)


def registrar_modelo(*, pipeline: Pipeline, X_ejemplo, y_ejemplo) -> None:
    mlflow.sklearn.log_model(
        pipeline,
        name='model',
        signature=infer_signature(X_ejemplo, y_ejemplo),
        input_example=X_ejemplo.head(3),
        skops_trusted_types=config.TIPOS_CONFIABLES,
        code_paths=config.CODE_PATHS,
    )


# --- Comparación y artefactos ---

def tabla_comparativa(*, resultados: dict) -> pd.DataFrame:
    """Métricas de todos los modelos ordenadas por METRICA en test (mejor primero)."""
    tabla = pd.DataFrame({n: r['metricas'] for n, r in resultados.items()}).T
    return tabla.sort_values(f'test_{config.METRICA}', ascending=False)


def guardar_mejor_modelo(*, nombre: str, resultado: dict) -> None:
    """Marca el run en MLflow y guarda el pipeline y sus métricas en models/."""
    mlflow.MlflowClient().set_tag(resultado['run_id'], 'mejor_modelo', 'true')

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(resultado['pipeline'], config.RUTA_MODELO)
    with open(config.RUTA_METRICAS, 'w', encoding='utf-8') as f:
        json.dump({
            'modelo': nombre,
            'run_id': resultado['run_id'],
            **{k: float(v) for k, v in resultado['metricas'].items()},
        }, f, indent=2)
