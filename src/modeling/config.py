"""Configuración específica del entrenamiento y evaluación del modelo."""
from ..config import (  # noqa: F401  (re-exportados para usar como config.X)
    CLASE_POSITIVA,
    MODELS_DIR,
    RANDOM_STATE,
    RUTA_TEST,
    RUTA_TRAIN,
    TARGET,
)

# --- Validación ---
CV_FOLDS = 5
METRICA = 'roc_auc'

# --- Modelo ---
# Ajustar según el algoritmo elegido (LogisticRegression, RandomForest, XGBoost...)
HIPERPARAMETROS = {
    'random_state': RANDOM_STATE,
}

# --- Artefactos ---
RUTA_MODELO = MODELS_DIR / 'modelo.joblib'
RUTA_METRICAS = MODELS_DIR / 'metricas.json'
