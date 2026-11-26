"""Configuración específica del entrenamiento y evaluación del modelo."""
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from ..config import (  # noqa: F401  (re-exportados para usar como config.X)
    CLASE_POSITIVA,
    MODELS_DIR,
    RANDOM_STATE,
    ROOT_DIR,
    RUTA_TEST,
    RUTA_TRAIN,
    TARGET,
)

# --- Validación ---
CV_FOLDS = 5
METRICA = 'roc_auc'

# --- MLflow ---
EXPERIMENTO = 'aprobacion_credito'

# --- Modelos a comparar ---
# nombre -> {
#   'estimador': clase de sklearn,
#   'escalar':   True si necesita StandardScaler antes del modelo,
#   'params':    hiperparámetros,
# }
# Para agregar o quitar un modelo basta con editar este diccionario.
# class_weight='balanced' compensa el desbalance (~64% Desistida / 36% Aprobada).
MODELOS = {
    'logistic_regression': {
        'estimador': LogisticRegression,
        'escalar': True,
        'params': {
            'C': 1.0,
            'max_iter': 2000,
            'class_weight': 'balanced',
        },
    },
    'random_forest': {
        'estimador': RandomForestClassifier,
        'escalar': False,
        'params': {
            'n_estimators': 300,
            'max_depth': 12,
            'min_samples_leaf': 5,
            'class_weight': 'balanced',
            'n_jobs': -1,
            'random_state': RANDOM_STATE,
        },
    },
    'hist_gradient_boosting': {
        'estimador': HistGradientBoostingClassifier,
        'escalar': False,
        'params': {
            'learning_rate': 0.05,
            'max_iter': 300,
            'max_leaf_nodes': 31,
            'early_stopping': True,
            'class_weight': 'balanced',
            'random_state': RANDOM_STATE,
        },
    },
}

# --- Evaluación ---
ETIQUETAS_CLASES = ['Desistida', 'Aprobada']   # orden: 0, 1
COLUMNAS_COMPARACION = [
    f'cv_{METRICA}_mean', 'train_roc_auc', 'test_roc_auc',
    'test_accuracy', 'test_precision', 'test_recall', 'test_f1',
]

# --- Serialización del modelo en MLflow ---
# Tipos que skops pide marcar como confiables al guardar: nuestros transformadores
# y los árboles de sklearn (modelos creados por nosotros).
TIPOS_CONFIABLES = [
    'sklearn.tree._tree.Tree',
    'sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor',
    'src.data_preparation.transformers.Binarizador',
    'src.data_preparation.transformers.ImputadorCategorico',
    'src.data_preparation.transformers.ImputadorRango',
    'src.data_preparation.transformers.Log1p',
    'src.data_preparation.transformers.MapeoCategorico',
]
# Carpeta copiada junto al modelo (los transformadores propios viven ahí)
CODE_PATHS = [str(ROOT_DIR / 'src')]

# --- Artefactos (mejor modelo según METRICA en test) ---
RUTA_MODELO = MODELS_DIR / 'modelo.joblib'
RUTA_METRICAS = MODELS_DIR / 'metricas.json'
