"""
Configuración compartida por todas las etapas (data prep, modelado, EDA).

Aquí solo va lo que usan dos o más módulos. Lo específico de cada etapa
vive en su propio `config.py` (data_preparation/, modeling/), que importa
desde este archivo para no duplicar valores.
"""
import os
from pathlib import Path

# --- Rutas (relativas a la raíz del proyecto, no al directorio de ejecución) ---
ROOT_DIR = Path(__file__).resolve().parents[1]

# DATA_RAW_DIR y MODELS_DIR se pueden sobrescribir con variables de entorno del
# mismo nombre (la imagen de SageMaker las apunta a /opt/ml/input/data/raw y /opt/ml/model).
DATA_DIR = ROOT_DIR / 'data'
DATA_RAW_DIR = Path(os.environ.get('DATA_RAW_DIR', DATA_DIR / 'raw'))  # datos originales
DATA_PROCESSED_DIR = DATA_DIR / 'processed'  # datasets generados por el pipeline
MODELS_DIR = Path(os.environ.get('MODELS_DIR', ROOT_DIR / 'models'))   # modelos y artefactos

RUTA_TRAIN = DATA_PROCESSED_DIR / 'train.csv'
RUTA_TEST = DATA_PROCESSED_DIR / 'test.csv'

# --- Target ---
TARGET = 'target'
CLASE_POSITIVA = 'Aprobada'
CLASES = ['Aprobada', 'Desistida']

# --- Reproducibilidad ---
RANDOM_STATE = 42
