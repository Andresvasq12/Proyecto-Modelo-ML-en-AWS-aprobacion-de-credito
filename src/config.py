"""
Configuración compartida por todas las etapas (data prep, modelado, EDA).

Aquí solo va lo que usan dos o más módulos. Lo específico de cada etapa
vive en su propio `config.py` (data_preparation/, modeling/), que importa
desde este archivo para no duplicar valores.
"""
from pathlib import Path

# --- Rutas (relativas a la raíz del proyecto, no al directorio de ejecución) ---
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / 'data'
DATA_RAW_DIR = DATA_DIR / 'raw'              # datos originales, nunca se modifican
DATA_PROCESSED_DIR = DATA_DIR / 'processed'  # datasets generados por el pipeline
MODELS_DIR = ROOT_DIR / 'models'             # modelos entrenados y artefactos

RUTA_TRAIN = DATA_PROCESSED_DIR / 'train.csv'
RUTA_TEST = DATA_PROCESSED_DIR / 'test.csv'

# --- Target ---
TARGET = 'target'
CLASE_POSITIVA = 'Aprobada'
CLASES = ['Aprobada', 'Desistida']

# --- Reproducibilidad ---
RANDOM_STATE = 42
