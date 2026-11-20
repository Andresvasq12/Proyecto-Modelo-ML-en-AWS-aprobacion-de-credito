"""Configuración específica del preprocesamiento de datos."""
from ..config import (  # noqa: F401  (re-exportados para usar como config.X)
    CLASE_POSITIVA,
    CLASES,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    RANDOM_STATE,
    TARGET,
)

RUTA_DATOS = DATA_RAW_DIR / 'datos_anonimizados_publicos.xlsx'
CARPETA_SALIDA = DATA_PROCESSED_DIR

TARGET_ORIGINAL = 'Resolucion_Final'
TEST_SIZE = 0.2
UMBRAL_MISSING = 0.10

VARIABLES_CATEGORICAS = [
    'Categoria_Articulo',
    'Clase_Contrato',
    'Clasificacion_Subtipo',
    'Condicion_Habitacional',
    'Grado_Academico',
    'Historial_Pago',
    'Nota_Crediticia',
    'Perfil_Laboral',
    'Posee_Garante',
    'Region_Geografica',
    'Sexo',
    'Situacion_Conyugal',
]

# --- Numéricas con transformación propia ---
VARIABLE_EDAD = 'Anios_Vida'
EDAD_MIN, EDAD_MAX = 18, 80              # fuera de rango -> media de train
VARIABLES_BINARIZAR = ['Sanciones_Pendientes']   # > 0 -> 1
VARIABLES_LOG = ['Pago_Anticipado']              # log1p

# --- Numéricas que pasan sin transformar ---
VARIABLES_NUMERICAS_PASSTHROUGH = [
    'Numero_Dependientes',
    'Meses_Plazo',
    'Monto_Credito',
    'Ingreso_Mensual',
    'Gasto_Mensual',
    'Nivel_Pasivos',
    'Obligaciones_Activas',
    'Score_Riesgo',
    'Meses_Experiencia',
]

# Columnas que NO son features (identificadores / fechas). El preprocesador
# las descarta porque no están en ninguna de las listas anteriores.
COLUMNAS_EXCLUIDAS = ['ID_Transaccion', 'Fecha_Registro']
