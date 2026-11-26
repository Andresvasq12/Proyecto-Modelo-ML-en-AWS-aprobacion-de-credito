"""Configuración de la inferencia por lotes (processing job de SageMaker)."""
import os

from ..modeling.config import ETIQUETAS_CLASES  # noqa: F401  (re-exportado)

# Carpetas dentro del contenedor del processing job. SageMaker copia la entrada de
# S3 a DIR_ENTRADA antes de arrancar y sube DIR_SALIDA a S3 cuando termina.
DIR_ENTRADA = '/opt/ml/processing/input'
DIR_SALIDA = '/opt/ml/processing/output'

# Bucket de datos: solo para archivar los archivos ya predichos (lo pasa el pipeline).
# Sin él (p. ej. en local) no se archiva nada.
BUCKET_DATOS = os.environ.get('BUCKET_DATOS', '')

# Carpetas dentro del bucket de datos
PREFIJO_ENTRADA = 'inferencia/entrada/'        # archivos nuevos a predecir
PREFIJO_PROCESADOS = 'inferencia/procesados/'  # adonde se mueven tras predecirlos
PREFIJO_RECHAZADOS = 'inferencia/rechazados/'  # archivos que no se pudieron predecir
PREFIJO_SALIDA = 'predicciones/'               # resultados: predicciones/fecha=AAAA-MM-DD/

# La entrada de un processing job no puede estar vacía: infra/deploy.py deja este
# marcador en inferencia/entrada/ y el script lo ignora (no es .csv ni .xlsx)
MARCADOR_ENTRADA = '.keep'

EXTENSIONES = ('.csv', '.xlsx')

# Columnas que se añaden a cada fila
COLUMNA_PROBABILIDAD = 'probabilidad_aprobada'
COLUMNA_PREDICCION = 'prediccion'              # 1 = Aprobada, 0 = Desistida
COLUMNA_ETIQUETA = 'resultado_predicho'
COLUMNA_VERSION = 'modelo_version'
COLUMNA_FECHA = 'fecha_prediccion'
