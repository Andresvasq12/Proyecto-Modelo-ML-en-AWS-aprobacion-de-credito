"""Configuración del registro de modelos (MLflow Model Registry)."""
from ..modeling.config import EXPERIMENTO, METRICA  # noqa: F401  (re-exportados)

# Nombre del modelo en el Model Registry
NOMBRE_MODELO_REGISTRADO = 'modelo_aprobacion_credito'

# Alias que apunta a la versión en producción
ALIAS_CHAMPION = 'champion'

# Métrica con la que se elige el mejor run (mayor es mejor)
METRICA_SELECCION = f'test_{METRICA}'

# Ruta del modelo dentro de cada run (definida en modeling.utils.registrar_modelo)
ARTEFACTO_MODELO = 'model'
