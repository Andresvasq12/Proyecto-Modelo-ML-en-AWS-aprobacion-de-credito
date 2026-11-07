RUTA_DATOS = 'data/datos_anonimizados_publicos.xlsx'
CARPETA_SALIDA = 'dataset_modelo'
TARGET_ORIGINAL = 'Resolucion_Final'
TARGET = 'target'
CLASE_POSITIVA = 'Aprobada'
CLASES = ['Aprobada', 'Desistida']
RANDOM_STATE = 42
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