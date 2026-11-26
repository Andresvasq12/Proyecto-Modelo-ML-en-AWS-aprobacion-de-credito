"""
Sube el Excel de data/raw/ al bucket de datos (s3://<bucket-datos>/raw/).

Ejecutar desde la raíz del proyecto:
    uv run --no-project python -m aws_sagemaker.subir_datos
"""
from src.data_preparation.config import RUTA_DATOS

from . import config


def main() -> None:
    ctx = config.contexto()
    clave = f'{config.PREFIJO_RAW}{RUTA_DATOS.name}'
    ctx['sesion'].client('s3').upload_file(str(RUTA_DATOS), ctx['bucket_datos'], clave)
    print(f"Subido {RUTA_DATOS.name} -> s3://{ctx['bucket_datos']}/{clave}")


if __name__ == '__main__':
    main()
