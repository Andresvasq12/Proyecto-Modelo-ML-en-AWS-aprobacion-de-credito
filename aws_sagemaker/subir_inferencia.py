"""
Sube un archivo a predecir a s3://<bucket-datos>/inferencia/entrada/. La siguiente
ejecución del pipeline de inferencia lo predice y lo mueve a inferencia/procesados/.

El archivo (.csv o .xlsx) debe tener las mismas columnas crudas que el Excel de
entrenamiento; la columna objetivo no hace falta.

Ejecutar desde la raíz del proyecto:
    uv run --no-project python -m aws_sagemaker.subir_inferencia --archivo nuevos.csv
    uv run --no-project python -m aws_sagemaker.subir_inferencia --desde-test   # prueba con X_test
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from . import config


def main(*, archivo: str | None, desde_test: bool) -> None:
    ctx = config.contexto()
    s3 = ctx['sesion'].client('s3')

    if desde_test:
        from src.data_preparation.data_prep import cargar_split

        _, X_test, _, _ = cargar_split()  # features crudas, sin target
        nombre = f"test_{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.csv"
        clave = f'{config.PREFIJO_ENTRADA_INFERENCIA}{nombre}'
        s3.put_object(Bucket=ctx['bucket_datos'], Key=clave, ContentType='text/csv',
                      Body=X_test.to_csv(index=False).encode('utf-8'))
        filas = len(X_test)
    else:
        ruta = Path(archivo)
        if ruta.suffix.lower() not in ('.csv', '.xlsx'):
            raise SystemExit('El archivo debe ser .csv o .xlsx')
        clave = f'{config.PREFIJO_ENTRADA_INFERENCIA}{ruta.name}'
        s3.upload_file(str(ruta), ctx['bucket_datos'], clave)
        filas = '?'

    print(f"Subido ({filas} filas) -> s3://{ctx['bucket_datos']}/{clave}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Sube un archivo a la entrada de inferencia.')
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument('--archivo', help='Ruta local del .csv o .xlsx a predecir.')
    grupo.add_argument('--desde-test', action='store_true', help='Subir X_test (prueba).')
    args = parser.parse_args()
    main(archivo=args.archivo, desde_test=args.desde_test)
