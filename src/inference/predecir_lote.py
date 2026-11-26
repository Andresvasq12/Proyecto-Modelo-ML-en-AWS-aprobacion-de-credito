"""
Predicción por lotes con el modelo @champion del Model Registry de MLflow.

Pensado para un processing job de SageMaker (paso "Predecir" del pipeline de inferencia):
    entrada  s3://<bucket-datos>/inferencia/entrada/  ->  /opt/ml/processing/input
    salida   /opt/ml/processing/output                ->  s3://<bucket-datos>/predicciones/

Por cada .csv / .xlsx de la entrada (columnas crudas) escribe
    fecha=AAAA-MM-DD/<archivo>_predicciones.csv
con las filas originales más la probabilidad, la predicción y la versión del modelo.
Los archivos que no se pueden predecir (p. ej. faltan columnas) se listan en
fecha=AAAA-MM-DD/errores.json y no detienen al resto.

Si recibe BUCKET_DATOS, al final mueve en S3 los archivos predichos a
inferencia/procesados/ y los fallidos a inferencia/rechazados/, para no volver a
procesarlos al día siguiente.

En local (sin archivar nada en S3):
    $env:MLFLOW_TRACKING_URI = "<ARN de la MLflow App>"
    uv run --no-project python -m src.inference.predecir_lote --entrada <carpeta> --salida <carpeta>
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

from ..registry import config as config_registry
from ..registry.utils import obtener_champion
from . import config


def listar_archivos(entrada: Path) -> list[Path]:
    return sorted(p for p in entrada.rglob('*')
                  if p.is_file() and p.suffix.lower() in config.EXTENSIONES)


def leer(archivo: Path) -> pd.DataFrame:
    if archivo.suffix.lower() == '.xlsx':
        return pd.read_excel(archivo)
    return pd.read_csv(archivo)


def predecir(df: pd.DataFrame, *, pipeline, version: str, fecha: str) -> pd.DataFrame:
    """Devuelve las filas de entrada con la probabilidad, la predicción y la versión del modelo."""
    columnas = list(pipeline.feature_names_in_)  # columnas crudas con las que se entrenó
    faltan = [c for c in columnas if c not in df.columns]
    if faltan:
        raise ValueError(f'faltan columnas: {faltan}')

    X = df[columnas]
    prediccion = pipeline.predict(X)
    return df.assign(**{
        config.COLUMNA_PROBABILIDAD: pipeline.predict_proba(X)[:, 1],
        config.COLUMNA_PREDICCION: prediccion,
        config.COLUMNA_ETIQUETA: [config.ETIQUETAS_CLASES[int(p)] for p in prediccion],
        config.COLUMNA_VERSION: version,
        config.COLUMNA_FECHA: fecha,
    })


def cargar_modelo():
    """Pipeline sklearn de la versión @champion (con predict_proba) y su número de versión."""
    champion = obtener_champion(client=MlflowClient())
    if champion is None:
        raise SystemExit('No hay modelo @champion. Ejecuta antes el pipeline de entrenamiento.')
    uri = f'models:/{config_registry.NOMBRE_MODELO_REGISTRADO}/{champion.version}'
    print(f'Modelo {uri} (@{config_registry.ALIAS_CHAMPION})')
    return mlflow.pyfunc.load_model(uri).get_raw_model(), champion.version


def archivar(*, bucket: str, entrada: Path, archivos: list[Path], prefijo_destino: str,
             fecha: str) -> None:
    """Mueve en S3 los archivos de inferencia/entrada/ a <prefijo_destino>fecha=.../."""
    import boto3

    s3 = boto3.client('s3')
    for archivo in archivos:
        origen = config.PREFIJO_ENTRADA + archivo.relative_to(entrada).as_posix()
        destino = f'{prefijo_destino}fecha={fecha}/{archivo.name}'
        s3.copy_object(Bucket=bucket, Key=destino, CopySource={'Bucket': bucket, 'Key': origen})
        s3.delete_object(Bucket=bucket, Key=origen)
        print(f'  s3://{bucket}/{origen} -> {destino}')


def main(*, entrada: Path, salida: Path, bucket: str) -> None:
    archivos = listar_archivos(entrada)
    if not archivos:
        print(f'No hay archivos {config.EXTENSIONES} en {entrada}. Nada que predecir.')
        return

    pipeline, version = cargar_modelo()
    fecha = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    carpeta = salida / f'fecha={fecha}'
    carpeta.mkdir(parents=True, exist_ok=True)
    print(f'{len(archivos)} archivo(s) a predecir')

    predichos, errores = [], {}
    for archivo in archivos:
        try:
            resultado = predecir(leer(archivo), pipeline=pipeline, version=version, fecha=fecha)
        except Exception as e:  # un archivo malo no frena al resto
            errores[archivo.name] = str(e)
            print(f'  {archivo.name}: ERROR {e}')
            continue
        destino = carpeta / f'{archivo.stem}_predicciones.csv'
        resultado.to_csv(destino, index=False)
        predichos.append(archivo)
        aprobadas = int(resultado[config.COLUMNA_PREDICCION].sum())
        print(f'  {archivo.name}: {len(resultado)} filas, {aprobadas} aprobadas -> {destino.name}')

    if errores:
        (carpeta / 'errores.json').write_text(
            json.dumps(errores, ensure_ascii=False, indent=2), encoding='utf-8'
        )

    if bucket:
        print('Archivando en S3:')
        archivar(bucket=bucket, entrada=entrada, archivos=predichos,
                 prefijo_destino=config.PREFIJO_PROCESADOS, fecha=fecha)
        archivar(bucket=bucket, entrada=entrada, archivos=[a for a in archivos if a.name in errores],
                 prefijo_destino=config.PREFIJO_RECHAZADOS, fecha=fecha)

    print(f'Listo: {len(predichos)} predicho(s), {len(errores)} con error')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predicción por lotes con el modelo champion.')
    parser.add_argument('--entrada', type=Path, default=Path(config.DIR_ENTRADA))
    parser.add_argument('--salida', type=Path, default=Path(config.DIR_SALIDA))
    parser.add_argument('--bucket', default=config.BUCKET_DATOS,
                        help='Bucket de datos para archivar lo procesado (opcional).')
    args = parser.parse_args()
    main(entrada=args.entrada, salida=args.salida, bucket=args.bucket)
