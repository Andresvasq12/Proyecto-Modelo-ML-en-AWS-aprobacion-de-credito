"""
Copia los runs de MLflow de un Training Job (output.tar.gz: mlflow.db + mlruns/)
a la MLflow App de SageMaker, para verlos en la interfaz de MLflow en AWS.

Copia parámetros, historial de métricas, tags y artefactos (gráficos y el modelo
logueado, bajo `model/`). Si el run ya fue importado para ese job, lo omite.

Ejecutar desde la raíz del proyecto:
    uv run --no-project python -m aws_sagemaker.importar_mlflow                  # último job
    uv run --no-project python -m aws_sagemaker.importar_mlflow --job <nombre>
"""
import argparse
import sqlite3
import tarfile
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag

from infra.deploy import buscar_mlflow_app
from src.modeling.config import EXPERIMENTO

from . import config

RUTA_EN_CONTENEDOR = '/opt/ml/output/data/'  # donde vivían mlflow.db y mlruns/ en el job
TAG_JOB = 'sagemaker_training_job'


def ultimo_job(sm) -> str:
    jobs = sm.list_training_jobs(
        NameContains=config.PROYECTO, StatusEquals='Completed',
        SortBy='CreationTime', SortOrder='Descending', MaxResults=1,
    )['TrainingJobSummaries']
    if not jobs:
        raise SystemExit('No hay training jobs completados.')
    return jobs[0]['TrainingJobName']


def descargar_salida(ctx: dict, job: str, destino: Path) -> Path:
    clave = f'{config.PREFIJO_ENTRENAMIENTO}{job}/output/output.tar.gz'
    archivo = destino / 'output.tar.gz'
    ctx['sesion'].client('s3').download_file(ctx['bucket_artefactos'], clave, str(archivo))
    with tarfile.open(archivo, 'r:gz') as tar:
        tar.extractall(destino, filter='data')
    return destino


def ruta_local(uri: str, carpeta: Path) -> Path:
    """Traduce /opt/ml/output/data/mlruns/... a la carpeta donde se extrajo."""
    return carpeta / uri.removeprefix('file://').removeprefix(RUTA_EN_CONTENEDOR)


def modelos_por_run(carpeta: Path) -> dict:
    """run_id -> ruta local de los artefactos de su LoggedModel (MLflow 3)."""
    with sqlite3.connect(carpeta / 'mlflow.db') as con:
        filas = con.execute('SELECT source_run_id, artifact_location FROM logged_models').fetchall()
    return {run_id: ruta_local(uri, carpeta) for run_id, uri in filas if run_id}


def importar_run(local: MlflowClient, remoto: MlflowClient, *, run, experimento_id: str,
                 job: str, carpeta: Path, ruta_modelo: Path | None) -> str:
    nombre = run.info.run_name
    existentes = remoto.search_runs(
        [experimento_id],
        filter_string=f"tags.{TAG_JOB} = '{job}' and tags.`mlflow.runName` = '{nombre}'",
    )
    if existentes:
        print(f'  {nombre}: ya importado ({existentes[0].info.run_id})')
        return existentes[0].info.run_id

    tags = {k: v for k, v in run.data.tags.items() if not k.startswith('mlflow.')}
    tags[TAG_JOB] = job
    nuevo = remoto.create_run(experimento_id, start_time=run.info.start_time,
                              tags=tags, run_name=nombre)
    run_id = nuevo.info.run_id

    metricas = [
        Metric(m.key, m.value, m.timestamp, m.step)
        for clave in run.data.metrics
        for m in local.get_metric_history(run.info.run_id, clave)
    ]
    remoto.log_batch(
        run_id,
        metrics=metricas,
        params=[Param(k, v) for k, v in run.data.params.items()],
    )

    artefactos = ruta_local(run.info.artifact_uri, carpeta)
    if artefactos.is_dir() and any(artefactos.iterdir()):
        remoto.log_artifacts(run_id, str(artefactos))
    if ruta_modelo and ruta_modelo.is_dir():
        remoto.log_artifacts(run_id, str(ruta_modelo), artifact_path='model')

    remoto.set_terminated(run_id, status=run.info.status, end_time=run.info.end_time)
    print(f'  {nombre}: importado ({run_id})')
    return run_id


def main(job: str | None = None) -> None:
    ctx = config.contexto()
    sm = ctx['sesion'].client('sagemaker')
    app = buscar_mlflow_app(sm, ctx['mlflow_app'])
    if app is None:
        raise SystemExit(f"No existe la MLflow App '{ctx['mlflow_app']}'. Ejecuta infra/deploy.py.")
    job = job or ultimo_job(sm)
    print(f"Importando runs del job {job} -> MLflow App {ctx['mlflow_app']}")

    with tempfile.TemporaryDirectory() as tmp:
        carpeta = descargar_salida(ctx, job, Path(tmp))
        local = MlflowClient(tracking_uri=f"sqlite:///{(carpeta / 'mlflow.db').as_posix()}")
        exp_local = local.get_experiment_by_name(EXPERIMENTO)
        if exp_local is None:
            raise SystemExit(f"El job no tiene el experimento '{EXPERIMENTO}'.")

        mlflow.set_tracking_uri(app['Arn'])
        remoto = MlflowClient()
        exp_remoto = remoto.get_experiment_by_name(EXPERIMENTO)
        experimento_id = (exp_remoto.experiment_id if exp_remoto
                          else remoto.create_experiment(EXPERIMENTO))

        modelos = modelos_por_run(carpeta)
        for run in local.search_runs([exp_local.experiment_id]):
            importar_run(local, remoto, run=run, experimento_id=experimento_id, job=job,
                         carpeta=carpeta, ruta_modelo=modelos.get(run.info.run_id))

    url = sm.create_presigned_mlflow_app_url(Arn=app['Arn'])['AuthorizedUrl']
    print(f'\nAbrir MLflow (enlace válido por poco tiempo):\n{url}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Importa runs de un training job a la MLflow App.')
    parser.add_argument('--job', help='Nombre del training job (por defecto, el último completado).')
    main(job=parser.parse_args().job)
