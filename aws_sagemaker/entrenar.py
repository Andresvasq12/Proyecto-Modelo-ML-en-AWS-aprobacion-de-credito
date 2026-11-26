"""
Lanza un Training Job en SageMaker (SageMaker Python SDK v3, ModelTrainer) con la imagen
de ECR y los datos de S3, muestra los logs mientras entrena y, al terminar, las métricas
del mejor modelo.

Ejecutar desde la raíz del proyecto:
    uv run --no-project python -m aws_sagemaker.entrenar
    uv run --no-project python -m aws_sagemaker.entrenar --sin-esperar
"""
import argparse
import io
import json
import tarfile

from sagemaker.core.shapes import Tag
from sagemaker.train import ModelTrainer
from sagemaker.train.configs import Compute, InputData, OutputDataConfig, StoppingCondition

from src.modeling.config import RUTA_METRICAS

from . import config


def crear_trainer(ctx: dict, *, sesion, variables: dict | None = None) -> ModelTrainer:
    """ModelTrainer de la imagen del proyecto (lo usan este script y el pipeline de entrenamiento).

    Sin `source_code`, el SDK no cambia el comando del contenedor: SageMaker lo arranca
    como `docker run <imagen> train` (ver entrypoint.py).
    """
    return ModelTrainer(
        training_image=ctx['uri_imagen'],
        role=config.arn_rol(ctx, config.ROL_SAGEMAKER),
        base_job_name=config.PROYECTO,
        compute=Compute(
            instance_type=config.TIPO_INSTANCIA,
            instance_count=1,
            volume_size_in_gb=config.VOLUMEN_GB,
        ),
        stopping_condition=StoppingCondition(max_runtime_in_seconds=config.MAX_SEGUNDOS),
        output_data_config=OutputDataConfig(
            s3_output_path=f"s3://{ctx['bucket_artefactos']}/{config.PREFIJO_ENTRENAMIENTO}",
        ),
        environment=variables,
        tags=[Tag(key=k, value=v) for k, v in ctx['tags'].items()],
        sagemaker_session=sesion,
    )


def entradas(ctx: dict) -> list[InputData]:
    """Canal "raw" -> /opt/ml/input/data/raw dentro del contenedor."""
    return [InputData(
        channel_name='raw',
        data_source=f"s3://{ctx['bucket_datos']}/{config.PREFIJO_RAW}",
    )]


def leer_metricas(ctx: dict, uri_modelo: str) -> dict:
    """Descarga model.tar.gz y devuelve el metricas.json que guardó train.py."""
    bucket, clave = uri_modelo.removeprefix('s3://').split('/', 1)
    contenido = ctx['sesion'].client('s3').get_object(Bucket=bucket, Key=clave)['Body'].read()
    with tarfile.open(fileobj=io.BytesIO(contenido), mode='r:gz') as tar:
        return json.load(tar.extractfile(RUTA_METRICAS.name))


def main(sin_esperar: bool = False) -> None:
    ctx = config.contexto()
    trainer = crear_trainer(ctx, sesion=config.sesion_sagemaker(ctx))

    print(f"Training job ({config.TIPO_INSTANCIA}, imagen {ctx['uri_imagen']})")
    trainer.train(input_data_config=entradas(ctx), wait=not sin_esperar, logs=not sin_esperar)

    job = trainer._latest_training_job  # acceso documentado por el SDK (ModelTrainer docstring)
    if sin_esperar:
        print(f'Lanzado: {job.training_job_name}')
        print(f'Logs: CloudWatch /aws/sagemaker/TrainingJobs -> {job.training_job_name}/algo-1-*')
        return

    job.refresh()
    if job.training_job_status != 'Completed':
        raise SystemExit(f'Falló ({job.training_job_status}): {job.failure_reason}')
    uri_modelo = job.model_artifacts.s3_model_artifacts
    metricas = leer_metricas(ctx, uri_modelo)
    print(f'\nJob: {job.training_job_name}\nModelo: {uri_modelo}')
    print(f"Mejor modelo: {metricas['modelo']} | test_roc_auc = {metricas['test_roc_auc']:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Lanza un Training Job en SageMaker.')
    parser.add_argument('--sin-esperar', action='store_true', help='No esperar a que termine.')
    main(sin_esperar=parser.parse_args().sin_esperar)
