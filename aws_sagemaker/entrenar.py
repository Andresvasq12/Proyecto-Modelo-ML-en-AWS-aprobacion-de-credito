"""
Lanza un Training Job en SageMaker (SageMaker Python SDK v3, ModelTrainer) con la imagen
prebuilt de scikit-learn de AWS (script mode): el código del proyecto y un requirements.txt
se suben a S3 y SageMaker los monta en /opt/ml/input/data/code. No hace falta construir
ni subir la imagen a ECR para entrenar.

Ejecutar desde la raíz del proyecto:
    uv run --no-project python -m aws_sagemaker.entrenar
    uv run --no-project python -m aws_sagemaker.entrenar --sin-esperar
"""
import argparse
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from sagemaker.core import image_uris
from sagemaker.core.shapes import Tag
from sagemaker.train import ModelTrainer
from sagemaker.train.configs import (
    Compute, InputData, OutputDataConfig, SourceCode, StoppingCondition,
)

from src.modeling.config import RUTA_METRICAS

from . import config

# Donde SageMaker deja el source_dir dentro del contenedor (y directorio de trabajo del job)
DIR_CODIGO = '/opt/ml/input/data/code'

# Lo que antes ponía el Dockerfile con ENV
VARIABLES_BASE = {
    'PYTHONPATH': DIR_CODIGO,
    'PYTHONUNBUFFERED': '1',
    'DATA_RAW_DIR': '/opt/ml/input/data/raw',
    'MODELS_DIR': '/opt/ml/model',
    'MLFLOW_DISABLE_AGENT_HINT': '1',
    'GIT_PYTHON_REFRESH': 'quiet',
}


def imagen_entrenamiento(ctx: dict) -> str:
    """URI de la imagen oficial de scikit-learn para training en la región del contexto."""
    return image_uris.retrieve(
        framework='sklearn',
        region=ctx['region'],
        version=config.VERSION_SKLEARN,
        image_scope='training',
    )


def preparar_codigo(destino: Path) -> None:
    """Copia solo lo necesario (src/, entrypoint.py) a `destino` y genera requirements.txt
    desde uv.lock. Así no se suben data/, mlruns/, .venv ni credenciales.
    """
    shutil.copytree(config.ROOT_DIR / 'src', destino / 'src',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (destino / 'aws_sagemaker').mkdir()
    shutil.copy2(config.ROOT_DIR / 'aws_sagemaker' / 'entrypoint.py', destino / 'aws_sagemaker')
    requisitos = subprocess.run(
        ['uv', 'export', '--frozen', '--no-dev', '--group', 'aws',
         '--no-hashes', '--no-emit-project', '--no-header', '--no-annotate'],
        check=True, capture_output=True, text=True, cwd=config.ROOT_DIR,
    ).stdout
    (destino / 'requirements.txt').write_text(requisitos, encoding='utf-8')


def subir_codigo(ctx: dict) -> str:
    """Sube el código a S3 y devuelve el prefijo s3:// para SourceCode.source_dir.

    No se deja que el SDK suba la carpeta local: Session.upload_data arma las claves con
    os.path.relpath y en Windows quedan como 'src\\modeling/train.py', así que en el
    contenedor (Linux) no existe src/modeling. Aquí las claves van siempre con '/'.
    El prefijo es un hash del contenido: si el código no cambia, se reutiliza la misma ruta
    (y la definición del pipeline no cambia en cada upsert).
    """
    with tempfile.TemporaryDirectory(prefix='sm-codigo-') as tmp:
        raiz = Path(tmp)
        preparar_codigo(raiz)
        archivos = sorted(p for p in raiz.rglob('*') if p.is_file())
        huella = hashlib.sha256()
        for p in archivos:
            huella.update(p.relative_to(raiz).as_posix().encode())
            huella.update(p.read_bytes())
        prefijo = f"{config.PREFIJO_SDK}/codigo/{huella.hexdigest()[:16]}"
        s3 = ctx['sesion'].client('s3')
        for p in archivos:
            s3.upload_file(str(p), ctx['bucket_artefactos'],
                           f"{prefijo}/{p.relative_to(raiz).as_posix()}")
    # La barra final importa: el SDK solo acepta un prefijo S3 como carpeta si termina en '/'
    return f"s3://{ctx['bucket_artefactos']}/{prefijo}/"


def crear_trainer(ctx: dict, *, sesion, variables: dict | None = None) -> ModelTrainer:
    """ModelTrainer con la imagen prebuilt de sklearn (lo usan este script y el pipeline).

    El SDK instala requirements.txt y luego ejecuta `command` desde DIR_CODIGO.
    """
    return ModelTrainer(
        training_image=imagen_entrenamiento(ctx),
        source_code=SourceCode(
            source_dir=subir_codigo(ctx),
            requirements='requirements.txt',
            command='python aws_sagemaker/entrypoint.py train',
        ),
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
        environment={**VARIABLES_BASE, **(variables or {})},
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

    print(f"Training job ({config.TIPO_INSTANCIA}, imagen {trainer.training_image})")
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
