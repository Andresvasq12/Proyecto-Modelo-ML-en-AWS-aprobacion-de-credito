"""
Configuración de los trabajos en SageMaker (nombres de recursos, rol, instancias) y
sesiones del SageMaker Python SDK v3.

La infraestructura (buckets, ECR, IAM, MLflow App) se crea con boto3 en infra/deploy.py;
los jobs y pipelines de ML se definen con el SDK (aws_sagemaker/entrenar.py y pipeline.py).
"""
import os

import boto3

from infra import deploy as infra
from infra.deploy import PROYECTO, REGION, recursos  # noqa: F401  (re-exportados)
from src.config import ROOT_DIR  # noqa: F401
from src.inference.config import DIR_ENTRADA as DIR_ENTRADA_INFERENCIA  # noqa: F401
from src.inference.config import DIR_SALIDA as DIR_SALIDA_INFERENCIA  # noqa: F401
from src.inference.config import PREFIJO_ENTRADA as PREFIJO_ENTRADA_INFERENCIA  # noqa: F401
from src.inference.config import PREFIJO_SALIDA as PREFIJO_PREDICCIONES  # noqa: F401

ENTORNO = os.environ.get('ENTORNO', 'dev')

# Rol que SageMaker asume para leer S3 / ECR y escribir logs
ROL_SAGEMAKER = os.environ.get('ROL_SAGEMAKER', infra.ROL_SAGEMAKER)

# --- Imagen ---
TAG_IMAGEN = os.environ.get('TAG_IMAGEN', 'latest')
DOCKERFILE = 'aws_sagemaker/Dockerfile'

# Imagen prebuilt de scikit-learn (AWS) para el training job: el código se sube aparte
# (script mode). 1.2-1 trae Python 3.9 y no sirve con pandas>=3 / requires-python>=3.12
VERSION_SKLEARN = os.environ.get('VERSION_SKLEARN', '1.9-0')

# --- S3 ---
PREFIJO_RAW = 'raw/'                 # en el bucket de datos (canal "raw" del training job)
PREFIJO_ENTRENAMIENTO = 'training/'  # en el bucket de artefactos (model.tar.gz, output.tar.gz)
PREFIJO_SDK = 'sagemaker'            # en el bucket de artefactos: lo que el SDK necesite subir

# --- Training job ---
TIPO_INSTANCIA = os.environ.get('TIPO_INSTANCIA', 'ml.m5.large')
VOLUMEN_GB = 30
MAX_SEGUNDOS = 3600

# --- Pipelines (aws_sagemaker/pipeline.py) ---
TIPO_INSTANCIA_REGISTRO = 'ml.t3.medium'  # el paso de registro solo llama a la API de MLflow
MAX_SEGUNDOS_REGISTRO = 900
TIPO_INSTANCIA_INFERENCIA = os.environ.get('TIPO_INSTANCIA_INFERENCIA', 'ml.t3.medium')
MAX_SEGUNDOS_INFERENCIA = 1800

# Programación de la inferencia: cron de EventBridge (min hora día mes día-semana año).
# El SDK siempre programa en UTC (p. ej. 03:00 UTC = 22:00 en Bogotá, UTC-5).
CRON_INFERENCIA = os.environ.get('CRON_INFERENCIA', '0 3 * * ? *')  # todos los días 03:00 UTC


def contexto(region: str = REGION) -> dict:
    """Sesión boto3 + nombres de recursos de la cuenta actual."""
    sesion = boto3.Session(region_name=region)
    cuenta = sesion.client('sts').get_caller_identity()['Account']
    r = recursos(entorno=ENTORNO, cuenta=cuenta)
    return {
        'sesion': sesion,
        'cuenta': cuenta,
        'region': region,
        'bucket_datos': r['buckets']['datos'],
        'bucket_artefactos': r['buckets']['artefactos'],
        'uri_imagen': f"{cuenta}.dkr.ecr.{region}.amazonaws.com/{r['ecr']}:{TAG_IMAGEN}",
        'mlflow_app': r['mlflow_app'],
        'pipelines': r['pipelines'],
        'rol_scheduler': r['rol_scheduler'],
        'tags': r['tags'],
    }


def sesion_sagemaker(ctx: dict, *, pipeline: bool = False):
    """Sesión del SDK. Con pipeline=True, los .fit()/.run() devuelven pasos en vez de lanzar jobs.

    Usa el bucket de artefactos como bucket por defecto, para que el SDK no cree el suyo
    (sagemaker-<región>-<cuenta>).
    """
    from sagemaker.core.helper.session_helper import Session
    from sagemaker.core.workflow.pipeline_context import PipelineSession

    clase = PipelineSession if pipeline else Session
    return clase(
        boto_session=ctx['sesion'],
        default_bucket=ctx['bucket_artefactos'],
        default_bucket_prefix=PREFIJO_SDK,
    )


def arn_rol(ctx: dict, nombre: str) -> str:
    return ctx['sesion'].client('iam').get_role(RoleName=nombre)['Role']['Arn']


def tags_sdk(ctx: dict) -> list:
    return [{'Key': k, 'Value': v} for k, v in ctx['tags'].items()]
