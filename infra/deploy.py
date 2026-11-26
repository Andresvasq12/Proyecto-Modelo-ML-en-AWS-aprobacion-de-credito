"""
Infraestructura base en AWS con boto3: bucket de datos, bucket de artefactos,
repositorio ECR para la imagen de SageMaker, MLflow App y el rol con el que
EventBridge Scheduler lanza el pipeline de inferencia (los pipelines: aws_sagemaker/pipeline.py).

El script es idempotente: crea lo que falta y vuelve a aplicar la configuración
declarada abajo sobre lo que ya existe, así que se puede ejecutar varias veces.

Requiere boto3 (grupo `infra` de pyproject.toml):
    uv sync --no-install-project --group infra --inexact

Ejecutar desde la raíz del proyecto:
    uv run --no-project python infra/deploy.py               # dev
    uv run --no-project python infra/deploy.py --env prod
    uv run --no-project python infra/deploy.py --dry-run     # solo muestra el plan
"""
import argparse
import json

import boto3
from botocore.exceptions import ClientError

PROYECTO = 'aprobacion-credito'
REGION = 'us-east-1'

# Rol que asumen SageMaker (training jobs) y la MLflow App para acceder a S3
ROL_SAGEMAKER = 'AmazonSageMaker-ExecutionRole-20260825T224676'
# Carpeta del bucket de artefactos donde la MLflow App guarda modelos, gráficos, etc.
PREFIJO_MLFLOW = 'mlflow/'
# Marcador en el bucket de datos: la entrada S3 de un processing job no puede estar
# vacía, así la inferencia diaria no falla cuando no hay archivos nuevos
# (mismos valores que src/inference/config.py: PREFIJO_ENTRADA + MARCADOR_ENTRADA)
MARCADOR_INFERENCIA = 'inferencia/entrada/.keep'

# Días antes de borrar versiones antiguas de objetos S3
DIAS_VERSIONES_S3 = 30
# Imágenes ECR: cuántas conservar y cuándo borrar las que no tienen tag
IMAGENES_ECR_A_CONSERVAR = 10
DIAS_IMAGENES_SIN_TAG = 7


# --- Definición de recursos ---

def recursos(*, entorno: str, cuenta: str) -> dict:
    """Nombres de los recursos (los buckets incluyen la cuenta para ser únicos en S3)."""
    prefijo = f'{PROYECTO}-{entorno}'
    return {
        'buckets': {
            'datos': f'{prefijo}-data-{cuenta}',            # raw/ y processed/
            'artefactos': f'{prefijo}-artifacts-{cuenta}',  # modelos, MLflow, pipelines
        },
        'ecr': prefijo,
        'mlflow_app': prefijo,  # MLflow serverless de SageMaker
        'pipelines': {  # SageMaker Pipelines (aws_sagemaker/pipeline.py)
            'entrenamiento': f'{prefijo}-entrenamiento',  # entrenar + registrar champion (manual)
            'inferencia': f'{prefijo}-inferencia',        # predicción por lotes (programada)
        },
        'rol_scheduler': f'{prefijo}-scheduler',  # EventBridge Scheduler lo usa para la inferencia
        'tags': {'Project': PROYECTO, 'Environment': entorno},
    }


def arn_pipeline(*, region: str, cuenta: str, nombre: str) -> str:
    return f'arn:aws:sagemaker:{region}:{cuenta}:pipeline/{nombre.lower()}'


def politica_solo_https(bucket: str) -> dict:
    """DDefine las políticas para que el bucket solo acepte conexiones HTTPS (no HTTP)."""
    return {
        'Version': '2012-10-17',
        'Statement': [{
            'Sid': 'DenyInsecureTransport',
            'Effect': 'Deny',
            'Principal': '*',
            'Action': 's3:*',
            'Resource': [f'arn:aws:s3:::{bucket}', f'arn:aws:s3:::{bucket}/*'],
            'Condition': {'Bool': {'aws:SecureTransport': 'false'}},
        }],
    }


def reglas_ciclo_vida_s3() -> list:
    """Borrado de copias de versión antiguas y subidas incompletas de objetos S3."""
    return [
        {
            'ID': 'expirar-versiones-antiguas',
            'Status': 'Enabled',
            'Filter': {},
            'NoncurrentVersionExpiration': {'NoncurrentDays': DIAS_VERSIONES_S3},
        },
        {
            'ID': 'abortar-subidas-incompletas',
            'Status': 'Enabled',
            'Filter': {},
            'AbortIncompleteMultipartUpload': {'DaysAfterInitiation': 7},
        },
    ]


def politica_ciclo_vida_ecr() -> dict:
    """Politica de ciclo de vida para el repositorio ECR: borrar imágenes sin tag después de X días y conservar solo las N más recientes."""
    return {'rules': [
        {
            'rulePriority': 1,
            'description': f'Borrar imagenes sin tag despues de {DIAS_IMAGENES_SIN_TAG} dias',
            'selection': {
                'tagStatus': 'untagged',
                'countType': 'sinceImagePushed',
                'countUnit': 'days',
                'countNumber': DIAS_IMAGENES_SIN_TAG,
            },
            'action': {'type': 'expire'},
        },
        {
            'rulePriority': 2,
            'description': f'Conservar solo las {IMAGENES_ECR_A_CONSERVAR} imagenes mas recientes',
            'selection': {
                'tagStatus': 'any',
                'countType': 'imageCountMoreThan',
                'countNumber': IMAGENES_ECR_A_CONSERVAR,
            },
            'action': {'type': 'expire'},
        },
    ]}


# --- S3 ---

def bucket_existe(s3, nombre: str) -> bool:
    try:
        s3.head_bucket(Bucket=nombre)
        return True
    except ClientError as e:
        if e.response['Error']['Code'] in ('404', 'NoSuchBucket'):
            return False
        raise  # 403: existe pero es de otra cuenta, o faltan permisos


def asegurar_bucket(s3, *, nombre: str, tags: dict, region: str) -> None:
    if bucket_existe(s3, nombre):
        print(f'  bucket {nombre}: ya existe, aplicando configuración')
    else:
        params = {'Bucket': nombre, 'ObjectOwnership': 'BucketOwnerEnforced'}
        if region != 'us-east-1':  # us-east-1 no acepta LocationConstraint
            params['CreateBucketConfiguration'] = {'LocationConstraint': region}
        s3.create_bucket(**params)
        s3.get_waiter('bucket_exists').wait(Bucket=nombre)
        print(f'  bucket {nombre}: creado')

    s3.put_public_access_block(Bucket=nombre, PublicAccessBlockConfiguration={
        'BlockPublicAcls': True,
        'IgnorePublicAcls': True,
        'BlockPublicPolicy': True,
        'RestrictPublicBuckets': True,
    })
    s3.put_bucket_ownership_controls(Bucket=nombre, OwnershipControls={
        'Rules': [{'ObjectOwnership': 'BucketOwnerEnforced'}],
    })
    s3.put_bucket_encryption(Bucket=nombre, ServerSideEncryptionConfiguration={
        'Rules': [{'ApplyServerSideEncryptionByDefault': {'SSEAlgorithm': 'AES256'}}],
    })
    s3.put_bucket_versioning(Bucket=nombre, VersioningConfiguration={'Status': 'Enabled'})
    s3.put_bucket_lifecycle_configuration(
        Bucket=nombre, LifecycleConfiguration={'Rules': reglas_ciclo_vida_s3()}
    )
    s3.put_bucket_policy(Bucket=nombre, Policy=json.dumps(politica_solo_https(nombre)))
    s3.put_bucket_tagging(Bucket=nombre, Tagging={
        'TagSet': [{'Key': k, 'Value': v} for k, v in tags.items()],
    })


# --- ECR ---

def asegurar_repositorio(ecr, *, nombre: str, tags: dict) -> str:
    try:
        repo = ecr.create_repository(
            repositoryName=nombre,
            imageTagMutability='MUTABLE',
            imageScanningConfiguration={'scanOnPush': True},
            encryptionConfiguration={'encryptionType': 'AES256'},
            tags=[{'Key': k, 'Value': v} for k, v in tags.items()],
        )['repository']
        print(f'  ecr {nombre}: creado')
    except ecr.exceptions.RepositoryAlreadyExistsException:
        repo = ecr.describe_repositories(repositoryNames=[nombre])['repositories'][0]
        print(f'  ecr {nombre}: ya existe, aplicando configuración')
        ecr.put_image_tag_mutability(repositoryName=nombre, imageTagMutability='MUTABLE')
        ecr.put_image_scanning_configuration(
            repositoryName=nombre, imageScanningConfiguration={'scanOnPush': True}
        )
        ecr.tag_resource(
            resourceArn=repo['repositoryArn'],
            tags=[{'Key': k, 'Value': v} for k, v in tags.items()],
        )

    ecr.put_lifecycle_policy(
        repositoryName=nombre, lifecyclePolicyText=json.dumps(politica_ciclo_vida_ecr())
    )
    return repo['repositoryUri']


# --- MLflow (serverless) ---

def buscar_mlflow_app(sm, nombre: str) -> dict | None:
    for pagina in sm.get_paginator('list_mlflow_apps').paginate():
        for app in pagina['Summaries']:
            if app.get('Name') == nombre:
                return app
    return None


def asegurar_mlflow_app(sm, iam, *, nombre: str, bucket: str, tags: dict) -> str:
    """Crea la MLflow App si no existe y devuelve su ARN (usado como MLFLOW_TRACKING_URI)."""
    app = buscar_mlflow_app(sm, nombre)
    if app:
        print(f'  mlflow {nombre}: ya existe ({app.get("Status")})')
        return app['Arn']

    rol_arn = iam.get_role(RoleName=ROL_SAGEMAKER)['Role']['Arn']
    arn = sm.create_mlflow_app(
        Name=nombre,
        ArtifactStoreUri=f's3://{bucket}/{PREFIJO_MLFLOW}',
        RoleArn=rol_arn,
        Tags=[{'Key': k, 'Value': v} for k, v in tags.items()],
    )['Arn']
    print(f'  mlflow {nombre}: creado')
    return arn


# --- IAM: rol de EventBridge Scheduler ---

def asegurar_rol_scheduler(iam, *, nombre: str, cuenta: str, pipeline_arn: str, tags: dict) -> str:
    """Rol que asume EventBridge Scheduler; solo puede iniciar ejecuciones de este pipeline."""
    confianza = {
        'Version': '2012-10-17',
        'Statement': [{
            'Effect': 'Allow',
            'Principal': {'Service': 'scheduler.amazonaws.com'},
            'Action': 'sts:AssumeRole',
            'Condition': {'StringEquals': {'aws:SourceAccount': cuenta}},
        }],
    }
    permisos = {
        'Version': '2012-10-17',
        'Statement': [{
            'Effect': 'Allow',
            'Action': 'sagemaker:StartPipelineExecution',
            'Resource': pipeline_arn,
        }],
    }
    try:
        rol = iam.create_role(
            RoleName=nombre,
            AssumeRolePolicyDocument=json.dumps(confianza),
            Description='EventBridge Scheduler -> SageMaker Pipeline',
            Tags=[{'Key': k, 'Value': v} for k, v in tags.items()],
        )['Role']
        print(f'  rol {nombre}: creado')
    except iam.exceptions.EntityAlreadyExistsException:
        rol = iam.get_role(RoleName=nombre)['Role']
        print(f'  rol {nombre}: ya existe, aplicando configuración')
        iam.update_assume_role_policy(RoleName=nombre, PolicyDocument=json.dumps(confianza))
        iam.tag_role(RoleName=nombre, Tags=[{'Key': k, 'Value': v} for k, v in tags.items()])

    iam.put_role_policy(
        RoleName=nombre, PolicyName='iniciar-pipeline', PolicyDocument=json.dumps(permisos)
    )
    return rol['Arn']


# --- Main ---

def main(*, entorno: str, region: str, dry_run: bool) -> None:
    sesion = boto3.Session(region_name=region)
    cuenta = sesion.client('sts').get_caller_identity()['Account']
    r = recursos(entorno=entorno, cuenta=cuenta)
    s3, ecr, sm = sesion.client('s3'), sesion.client('ecr'), sesion.client('sagemaker')

    print(f'Cuenta {cuenta} | región {region} | entorno {entorno}')
    if dry_run:
        for nombre in r['buckets'].values():
            estado = 'existe' if bucket_existe(s3, nombre) else 'se creará'
            print(f'  bucket {nombre}: {estado}')
        try:
            ecr.describe_repositories(repositoryNames=[r['ecr']])
            print(f"  ecr {r['ecr']}: existe")
        except ecr.exceptions.RepositoryNotFoundException:
            print(f"  ecr {r['ecr']}: se creará")
        estado = 'existe' if buscar_mlflow_app(sm, r['mlflow_app']) else 'se creará'
        print(f"  mlflow {r['mlflow_app']}: {estado}")
        try:
            sesion.client('iam').get_role(RoleName=r['rol_scheduler'])
            print(f"  rol {r['rol_scheduler']}: existe")
        except ClientError:
            print(f"  rol {r['rol_scheduler']}: se creará")
        return

    for nombre in r['buckets'].values():
        asegurar_bucket(s3, nombre=nombre, tags=r['tags'], region=region)
    s3.put_object(Bucket=r['buckets']['datos'], Key=MARCADOR_INFERENCIA, Body=b'')
    print(f"  marcador s3://{r['buckets']['datos']}/{MARCADOR_INFERENCIA}: ok")
    uri = asegurar_repositorio(ecr, nombre=r['ecr'], tags=r['tags'])
    arn_mlflow = asegurar_mlflow_app(
        sm, sesion.client('iam'),
        nombre=r['mlflow_app'], bucket=r['buckets']['artefactos'], tags=r['tags'],
    )
    arn_rol_scheduler = asegurar_rol_scheduler(
        sesion.client('iam'), nombre=r['rol_scheduler'], cuenta=cuenta,
        pipeline_arn=arn_pipeline(region=region, cuenta=cuenta, nombre=r['pipelines']['inferencia']),
        tags=r['tags'],
    )

    print('\nRecursos:')
    print(f"  DATA_BUCKET={r['buckets']['datos']}")
    print(f"  ARTIFACTS_BUCKET={r['buckets']['artefactos']}")
    print(f'  ECR_URI={uri}')
    print(f'  MLFLOW_TRACKING_URI={arn_mlflow}')
    print(f'  SCHEDULER_ROLE_ARN={arn_rol_scheduler}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Crea/actualiza la infraestructura base en AWS.')
    parser.add_argument('--env', default='dev', choices=['dev', 'prod'])
    parser.add_argument('--region', default=REGION)
    parser.add_argument('--dry-run', action='store_true', help='Solo muestra qué se crearía.')
    args = parser.parse_args()
    main(entorno=args.env, region=args.region, dry_run=args.dry_run)
