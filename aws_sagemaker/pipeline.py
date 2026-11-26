"""
SageMaker Pipelines del proyecto, definidos con el SageMaker Python SDK v3
(sagemaker.mlops). Todos usan la imagen de ECR y registran en la MLflow App.

inferencia     (programado, por defecto todos los días 03:00 UTC)
    Predecir            Processing job: src.inference.predecir_lote carga el modelo @champion.
                        entrada  s3://<bucket-datos>/inferencia/entrada/  -> /opt/ml/processing/input
                        salida   /opt/ml/processing/output -> s3://<bucket-datos>/predicciones/

entrenamiento  (sin programación, se lanza a mano cuando hay datos nuevos)
    Entrenar            Training job; los runs van directamente a la MLflow App.
    RegistrarChampion   Processing job: src.registry.registrar_champion (solo mueve
                        @champion si el nuevo modelo supera al actual).

Requisitos: infra/deploy.py ejecutado (MLflow App, rol del scheduler, marcador de entrada)
y la imagen construida y subida con aws_sagemaker.construir_imagen.

Ejecutar desde la raíz del proyecto:
    uv run --no-project python -m aws_sagemaker.pipeline inferencia                # crea/actualiza + programa
    uv run --no-project python -m aws_sagemaker.pipeline inferencia --ejecutar     # además lo lanza ahora
    uv run --no-project python -m aws_sagemaker.pipeline inferencia --desactivar   # pausa la programación
    uv run --no-project python -m aws_sagemaker.pipeline entrenamiento --ejecutar

La hora se cambia con la variable CRON_INFERENCIA (aws_sagemaker/config.py), siempre en UTC.
"""
import argparse

from botocore.exceptions import WaiterError
from sagemaker.core.processing import Processor
from sagemaker.core.shapes import (
    ProcessingInput,
    ProcessingOutput,
    ProcessingS3Input,
    ProcessingS3Output,
)
from sagemaker.mlops.workflow.pipeline import Pipeline
from sagemaker.mlops.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.mlops.workflow.triggers import PipelineSchedule

from infra.deploy import buscar_mlflow_app

from . import config
from .entrenar import crear_trainer, entradas

PIPELINES = ('inferencia', 'entrenamiento')
DESCRIPCIONES = {
    'inferencia': 'Predice los archivos nuevos de S3 con el modelo champion',
    'entrenamiento': 'Entrena los modelos y registra el champion en MLflow',
}


def procesador(ctx: dict, *, sesion, modulo: str, variables: dict, instancia: str,
               max_segundos: int) -> Processor:
    """Processor que ejecuta `python -m <modulo>` en la imagen del proyecto."""
    return Processor(
        image_uri=ctx['uri_imagen'],
        role=config.arn_rol(ctx, config.ROL_SAGEMAKER),
        instance_count=1,
        instance_type=instancia,
        entrypoint=['python', '-m', modulo],
        volume_size_in_gb=10,
        max_runtime_in_seconds=max_segundos,
        env=variables,
        tags=config.tags_sdk(ctx),
        sagemaker_session=sesion,
    )


# --- Definiciones ---

def pasos_inferencia(ctx: dict, *, sesion, arn_mlflow: str) -> list:
    predictor = procesador(
        ctx, sesion=sesion, modulo='src.inference.predecir_lote',
        variables={'MLFLOW_TRACKING_URI': arn_mlflow, 'BUCKET_DATOS': ctx['bucket_datos']},
        instancia=config.TIPO_INSTANCIA_INFERENCIA, max_segundos=config.MAX_SEGUNDOS_INFERENCIA,
    )
    bucket = ctx['bucket_datos']
    return [ProcessingStep(
        name='Predecir',
        step_args=predictor.run(
            inputs=[ProcessingInput(
                input_name='entrada',
                s3_input=ProcessingS3Input(
                    s3_uri=f's3://{bucket}/{config.PREFIJO_ENTRADA_INFERENCIA}',
                    s3_data_type='S3Prefix',
                    local_path=config.DIR_ENTRADA_INFERENCIA,
                ),
            )],
            outputs=[ProcessingOutput(
                output_name='predicciones',
                s3_output=ProcessingS3Output(
                    s3_uri=f's3://{bucket}/{config.PREFIJO_PREDICCIONES}',
                    s3_upload_mode='EndOfJob',
                    local_path=config.DIR_SALIDA_INFERENCIA,
                ),
            )],
        ),
    )]


def pasos_entrenamiento(ctx: dict, *, sesion, arn_mlflow: str) -> list:
    variables = {'MLFLOW_TRACKING_URI': arn_mlflow}
    entrenar = TrainingStep(
        name='Entrenar',
        step_args=crear_trainer(ctx, sesion=sesion, variables=variables).train(
            input_data_config=entradas(ctx),
        ),
    )
    registrador = procesador(
        ctx, sesion=sesion, modulo='src.registry.registrar_champion', variables=variables,
        instancia=config.TIPO_INSTANCIA_REGISTRO, max_segundos=config.MAX_SEGUNDOS_REGISTRO,
    )
    registrar = ProcessingStep(
        name='RegistrarChampion', step_args=registrador.run(), depends_on=[entrenar],
    )
    return [entrenar, registrar]


PASOS = {'inferencia': pasos_inferencia, 'entrenamiento': pasos_entrenamiento}


def construir(ctx: dict, *, tipo: str, arn_mlflow: str) -> Pipeline:
    sesion = config.sesion_sagemaker(ctx, pipeline=True)
    return Pipeline(
        name=ctx['pipelines'][tipo],
        steps=PASOS[tipo](ctx, sesion=sesion, arn_mlflow=arn_mlflow),
        sagemaker_session=sesion,
    )


# --- Despliegue y ejecución ---

def programar(ctx: dict, pipeline: Pipeline, *, activo: bool = True) -> None:
    """Crea o actualiza la programación de EventBridge Scheduler que lanza la inferencia."""
    nombre = f'{pipeline.name}-diaria'
    pipeline.put_triggers(
        triggers=[PipelineSchedule(name=nombre, cron=config.CRON_INFERENCIA, enabled=activo)],
        role_arn=config.arn_rol(ctx, ctx['rol_scheduler']),
    )
    estado = 'activa' if activo else 'DESACTIVADA'
    print(f'  programación {nombre}: cron({config.CRON_INFERENCIA}) UTC, {estado}')


def ejecutar_y_esperar(pipeline: Pipeline) -> None:
    ejecucion = pipeline.start()
    print(f"\nEjecución: {ejecucion.arn}\nEsperando (puede tardar varios minutos)...")
    try:
        ejecucion.wait(delay=30, max_attempts=120)
    except WaiterError:
        pass  # el estado final se muestra abajo

    for paso in reversed(ejecucion.list_steps()):  # la API los da del más reciente al más antiguo
        detalle = f" -> {paso['FailureReason']}" if paso.get('FailureReason') else ''
        print(f"  {paso['StepName']}: {paso['StepStatus']}{detalle}")

    estado = ejecucion.describe()['PipelineExecutionStatus']
    print(f'Estado: {estado}')
    if estado != 'Succeeded':
        raise SystemExit('Falló: ver los pasos de arriba y los logs en CloudWatch.')
    print('Logs: CloudWatch /aws/sagemaker/ProcessingJobs y /aws/sagemaker/TrainingJobs')


def main(*, tipo: str, ejecutar: bool = False, desactivar: bool = False) -> None:
    ctx = config.contexto()
    app = buscar_mlflow_app(ctx['sesion'].client('sagemaker'), ctx['mlflow_app'])
    if app is None:
        raise SystemExit(f"No existe la MLflow App '{ctx['mlflow_app']}'. Ejecuta infra/deploy.py.")

    pipeline = construir(ctx, tipo=tipo, arn_mlflow=app['Arn'])
    print(f"Pipeline {pipeline.name} | imagen {ctx['uri_imagen']}")
    pipeline.upsert(
        role_arn=config.arn_rol(ctx, config.ROL_SAGEMAKER),
        description=DESCRIPCIONES[tipo],
        tags=config.tags_sdk(ctx),
    )
    print(f'  pipeline {pipeline.name}: creado/actualizado')

    if tipo == 'inferencia':
        programar(ctx, pipeline, activo=not desactivar)
        print(f"  entrada:  s3://{ctx['bucket_datos']}/{config.PREFIJO_ENTRADA_INFERENCIA}")
        print(f"  salida:   s3://{ctx['bucket_datos']}/{config.PREFIJO_PREDICCIONES}")

    if ejecutar:
        ejecutar_y_esperar(pipeline)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Crea/actualiza un pipeline de SageMaker.')
    parser.add_argument('tipo', choices=PIPELINES)
    parser.add_argument('--ejecutar', action='store_true', help='Lanzarlo ahora y esperar.')
    parser.add_argument('--desactivar', action='store_true',
                        help='Pausar la programación (solo inferencia).')
    args = parser.parse_args()
    if args.desactivar and args.tipo != 'inferencia':
        parser.error('--desactivar solo aplica al pipeline de inferencia')
    main(tipo=args.tipo, ejecutar=args.ejecutar, desactivar=args.desactivar)
