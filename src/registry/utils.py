"""Funciones auxiliares para registrar y cargar modelos del Model Registry."""
import mlflow
from mlflow import MlflowClient
from mlflow.entities import Run
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

from . import config


def buscar_mejor_run(*, client: MlflowClient) -> Run:
    """Run terminado con mayor METRICA_SELECCION (si hay empate, el más reciente)."""
    experimento = client.get_experiment_by_name(config.EXPERIMENTO)
    if experimento is None:
        raise ValueError(f"No existe el experimento '{config.EXPERIMENTO}'. Entrena primero.")

    runs = client.search_runs(
        experiment_ids=[experimento.experiment_id],
        filter_string=f"attributes.status = 'FINISHED' and metrics.{config.METRICA_SELECCION} > 0",
        order_by=[f'metrics.{config.METRICA_SELECCION} DESC', 'attributes.start_time DESC'],
        max_results=1,
    )
    if not runs:
        raise ValueError(f"No hay runs con la métrica '{config.METRICA_SELECCION}'.")
    return runs[0]


def obtener_champion(*, client: MlflowClient) -> ModelVersion | None:
    """Versión que tiene el alias champion, o None si todavía no hay."""
    try:
        return client.get_model_version_by_alias(
            config.NOMBRE_MODELO_REGISTRADO, config.ALIAS_CHAMPION
        )
    except MlflowException:
        return None


def metrica_de_run(*, client: MlflowClient, run_id: str) -> float:
    return client.get_run(run_id).data.metrics[config.METRICA_SELECCION]


def buscar_version_de_run(*, client: MlflowClient, run_id: str) -> ModelVersion | None:
    """Versión ya registrada para ese run (evita registrar el mismo modelo dos veces)."""
    versiones = client.search_model_versions(
        f"name = '{config.NOMBRE_MODELO_REGISTRADO}' and run_id = '{run_id}'"
    )
    return versiones[0] if versiones else None


def uri_modelo_de_run(*, run: Run) -> str:
    """URI del modelo logueado por el run (en MLflow 3 los modelos son LoggedModels)."""
    modelos = mlflow.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run.info.run_id}' and name = '{config.ARTEFACTO_MODELO}'",
        output_format='list',
    )
    if not modelos:
        raise ValueError(f"El run {run.info.run_id} no tiene un modelo '{config.ARTEFACTO_MODELO}'.")
    return f'models:/{modelos[0].model_id}'


def registrar_version(*, client: MlflowClient, run: Run) -> ModelVersion:
    """Registra el modelo del run (o reutiliza la versión existente) y lo etiqueta."""
    version = buscar_version_de_run(client=client, run_id=run.info.run_id)
    if version is None:
        version = mlflow.register_model(
            uri_modelo_de_run(run=run), config.NOMBRE_MODELO_REGISTRADO
        )
    client.set_model_version_tag(
        config.NOMBRE_MODELO_REGISTRADO, version.version,
        'model_name', run.data.params.get('model_name', 'desconocido'),
    )
    client.set_model_version_tag(
        config.NOMBRE_MODELO_REGISTRADO, version.version,
        config.METRICA_SELECCION, f'{run.data.metrics[config.METRICA_SELECCION]:.4f}',
    )
    return version


def asignar_champion(*, client: MlflowClient, version: str) -> None:
    client.set_registered_model_alias(
        config.NOMBRE_MODELO_REGISTRADO, config.ALIAS_CHAMPION, version
    )


def uri_champion() -> str:
    return f'models:/{config.NOMBRE_MODELO_REGISTRADO}@{config.ALIAS_CHAMPION}'


def cargar_champion():
    """Carga el modelo champion como pyfunc (acepta datos crudos)."""
    return mlflow.pyfunc.load_model(uri_champion())
