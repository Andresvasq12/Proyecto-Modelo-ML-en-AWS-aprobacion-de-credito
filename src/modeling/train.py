"""
Entrena y compara 3 modelos sobre los datos reales, registrando todo en MLflow.

Cada modelo es un Pipeline completo:  datos crudos -> preprocesador -> modelo,
así el modelo guardado en MLflow acepta directamente datos crudos nuevos.

Ejecutar desde la raíz del proyecto:
    uv run --no-project python -m src.modeling.train

Ver resultados:
    uv run --no-project mlflow ui      ->  http://127.0.0.1:5000
"""
import mlflow

from ..data_preparation import config as config_prep
from ..data_preparation.data_prep import cargar_split
from . import config
from .utils import (
    calcular_metricas,
    crear_pipeline,
    graficos_evaluacion,
    guardar_mejor_modelo,
    predecir,
    registrar_figura,
    registrar_modelo,
    registrar_parametros,
    tabla_comparativa,
    validacion_cruzada,
)


def entrenar_modelo(nombre, X_train, X_test, y_train, y_test) -> dict:
    """Entrena un modelo dentro de un run de MLflow y devuelve run_id, pipeline y métricas."""
    params = config.MODELOS[nombre]['params']
    with mlflow.start_run(run_name=nombre) as run:
        pipeline = crear_pipeline(nombre=nombre)
        metricas_cv = validacion_cruzada(pipeline=pipeline, X=X_train, y=y_train)

        # Ajuste final con todo train y evaluación en train y test
        pipeline.fit(X_train, y_train)
        pred_train, proba_train = predecir(pipeline=pipeline, X=X_train)
        pred_test, proba_test = predecir(pipeline=pipeline, X=X_test)

        metricas = {
            **metricas_cv,
            **calcular_metricas(y_true=y_train, y_pred=pred_train, y_proba=proba_train, prefijo='train'),
            **calcular_metricas(y_true=y_test, y_pred=pred_test, y_proba=proba_test, prefijo='test'),
        }

        registrar_parametros(nombre=nombre, params=params, extra={
            'cv_folds': config.CV_FOLDS,
            'test_size': config_prep.TEST_SIZE,
            'n_train': len(X_train),
            'n_test': len(X_test),
            'n_features': len(pipeline.named_steps['preprocesador'].get_feature_names_out()),
        })
        mlflow.log_metrics(metricas)
        registrar_figura(
            fig=graficos_evaluacion(y_true=y_test, y_pred=pred_test, y_proba=proba_test, nombre=nombre),
            nombre_archivo='evaluacion_test.png',
        )
        registrar_modelo(pipeline=pipeline, X_ejemplo=X_train, y_ejemplo=pred_train)

        return {'run_id': run.info.run_id, 'pipeline': pipeline, 'metricas': metricas}


def main():
    print('Cargando datos...')
    X_train, X_test, y_train, y_test = cargar_split()
    print(f'Train: {X_train.shape} | Test: {X_test.shape}')

    mlflow.set_experiment(config.EXPERIMENTO)

    resultados = {}
    for nombre in config.MODELOS:
        print(f'Entrenando {nombre}...')
        resultados[nombre] = entrenar_modelo(nombre, X_train, X_test, y_train, y_test)

    tabla = tabla_comparativa(resultados=resultados)
    print('\n' + tabla[config.COLUMNAS_COMPARACION].round(4).to_string())

    mejor = tabla.index[0]
    guardar_mejor_modelo(nombre=mejor, resultado=resultados[mejor])
    columna = f'test_{config.METRICA}'
    print(f'\nMejor modelo: {mejor} ({columna} = {tabla.loc[mejor, columna]:.4f})')
    print(f'Guardado en {config.RUTA_MODELO}')


if __name__ == '__main__':
    main()
