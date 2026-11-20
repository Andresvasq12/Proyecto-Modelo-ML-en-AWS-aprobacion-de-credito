"""
Carga de datos, creación del target y split train/test.

El preprocesamiento de features vive en `preprocessing.build_preprocessor()`
para poder guardarse junto con el modelo. Ejecutar desde la raíz del proyecto:

    uv run python -m src.data_preparation.data_prep
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .preprocessing import build_preprocessor


def cargar_datos(ruta=config.RUTA_DATOS) -> pd.DataFrame:
    return pd.read_excel(ruta)


def preparar_target(df: pd.DataFrame) -> pd.DataFrame:
    """Filtra las clases válidas y crea el target binario (1 = Aprobada)."""
    df_1 = df[df[config.TARGET_ORIGINAL].isin(config.CLASES)].copy()
    df_1[config.TARGET] = (df_1[config.TARGET_ORIGINAL] == config.CLASE_POSITIVA).astype(int)
    return df_1.drop(columns=[config.TARGET_ORIGINAL])


def dividir(df: pd.DataFrame):
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]
    return train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
    )


def cargar_split(ruta=config.RUTA_DATOS):
    """Devuelve X_train, X_test, y_train, y_test con las features CRUDAS."""
    df = preparar_target(cargar_datos(ruta))
    return dividir(df)


def guardar(X_train, X_test, y_train, y_test, carpeta=config.CARPETA_SALIDA):
    carpeta.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{config.TARGET: y_train}).to_csv(carpeta / 'train.csv', index=False)
    X_test.assign(**{config.TARGET: y_test}).to_csv(carpeta / 'test.csv', index=False)


if __name__ == '__main__':
    X_train, X_test, y_train, y_test = cargar_split()
    print(f"Cantidad de registros: {len(X_train) + len(X_test)}")
    print('Train:', X_train.shape, '| Test:', X_test.shape)
    print(pd.concat([
        y_train.value_counts(normalize=True).rename('train'),
        y_test.value_counts(normalize=True).rename('test'),
    ], axis=1))

    preprocesador = build_preprocessor()
    X_train_t = preprocesador.fit_transform(X_train)
    X_test_t = preprocesador.transform(X_test)
    print('Features tras preprocesar:', X_train_t.shape[1])

    guardar(X_train_t, X_test_t, y_train, y_test)
    print(f"Datasets guardados en {config.CARPETA_SALIDA}")
