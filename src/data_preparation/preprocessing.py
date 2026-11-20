"""Construcción del preprocesador completo (datos crudos -> matriz de features)."""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import config, diccionarios_mapeos
from .transformers import (
    Binarizador,
    ImputadorCategorico,
    ImputadorRango,
    Log1p,
    MapeoCategorico,
)


def build_preprocessor() -> ColumnTransformer:
    """
    Devuelve un ColumnTransformer sin ajustar. Las columnas que no aparecen en
    `config` (p. ej. ID_Transaccion, Fecha_Registro) se descartan.

    Uso:
        pre = build_preprocessor()
        X_train_t = pre.fit_transform(X_train)   # aprende solo con train
        X_test_t = pre.transform(X_test)
    """
    categoricas = Pipeline([
        ('imputar', ImputadorCategorico(umbral_missing=config.UMBRAL_MISSING)),
        ('mapear', MapeoCategorico(mapeos=diccionarios_mapeos.MAPEOS_CATEGORICOS)),
        ('onehot', OneHotEncoder(
            drop='first',
            handle_unknown='ignore',   # categoría nueva en producción -> todo 0
            sparse_output=False,
            dtype=int,
        )),
    ])

    preprocesador = ColumnTransformer(
        transformers=[
            ('edad', ImputadorRango(config.EDAD_MIN, config.EDAD_MAX), [config.VARIABLE_EDAD]),
            ('binarias', Binarizador(), config.VARIABLES_BINARIZAR),
            ('log', Log1p(), config.VARIABLES_LOG),
            ('numericas', 'passthrough', config.VARIABLES_NUMERICAS_PASSTHROUGH),
            ('categoricas', categoricas, config.VARIABLES_CATEGORICAS),
        ],
        remainder='drop',
        verbose_feature_names_out=False,
    )
    return preprocesador.set_output(transform='pandas')
