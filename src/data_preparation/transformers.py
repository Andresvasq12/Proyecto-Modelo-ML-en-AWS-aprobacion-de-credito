"""
Transformadores compatibles con scikit-learn.

Cada uno aprende sus parámetros en `fit` (solo con train) y los aplica en
`transform`, de modo que el preprocesamiento completo puede serializarse junto
con el modelo (joblib / MLflow) y aplicarse a datos crudos nuevos.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from . import utils


class _TransformadorPandas(TransformerMixin, BaseEstimator):
    """Base: recibe un DataFrame y devuelve uno con las mismas columnas."""

    def _registrar_columnas(self, X: pd.DataFrame):
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f"{type(self).__name__} espera un pandas.DataFrame.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'feature_names_in_')
        return self.feature_names_in_.copy()

    def fit(self, X, y=None):
        self._registrar_columnas(X)
        return self


class ImputadorCategorico(_TransformadorPandas):
    """
    Imputa nulos en categóricas con valores aprendidos en train:
    - columnas con proporción de nulos > `umbral_missing` -> `etiqueta_missing`
    - columnas con pocos nulos -> moda de train
    - cualquier otro nulo (columna sin nulos en train) -> `etiqueta_missing`
    """

    def __init__(self, umbral_missing: float = 0.10, etiqueta_missing: str = 'Missing'):
        self.umbral_missing = umbral_missing
        self.etiqueta_missing = etiqueta_missing

    def fit(self, X, y=None):
        self._registrar_columnas(X)
        self.valores_imputacion_ = {}
        for col in X.columns:
            prop_na = X[col].isna().mean()
            if prop_na == 0:
                continue
            if prop_na > self.umbral_missing:
                self.valores_imputacion_[col] = self.etiqueta_missing
            else:
                self.valores_imputacion_[col] = X[col].mode()[0]
        return self

    def transform(self, X):
        check_is_fitted(self, 'valores_imputacion_')
        X = X.copy()
        X = X.fillna(value=self.valores_imputacion_)
        return X.fillna(self.etiqueta_missing)


class MapeoCategorico(_TransformadorPandas):
    """
    Normaliza el texto (minúsculas, sin tildes) y agrupa en macrocategorías
    según `mapeos` ({columna: {valor_normalizado: macro}}). Valores fuera del
    diccionario -> `etiqueta_default`. No aprende nada de los datos.
    """

    def __init__(self, mapeos: dict, etiqueta_default: str = utils.ETIQUETA_OTRA):
        self.mapeos = mapeos
        self.etiqueta_default = etiqueta_default

    def transform(self, X):
        check_is_fitted(self, 'feature_names_in_')
        X = X.copy()
        for col in X.columns:
            X[col] = utils.mapear_serie(X[col], self.mapeos[col], self.etiqueta_default)
        return X


class ImputadorRango(_TransformadorPandas):
    """
    Reemplaza nulos y valores fuera de [min_valor, max_valor] por la media de
    los valores válidos de train.
    """

    def __init__(self, min_valor: float = 18, max_valor: float = 80):
        self.min_valor = min_valor
        self.max_valor = max_valor

    def fit(self, X, y=None):
        self._registrar_columnas(X)
        self.medias_ = {}
        for col in X.columns:
            valores = pd.to_numeric(X[col], errors='coerce')
            validos = valores[valores.between(self.min_valor, self.max_valor)]
            if validos.empty:
                raise ValueError(
                    f"No hay valores entre {self.min_valor} y {self.max_valor} en '{col}'."
                )
            self.medias_[col] = float(validos.mean())
        return self

    def transform(self, X):
        check_is_fitted(self, 'medias_')
        X = X.copy()
        for col, media in self.medias_.items():
            valores = pd.to_numeric(X[col], errors='coerce').astype(float)
            invalidos = valores.isna() | ~valores.between(self.min_valor, self.max_valor)
            X[col] = valores.mask(invalidos, media)
        return X


class Binarizador(_TransformadorPandas):
    """1 si el valor es > `umbral`, 0 en otro caso. Nulos -> error."""

    def __init__(self, umbral: float = 0):
        self.umbral = umbral

    def transform(self, X):
        check_is_fitted(self, 'feature_names_in_')
        _validar_sin_nulos(X, type(self).__name__)
        return (X > self.umbral).astype(int)


class Log1p(_TransformadorPandas):
    """log(1 + x). Nulos o valores negativos -> error."""

    def transform(self, X):
        check_is_fitted(self, 'feature_names_in_')
        _validar_sin_nulos(X, type(self).__name__)
        if (X < 0).any().any():
            raise ValueError("Log1p: hay valores negativos; log1p no es válido.")
        return np.log1p(X.astype(float))


def _validar_sin_nulos(X: pd.DataFrame, nombre: str):
    nulos = X.isna().sum()
    if nulos.any():
        raise ValueError(f"{nombre}: nulos inesperados:\n{nulos[nulos > 0]}")
