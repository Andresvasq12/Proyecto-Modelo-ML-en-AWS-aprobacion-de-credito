"""Funciones auxiliares usadas por el pipeline de preprocesamiento."""
import pandas as pd

ETIQUETA_OTRA = 'OTRA'


def normalizar_texto(serie: pd.Series) -> pd.Series:
    """
    Convierte a minúsculas, elimina tildes/acentos y remueve espacios sobrantes.
    Ejemplo: '  Bogotá D.C.  ' -> 'bogota d.c.'
    """
    return (
        serie.astype(str)
        .str.normalize('NFKD')
        .str.encode('ascii', errors='ignore')
        .str.decode('utf-8')
        .str.lower()
        .str.strip()
    )


def mapear_serie(serie: pd.Series, mapa_macros: dict,
                 etiqueta_default: str = ETIQUETA_OTRA) -> pd.Series:
    """
    Normaliza el texto y lo mapea al diccionario de macros. Cualquier valor no
    presente en el diccionario (incluidas categorías nuevas) -> `etiqueta_default`.
    Las claves del diccionario deben estar normalizadas (minúsculas, sin tildes).
    """
    return normalizar_texto(serie).map(mapa_macros).fillna(etiqueta_default)


def mapear_macros_normalizado(df: pd.DataFrame, columna: str, mapa_macros: dict,
                              etiqueta_default: str = ETIQUETA_OTRA) -> pd.DataFrame:
    """Igual que `mapear_serie`, pero crea la columna `<columna>_procesada` (útil en EDA)."""
    df_out = df.copy()
    df_out[f"{columna}_procesada"] = mapear_serie(df_out[columna], mapa_macros, etiqueta_default)
    return df_out
