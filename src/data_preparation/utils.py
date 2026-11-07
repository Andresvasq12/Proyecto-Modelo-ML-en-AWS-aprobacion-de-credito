import pandas as pd
import matplotlib.pyplot as plt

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


def mapear_macros_normalizado(df: pd.DataFrame, columna: str, mapa_macros: dict,
                              etiqueta_default: str = 'otra') -> pd.DataFrame:
    """
    Normaliza el texto de la columna y lo mapea al diccionario de macros.
    Cualquier valor no presente en el diccionario (incluyendo nuevas categorías)
    se asigna a `etiqueta_default`. Las claves deben estar normalizadas
    (minúsculas y sin tildes). Crea la columna `<columna>_procesada`.
    """
    df_out = df.copy()
    col_norm = normalizar_texto(df_out[columna])
    df_out[f"{columna}_procesada"] = col_norm.map(mapa_macros).fillna(etiqueta_default)
    return df_out


def aplicar_mapeo(df: pd.DataFrame, columna: str, mapa: dict,
                  etiqueta_default: str = 'otra') -> pd.DataFrame:
    """Aplica el mapeo a una columna y devuelve una copia del DataFrame."""
    return mapear_macros_normalizado(df, columna, mapa, etiqueta_default)


def resumen_categorica(df: pd.DataFrame, columna: str) -> pd.DataFrame:
    """Cantidad y porcentaje de cada categoría (incluye nulos)."""
    counts = df[columna].value_counts(dropna=False)
    return pd.DataFrame({
        'Cantidad': counts,
        'Porcentaje (%)': (counts / counts.sum() * 100).round(2)
    })


def tasa_por_categoria(X: pd.DataFrame, y: pd.Series, columna: str) -> pd.DataFrame:
    """% de cada clase del target dentro de cada categoría (poder discriminante)."""
    tabla = pd.crosstab(X[columna], y, normalize='index')
    tabla.columns = ['%Desistida', '%Aprobada'] if list(tabla.columns) == [0, 1] else tabla.columns
    tabla['n'] = X[columna].value_counts()
    return tabla


def resumen_por_target(X: pd.DataFrame, y: pd.Series, columna: str) -> pd.DataFrame:
    """count / mean / median / std de una variable numérica por clase del target."""
    return (X[columna].groupby(y.map({1: 'Aprobada', 0: 'Desistida'}))
            .agg(['count', 'mean', 'median', 'std']).round(2))


def limites_percentiles(serie: pd.Series, p_inf: float = 0.01, p_sup: float = 0.99):
    """Límites para winsorizar (se calculan en train)."""
    return serie.quantile(p_inf), serie.quantile(p_sup)


def explorar_numerica(df: pd.DataFrame, y: pd.Series, columna: str,
                      bins: int = 30) -> tuple[pd.DataFrame, plt.Figure, pd.DataFrame]:
    """Devuelve el resumen, el histograma y el resumen por clase del target."""
    resumen = df[columna].describe().to_frame().T
    figura, eje = plt.subplots(figsize=(7, 3))
    df[columna].hist(bins=bins, edgecolor='black', color='skyblue', ax=eje)
    eje.set_title(columna)
    resumen_target = resumen_por_target(df, y, columna)
    return resumen, figura, resumen_target