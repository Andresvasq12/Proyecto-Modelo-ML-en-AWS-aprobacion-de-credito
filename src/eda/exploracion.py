"""Funciones de análisis exploratorio (no forman parte del pipeline de producción)."""
import matplotlib.pyplot as plt
import pandas as pd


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
