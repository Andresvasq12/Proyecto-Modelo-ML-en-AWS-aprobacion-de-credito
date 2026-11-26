"""
Carga el modelo con alias `champion` desde el Model Registry y predice sobre
datos crudos de test (para comprobar que el modelo en producción funciona).

Ejecutar desde la raíz del proyecto:
    uv run --no-project python -m src.registry.predecir_champion
"""
from sklearn.metrics import roc_auc_score

from ..data_preparation.data_prep import cargar_split
from .utils import cargar_champion, uri_champion


def main():
    print(f'Cargando {uri_champion()}...')
    modelo = cargar_champion()

    _, X_test, _, y_test = cargar_split()
    pred = modelo.predict(X_test)

    # predict_proba del pipeline sklearn interno
    proba = modelo.get_raw_model().predict_proba(X_test)[:, 1]

    print(f'Predicciones en test: {len(pred)} | aprobadas predichas: {int(pred.sum())}')
    print(f'test_roc_auc = {roc_auc_score(y_test, proba):.4f}')


if __name__ == '__main__':
    main()
