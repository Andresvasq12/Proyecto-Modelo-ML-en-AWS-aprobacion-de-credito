"""
Registra el mejor run del experimento en el Model Registry y le asigna el alias
`champion`, solo si supera al champion actual (o si se usa --forzar).

Ejecutar desde la raíz del proyecto:
    uv run --no-project python -m src.registry.registrar_champion
    uv run --no-project python -m src.registry.registrar_champion --forzar
"""
import argparse

from mlflow import MlflowClient

from . import config
from .utils import (
    asignar_champion,
    buscar_mejor_run,
    metrica_de_run,
    obtener_champion,
    registrar_version,
)


def main(forzar: bool = False):
    client = MlflowClient()
    metrica = config.METRICA_SELECCION

    mejor_run = buscar_mejor_run(client=client)
    nombre_modelo = mejor_run.data.params.get('model_name', '?')
    valor_mejor = mejor_run.data.metrics[metrica]
    print(f'Mejor run: {mejor_run.info.run_id} ({nombre_modelo}) | {metrica} = {valor_mejor:.4f}')

    champion = obtener_champion(client=client)
    if champion is not None:
        valor_champion = metrica_de_run(client=client, run_id=champion.run_id)
        print(f'Champion actual: versión {champion.version} | {metrica} = {valor_champion:.4f}')

        if champion.run_id == mejor_run.info.run_id:
            print('El mejor run ya es el champion. Nada que hacer.')
            return
        if valor_mejor <= valor_champion and not forzar:
            print('El nuevo modelo no supera al champion. No se cambia el alias '
                  '(usar --forzar para reemplazarlo igualmente).')
            return
    else:
        print('Todavía no hay champion.')

    version = registrar_version(client=client, run=mejor_run)
    asignar_champion(client=client, version=version.version)
    print(f"'{config.NOMBRE_MODELO_REGISTRADO}' versión {version.version} -> @{config.ALIAS_CHAMPION}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forzar', action='store_true',
                        help='Asignar champion aunque no supere al actual.')
    main(forzar=parser.parse_args().forzar)
