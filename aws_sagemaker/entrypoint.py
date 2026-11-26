"""
Punto de entrada del contenedor. SageMaker lo invoca con un comando:
    train  -> entrena los modelos (src.modeling.train) y deja el mejor en /opt/ml/model
"""
import os
import sys
import traceback
from pathlib import Path

SALIDA = Path('/opt/ml/output')


def entrenar() -> None:
    # Si el job recibe MLFLOW_TRACKING_URI (el pipeline le pasa el ARN de la MLflow App),
    # los runs se registran directamente en AWS. Si no (aws_sagemaker.entrenar), MLflow
    # usa SQLite local: mlflow.db y mlruns/ quedan en /opt/ml/output/data, que SageMaker
    # sube a S3 como output.tar.gz (luego se copian con aws_sagemaker.importar_mlflow)
    datos = SALIDA / 'data'
    datos.mkdir(parents=True, exist_ok=True)
    os.chdir(datos)
    os.environ.setdefault('MLFLOW_TRACKING_URI', f'sqlite:///{datos / "mlflow.db"}')

    from src.modeling.train import main
    main()


COMANDOS = {'train': entrenar}


if __name__ == '__main__':
    comando = sys.argv[1] if len(sys.argv) > 1 else ''
    if comando not in COMANDOS:
        sys.exit(f"Comando desconocido: '{comando}'. Disponibles: {list(COMANDOS)}")
    try:
        COMANDOS[comando]()
    except Exception:
        # SageMaker muestra el contenido de /opt/ml/output/failure como FailureReason
        detalle = traceback.format_exc()
        SALIDA.mkdir(parents=True, exist_ok=True)
        (SALIDA / 'failure').write_text(detalle[-1000:], encoding='utf-8')
        print(detalle, file=sys.stderr)
        sys.exit(1)
