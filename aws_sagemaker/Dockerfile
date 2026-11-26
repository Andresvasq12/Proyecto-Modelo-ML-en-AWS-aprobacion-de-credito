# Imagen para SageMaker (processing, training y, más adelante, inferencia).
# Se construye desde la raíz del proyecto:
#   docker build -f aws_sagemaker/Dockerfile -t aprobacion-credito .
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /bin/uv

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /opt/ml/code

# Dependencias primero (capa cacheada mientras no cambie uv.lock).
# El grupo `aws` trae sagemaker-mlflow: necesario para que MLflow acepte el ARN de
# la MLflow App como MLFLOW_TRACKING_URI (lo usan los pipelines de aws_sagemaker/pipeline.py)
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-install-project --no-dev --group aws

COPY src/ src/
COPY aws_sagemaker/entrypoint.py aws_sagemaker/entrypoint.py

# Rutas de SageMaker: el canal "raw" se monta en /opt/ml/input/data/raw y todo
# lo que se escriba en /opt/ml/model se sube a S3 como model.tar.gz
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/opt/ml/code \
    DATA_RAW_DIR=/opt/ml/input/data/raw \
    MODELS_DIR=/opt/ml/model \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    GIT_PYTHON_REFRESH=quiet

# SageMaker ejecuta el contenedor como `docker run <imagen> train`
ENTRYPOINT ["python", "/opt/ml/code/aws_sagemaker/entrypoint.py"]
