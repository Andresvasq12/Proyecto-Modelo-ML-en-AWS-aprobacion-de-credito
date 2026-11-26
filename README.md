# Proyecto Modelo ML: aprobación de crédito

Modelo de clasificación que predice si una solicitud de crédito será **Aprobada** o **Desistida**.

## Arquitectura

```
┌──────────────────────────────────────────┐
│ data/raw/datos_anonimizados_publicos.xlsx│
└──────────────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────┐
│ src/data_preparation/                    │
│ target + split train/test + preprocesador│──▶ data/processed/ (train.csv, test.csv)
└──────────────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────┐
│ src/modeling/train.py                    │
│ 3 modelos + validación cruzada           │──▶ mlruns/ + mlflow.db (experimentos)
└──────────────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────┐
│ models/                                  │
│ modelo.joblib + metricas.json            │
└──────────────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────┐
│ src/registry/registrar_champion.py       │
│ Model Registry → alias "champion"        │
└──────────────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────┐
│ src/registry/predecir_champion.py        │
│ predicciones con el modelo en producción │
└──────────────────────────────────────────┘
```

## Etapas

| Etapa | Carpeta | Qué hace |
|---|---|---|
| Preparación de datos | `src/data_preparation/` | Carga el Excel, crea el target binario (1 = Aprobada), separa train/test y aplica el preprocesador (imputación, agrupación de categorías, one-hot). |
| EDA | `src/eda/` | Exploración de datos. No forma parte del pipeline de producción. |
| Modelado | `src/modeling/` | Entrena Regresión Logística, Random Forest y Gradient Boosting con validación cruzada. Registra todo en MLflow y guarda el mejor modelo en `models/`. |
| Registro | `src/registry/` | Registra el mejor run en el Model Registry y le asigna el alias `champion` solo si supera al actual. |
| Predicción | `src/registry/predecir_champion.py` | Carga el modelo `champion` y predice sobre datos crudos. |

Cada modelo guardado es un pipeline completo (datos crudos → preprocesador → modelo), así que acepta datos sin transformar.

## Configuración

- `src/config.py`: rutas y valores compartidos (target, semilla aleatoria).
- `src/data_preparation/config.py`: columnas y reglas de preprocesamiento.
- `src/modeling/config.py`: modelos a comparar, hiperparámetros y métrica de selección (`roc_auc`).
- `src/registry/config.py`: nombre del modelo registrado y alias.

## Ejecución

Desde la raíz del proyecto:

```bash
# 1. Generar los datasets procesados (opcional, para inspección)
uv run python -m src.data_preparation.data_prep

# 2. Entrenar y comparar modelos (registra runs en MLflow)
uv run --no-project python -m src.modeling.train

# 3. Asignar el alias champion al mejor modelo
uv run --no-project python -m src.registry.registrar_champion

# 4. Probar el modelo champion
uv run --no-project python -m src.registry.predecir_champion

# Ver los experimentos en el navegador
uv run --no-project mlflow ui      # http://127.0.0.1:5000
```

## Infraestructura AWS (IaC)

`infra/deploy.py` (boto3) crea o actualiza, de forma idempotente:

| Recurso | Nombre (dev) | Uso |
|---|---|---|
| Bucket S3 de datos | `aprobacion-credito-dev-data-<cuenta>` | `raw/` y `processed/` |
| Bucket S3 de artefactos | `aprobacion-credito-dev-artifacts-<cuenta>` | modelos, MLflow, salidas de pipelines |
| Repositorio ECR | `aprobacion-credito-dev` | imagen Docker para SageMaker |

```bash
uv sync --no-install-project --group infra --inexact   # instala boto3 (una vez)
uv run --no-project python infra/deploy.py --dry-run   # muestra qué se crearía
uv run --no-project python infra/deploy.py             # crea o actualiza (dev)
uv run --no-project python infra/deploy.py --env prod
```

Buckets: versionado, cifrado AES256, sin acceso público y solo HTTPS. ECR: escaneo al subir y se conservan las 10 imágenes más recientes. El script no borra recursos.

## Entrenamiento en SageMaker

La carpeta `aws_sagemaker/` ejecuta `src/modeling/train.py` en un Training Job, usando una imagen Docker propia.

```
data/raw/*.xlsx ──▶ S3 (bucket de datos, raw/)
                         │  canal "raw" → /opt/ml/input/data/raw
                         ▼
ECR (imagen) ──▶ Training Job (ml.m5.large) ── python -m src.modeling.train
                         │
                         ▼
               S3 (bucket de artefactos, training/<job>/output/)
               ├─ model.tar.gz   (modelo.joblib + metricas.json)
               └─ output.tar.gz  (mlflow.db + mlruns/ del job)
```

```bash
uv run --no-project python -m aws_sagemaker.subir_datos        # 1. Excel → S3
uv run --no-project python -m aws_sagemaker.construir_imagen   # 2. build + push a ECR (requiere Docker)
uv run --no-project python -m aws_sagemaker.entrenar           # 3. lanza el job y espera
```

Dentro del contenedor, `DATA_RAW_DIR` y `MODELS_DIR` apuntan a las rutas de SageMaker. Fuera del contenedor, `src/config.py` usa las rutas locales de siempre.

## Requisitos

- Python 3.12 o superior
- Dependencias definidas en `pyproject.toml` (gestionadas con [uv](https://docs.astral.sh/uv/))
