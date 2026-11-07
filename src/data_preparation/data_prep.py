import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import config
import utils
import diccionarios_mapeos


# Cargar datos
df = pd.read_excel(config.RUTA_DATOS)

# Filtrar registros con clases válidas y crear columna target binaria
df_1 = df[df[config.TARGET_ORIGINAL].isin(config.CLASES)].copy()
df_1[config.TARGET] = (df_1[config.TARGET_ORIGINAL] == config.CLASE_POSITIVA).astype(int)
df_1 = df_1.drop(columns=[config.TARGET_ORIGINAL])

print(f"Cantidad de registros: {len(df_1)}")


#Separar en train y test
X = df_1.drop(columns=[config.TARGET])
y = df_1[config.TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y
)

print('Train:', X_train.shape, '| Test:', X_test.shape)
pd.concat([y_train.value_counts(normalize=True).rename('train'),
           y_test.value_counts(normalize=True).rename('test')], axis=1)

#Variables categoricas

cols_cat = config.VARIABLES_CATEGORICAS
cat_vars_with_na = [v for v in cols_cat if X_train[v].isnull().sum() > 0]
with_string_missing = [v for v in cat_vars_with_na if X_train[v].isnull().mean() > config.UMBRAL_MISSING]
with_frequent_category = [v for v in cat_vars_with_na if X_train[v].isnull().mean() <= config.UMBRAL_MISSING]

# > 10% -> 'Missing'
X_train[with_string_missing] = X_train[with_string_missing].fillna('Missing')
X_test[with_string_missing] = X_test[with_string_missing].fillna('Missing')

# < 10% -> moda calculada en train
modas = {v: X_train[v].mode()[0] for v in with_frequent_category}
X_train = X_train.fillna(value=modas)
X_test = X_test.fillna(value=modas)

print('Missing  :', with_string_missing)
print('Moda     :', modas)
print('Nulos categóricos restantes -> train:', X_train[cols_cat].isnull().sum().sum(),
      '| test:', X_test[cols_cat].isnull().sum().sum())

#renombrar etiquetas de variables categoricas
X_train = utils.aplicar_mapeo(
    X_train, 'Grado_Academico', diccionarios_mapeos.mapa_grado
)
X_test = utils.aplicar_mapeo(
    X_test, 'Grado_Academico', diccionarios_mapeos.mapa_grado
)

