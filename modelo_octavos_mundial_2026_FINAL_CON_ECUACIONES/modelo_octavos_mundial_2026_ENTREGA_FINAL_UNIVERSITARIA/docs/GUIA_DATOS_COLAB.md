# Guía de datos para ejecución en Google Colab y GitHub

## Datos de entrenamiento

El modelo utiliza como base principal de aprendizaje el archivo:

```text
data/dataset_modelo_train_ready_1993.csv
```

Este archivo contiene partidos históricos con resultados reales. A partir de esta información se entrenan los modelos de regresión de Poisson y la regresión logística multinomial complementaria.

## Datos de predicción de octavos

Para la predicción de la fase de octavos de final se utiliza el archivo:

```text
data/dataset_octavos_2026_para_predecir.csv
```

Este archivo contiene los ocho cruces de octavos. Su función no es entrenar el modelo, sino aplicar el modelo entrenado para estimar marcadores, probabilidades de resultado y candidatos a clasificar a cuartos de final.

## Diferencia entre archivos

| Archivo | Función | Uso en el flujo |
|---|---|---|
| `dataset_modelo_train_ready_1993.csv` | Entrenamiento | Obligatorio |
| `dataset_octavos_2026_para_predecir.csv` | Predicción de octavos | Obligatorio |
| `dataset_fixture_2026_para_predecir_FINAL.csv` | Referencia de grupos | Auxiliar |
| `data_modelo.csv` | Copia preparada para scripts | Auxiliar |
| `fixtures_octavos_modelo.csv` | Copia preparada de octavos | Auxiliar |

## Flujo del modelo

```text
1. Leer datos históricos de entrenamiento.
2. Preparar variables predictoras.
3. Entrenar los modelos Poisson y logístico.
4. Leer el fixture de octavos.
5. Estimar goles esperados y probabilidades.
6. Calcular la probabilidad de clasificación a cuartos.
7. Exportar resultados en la carpeta outputs/.
```

## Ejecución desde GitHub

Al clonar o descargar el repositorio completo, los archivos de datos ya se encuentran dentro de la carpeta `data/`. Por ello, la ejecución local no requiere añadir archivos adicionales.

## Ejecución en Google Colab

Para ejecutar el notebook en Colab se debe mantener la siguiente estructura mínima:

```text
MODELO_COPA_2026_OCTAVOS.ipynb
utils_modelo.py
data/dataset_modelo_train_ready_1993.csv
data/dataset_octavos_2026_para_predecir.csv
```

Si falta `dataset_modelo_train_ready_1993.csv`, no se puede entrenar el modelo. Si falta `dataset_octavos_2026_para_predecir.csv`, el modelo puede entrenarse, pero no puede generar las predicciones de octavos.
