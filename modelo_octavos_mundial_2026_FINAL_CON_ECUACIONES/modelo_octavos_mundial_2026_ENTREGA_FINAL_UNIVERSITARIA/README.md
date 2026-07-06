# Modelo predictivo para octavos de final del Mundial FIFA 2026

Este repositorio presenta un modelo predictivo aplicado a los partidos de octavos de final del Mundial FIFA 2026. El propósito del proyecto es estimar marcadores probables, probabilidades de resultado en tiempo reglamentario y selecciones candidatas a clasificar a cuartos de final.

## Objetivo del proyecto

Construir un modelo que permita estimar, para cada partido de octavos de final:

- marcador probable,
- probabilidad de victoria del equipo local o equipo A,
- probabilidad de empate en los 90 minutos,
- probabilidad de victoria del equipo visitante o equipo B,
- probabilidad estimada de clasificación a cuartos de final,
- selección candidata a avanzar a la siguiente ronda.

## Enfoque metodológico

El modelo principal utiliza regresión de Poisson para estimar los goles esperados de cada equipo. Esta metodología es adecuada porque los goles son variables de conteo.

Los parámetros principales son:

- `lambda_home`: goles esperados del equipo local o equipo A.
- `lambda_away`: goles esperados del equipo visitante o equipo B.

A partir de esos valores se aplica simulación Monte Carlo, generando múltiples escenarios posibles para cada partido. Con las simulaciones se calculan las probabilidades de victoria, empate y derrota en tiempo reglamentario.

Como los octavos de final son partidos de eliminación directa, el empate en 90 minutos no representa un resultado final. Para estimar la clasificación a cuartos de final, se aplica la siguiente regla:

```text
Probabilidad de clasificar = Probabilidad de ganar en 90 minutos + Probabilidad de empate / 2
```

Esta regla considera que, en caso de empate al finalizar el tiempo reglamentario, la clasificación se define posteriormente mediante tiempo suplementario o tanda de penales.

## Modelos utilizados

- Regresión de Poisson para estimar los goles del equipo local.
- Regresión de Poisson para estimar los goles del equipo visitante.
- Regresión logística multinomial como modelo complementario de clasificación del resultado.
- Simulación Monte Carlo para estimar probabilidades de marcador, resultado y clasificación.

## Estructura del repositorio

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── 01_construir_data_modelo.py
├── 02_entrenar_predecir_modelos.py
├── 08_predecir_cuartos.py
├── 09_actualizar_fixtures_modelo_eliminatorias.py
├── 10_ver_metricas_modelos.py
├── utils_modelo.py
├── MODELO_COPA_2026_OCTAVOS.ipynb
├── presentacion_modelo_mundial_2026.tex
├── data/
│   ├── dataset_modelo_train_ready_1993.csv
│   ├── dataset_fixture_2026_para_predecir_FINAL.csv
│   ├── dataset_octavos_2026_para_predecir.csv
│   ├── data_modelo.csv
│   └── fixtures_octavos_modelo.csv
├── outputs/
│   ├── competencia_modelos.csv
│   ├── resumen_metricas_modelos.csv
│   ├── mejor_modelo.txt
│   ├── prediccion_octavos_a_cuartos.csv
│   ├── predicciones_octavos_mundial_2026.csv
│   ├── top10_marcadores_octavos.csv
│   ├── clasificados_cuartos.csv
│   ├── clasificados_cuartos_mundial_2026.csv
│   ├── panel_octavos_marcadores.png
│   └── panel_metricas_modelos.png
├── models/
│   ├── poisson_home.joblib
│   ├── poisson_away.joblib
│   └── logistico_resultado.joblib
├── notebooks/
│   └── MODELO_COPA_2026_OCTAVOS.ipynb
└── docs/
    ├── INSTRUCCIONES_EJECUCION.txt
    ├── ESTRUCTURA_VARIABLES_MODELO.md
    ├── FUENTES_DATOS.md
    ├── GUIA_DATOS_COLAB.md
    ├── GUIA_SUBIDA_GITHUB.md
    └── enlace_repositorio.txt
```

## Datos utilizados

El proyecto trabaja con dos tipos de archivos: datos históricos para entrenamiento y datos de octavos para predicción.

### 1. Datos de entrenamiento

Archivo principal:

```text
data/dataset_modelo_train_ready_1993.csv
```

Este archivo contiene partidos históricos y resultados reales. Se utiliza para entrenar los modelos, es decir, para que el algoritmo aprenda la relación entre las variables futbolísticas y los goles/resultados.

Variables incluidas:

- equipos local y visitante,
- fecha del partido,
- goles reales de ambos equipos,
- resultado real,
- ranking Elo,
- ranking FIFA,
- puntos FIFA,
- forma reciente,
- goles recientes a favor y en contra,
- tasa reciente de victorias,
- condición de campo neutral,
- importancia del torneo.

Este archivo es obligatorio para entrenar el modelo.

### 2. Datos para predicción de octavos

Archivo principal:

```text
data/dataset_octavos_2026_para_predecir.csv
```

Este archivo contiene únicamente los ocho partidos de octavos de final del Mundial 2026. No se utiliza para entrenar el modelo, sino para aplicar el modelo ya entrenado y generar las predicciones.

Con este archivo se obtienen:

- marcador estimado,
- probabilidad de victoria del equipo local,
- probabilidad de empate en 90 minutos,
- probabilidad de victoria del equipo visitante,
- probabilidad de clasificación de cada equipo,
- candidato a avanzar a cuartos de final.

### 3. Archivo de referencia

```text
data/dataset_fixture_2026_para_predecir_FINAL.csv
```

Este archivo corresponde al fixture de fase de grupos usado como referencia inicial del proyecto. Se conserva por trazabilidad, pero la ejecución final del repositorio se enfoca en la fase de octavos de final.

### 4. Archivos normalizados generados por scripts

```text
data/data_modelo.csv
data/fixtures_octavos_modelo.csv
```

Estos archivos son versiones preparadas por los scripts para facilitar la ejecución del flujo. No reemplazan a los archivos principales de entrenamiento y predicción.

## Instalación de dependencias

Crear un entorno virtual:

```bash
python -m venv venv
```

Activar el entorno en Windows:

```bash
venv\Scripts\activate
```

Activar el entorno en Linux o macOS:

```bash
source venv/bin/activate
```

Instalar las librerías necesarias:

```bash
pip install -r requirements.txt
```

## Ejecución completa

El flujo completo se ejecuta en el siguiente orden:

```bash
python 01_construir_data_modelo.py
python 02_entrenar_predecir_modelos.py
python 09_actualizar_fixtures_modelo_eliminatorias.py
python 08_predecir_cuartos.py
python 10_ver_metricas_modelos.py
```

## Ejecución rápida

Para generar directamente la predicción de octavos a cuartos:

```bash
python 08_predecir_cuartos.py
```

El script utiliza los modelos guardados en la carpeta `models/`. Si no existen modelos guardados, el entrenamiento se realiza automáticamente usando:

```text
data/dataset_modelo_train_ready_1993.csv
```

Luego se predicen los partidos de octavos usando:

```text
data/dataset_octavos_2026_para_predecir.csv
```

## Ejecución en Google Colab

Para ejecutar el notebook en Google Colab, se debe conservar la estructura del proyecto. Los archivos mínimos necesarios son:

```text
MODELO_COPA_2026_OCTAVOS.ipynb
utils_modelo.py
data/dataset_modelo_train_ready_1993.csv
data/dataset_octavos_2026_para_predecir.csv
```

El primer CSV entrena el modelo. El segundo CSV permite generar las predicciones de octavos.

## Archivos de salida principales

### `outputs/prediccion_octavos_a_cuartos.csv`

Archivo principal de resultados. Incluye equipos enfrentados, lambdas estimados, marcador probable, probabilidades de victoria/empate/derrota y candidato a clasificar a cuartos.

### `outputs/clasificados_cuartos.csv`

Archivo resumen con las selecciones candidatas a clasificar a cuartos de final.

### `outputs/top10_marcadores_octavos.csv`

Archivo con los diez marcadores más probables por partido.

### `outputs/panel_octavos_marcadores.png`

Gráfico resumen con los marcadores estimados y probabilidades de clasificación.

## Interpretación de los resultados

En la fase de octavos de final puede existir empate al finalizar los 90 minutos, pero necesariamente debe clasificar una selección. Por ello, el modelo conserva la probabilidad de empate en tiempo reglamentario y calcula la clasificación final repartiendo dicha probabilidad entre ambos equipos.

## Fuente del fixture de octavos

Los cruces de octavos usados en `dataset_octavos_2026_para_predecir.csv` se basan en el calendario actualizado de octavos del Mundial 2026.

Fuentes consultadas:

- https://www.aljazeera.com/sports/2026/7/4/fifa-world-cup-round-of-16-match-schedule-which-teams-qualified
- https://report.az/en/football/2026-fifa-world-cup-round-of-16-full-schedule

## Alcance del proyecto

El proyecto se enfoca exclusivamente en la fase de octavos de final. No predice semifinales, final ni campeón del Mundial. El objetivo es estimar qué selecciones tienen mayor probabilidad de avanzar de octavos a cuartos de final.

## Fundamento matemático visible en el notebook

El notebook `MODELO_COPA_2026_OCTAVOS.ipynb` incluye una sección específica con las ecuaciones utilizadas por el modelo: distribución de Poisson, regresión de Poisson, cálculo de probabilidades de marcador, simulación Monte Carlo y criterio de clasificación a cuartos.

El detalle complementario también se encuentra en `docs/FUNDAMENTO_MATEMATICO_MODELO.md`.

