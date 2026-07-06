# Guía de publicación en GitHub

## 1. Crear repositorio

Crear un repositorio público con un nombre relacionado con el proyecto, por ejemplo:

```text
modelo-octavos-mundial-2026
```

## 2. Subir archivos

Descomprimir la carpeta del proyecto y subir el contenido completo al repositorio. La estructura debe conservarse de la siguiente manera:

```text
README.md
requirements.txt
01_construir_data_modelo.py
02_entrenar_predecir_modelos.py
08_predecir_cuartos.py
09_actualizar_fixtures_modelo_eliminatorias.py
10_ver_metricas_modelos.py
utils_modelo.py
data/
outputs/
models/
notebooks/
docs/
```

## 3. Verificar archivos principales

El repositorio debe incluir:

- código fuente en archivos `.py`,
- notebook principal,
- datos de entrenamiento,
- fixture de octavos,
- archivos de salida,
- archivo `requirements.txt`,
- documentación de ejecución.

## 4. Probar ejecución

Después de subir el repositorio, se puede verificar la ejecución con:

```bash
pip install -r requirements.txt
python 08_predecir_cuartos.py
```

Para ejecutar el flujo completo:

```bash
python 01_construir_data_modelo.py
python 02_entrenar_predecir_modelos.py
python 09_actualizar_fixtures_modelo_eliminatorias.py
python 08_predecir_cuartos.py
python 10_ver_metricas_modelos.py
```
