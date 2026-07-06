from pathlib import Path
import pandas as pd
from utils_modelo import preparar_dataset_entrenamiento, entrenar_modelos, guardar_modelos

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUTS = BASE / "outputs"
MODELS = BASE / "models"
OUTPUTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

if __name__ == "__main__":
    df = preparar_dataset_entrenamiento(DATA / "dataset_modelo_train_ready_1993.csv")
    modelos, metricas = entrenar_modelos(df)
    guardar_modelos(modelos, MODELS)

    metricas.to_csv(OUTPUTS / "competencia_modelos.csv", index=False)
    metricas.to_csv(OUTPUTS / "resumen_metricas_modelos.csv", index=False)

    mejor = "Poisson + Monte Carlo"
    (OUTPUTS / "mejor_modelo.txt").write_text(
        "Modelo principal seleccionado: Poisson + Monte Carlo\n"
        "Justificación: permite estimar goles esperados y transformar esos lambdas en probabilidades de marcador, victoria, empate y clasificación.\n",
        encoding="utf-8"
    )

    print("Modelos entrenados y guardados en:", MODELS)
    print("Métricas guardadas en:", OUTPUTS / "resumen_metricas_modelos.csv")
    print(metricas.to_string(index=False))
