from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from utils_modelo import (
    cargar_modelos,
    entrenar_modelos,
    guardar_modelos,
    preparar_dataset_entrenamiento,
    predecir_octavos,
)

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUTS = BASE / "outputs"
MODELS = BASE / "models"
OUTPUTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)


def asegurar_modelos():
    archivos = [
        MODELS / "poisson_home.joblib",
        MODELS / "poisson_away.joblib",
        MODELS / "logistico_resultado.joblib",
    ]
    if all(p.exists() for p in archivos):
        return cargar_modelos(MODELS)

    print("No se encontraron modelos guardados. Entrenando modelos...")
    df = preparar_dataset_entrenamiento(DATA / "dataset_modelo_train_ready_1993.csv")
    modelos, metricas = entrenar_modelos(df)
    guardar_modelos(modelos, MODELS)
    metricas.to_csv(OUTPUTS / "resumen_metricas_modelos.csv", index=False)
    metricas.to_csv(OUTPUTS / "competencia_modelos.csv", index=False)
    return modelos


def crear_panel(predicciones: pd.DataFrame, salida: Path):
    fig, ax = plt.subplots(figsize=(13, 7))
    partidos = predicciones["home_team"] + " vs " + predicciones["away_team"]
    x = range(len(predicciones))
    ancho = 0.35

    ax.bar([i - ancho/2 for i in x], predicciones["prob_clasifica_home"], width=ancho, label="Clasifica equipo local")
    ax.bar([i + ancho/2 for i in x], predicciones["prob_clasifica_away"], width=ancho, label="Clasifica equipo visitante")
    ax.set_xticks(list(x))
    ax.set_xticklabels(partidos, rotation=35, ha="right")
    ax.set_ylabel("Probabilidad de clasificación (%)")
    ax.set_title("Predicción de clasificados a cuartos - Mundial 2026")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(salida, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    modelos = asegurar_modelos()
    pred, clasificados, top10 = predecir_octavos(
        modelos,
        DATA / "dataset_octavos_2026_para_predecir.csv",
        n_simulaciones=10000,
    )

    pred.to_csv(OUTPUTS / "prediccion_octavos_a_cuartos.csv", index=False)
    pred.to_csv(OUTPUTS / "predicciones_octavos_mundial_2026.csv", index=False)
    clasificados.to_csv(OUTPUTS / "clasificados_cuartos.csv", index=False)
    clasificados.to_csv(OUTPUTS / "clasificados_cuartos_mundial_2026.csv", index=False)
    top10.to_csv(OUTPUTS / "top10_marcadores_octavos.csv", index=False)

    crear_panel(pred, OUTPUTS / "panel_octavos_marcadores.png")

    print("Predicción de octavos generada correctamente.")
    print("Archivo principal:", OUTPUTS / "prediccion_octavos_a_cuartos.csv")
    print("Clasificados:", OUTPUTS / "clasificados_cuartos.csv")
    print(pred[["home_team", "away_team", "marcador_estimado", "prob_home_win", "prob_draw", "prob_away_win", "candidato_cuartos"]].to_string(index=False))
