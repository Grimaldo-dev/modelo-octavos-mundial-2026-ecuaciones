from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE = Path(__file__).resolve().parent
OUTPUTS = BASE / "outputs"
OUTPUTS.mkdir(exist_ok=True)

if __name__ == "__main__":
    ruta = OUTPUTS / "resumen_metricas_modelos.csv"
    if not ruta.exists():
        raise FileNotFoundError("Primero ejecuta: python 02_entrenar_predecir_modelos.py")

    metricas = pd.read_csv(ruta)
    print("Métricas disponibles:")
    print(metricas.to_string(index=False))

    metricas_graf = metricas.dropna(subset=["RMSE"])
    if not metricas_graf.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        x = range(len(metricas_graf))
        ax.bar(x, metricas_graf["RMSE"])
        ax.set_title("RMSE de modelos Poisson de goles")
        ax.set_ylabel("RMSE")
        ax.set_xticks(list(x))
        ax.set_xticklabels(metricas_graf["modelo"], rotation=20, ha="right")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(OUTPUTS / "panel_metricas_modelos.png", dpi=200)
        plt.close(fig)
        print("Panel de métricas generado:", OUTPUTS / "panel_metricas_modelos.png")
