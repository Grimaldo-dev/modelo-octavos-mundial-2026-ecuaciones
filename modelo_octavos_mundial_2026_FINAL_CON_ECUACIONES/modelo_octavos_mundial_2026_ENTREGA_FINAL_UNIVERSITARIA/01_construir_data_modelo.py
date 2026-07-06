from pathlib import Path
import pandas as pd
from utils_modelo import preparar_dataset_entrenamiento

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUTPUT = DATA / "data_modelo.csv"

if __name__ == "__main__":
    ruta = DATA / "dataset_modelo_train_ready_1993.csv"
    df = preparar_dataset_entrenamiento(ruta)
    df.to_csv(OUTPUT, index=False)
    print("Dataset analítico generado correctamente:", OUTPUT)
    print("Filas y columnas:", df.shape)
