from pathlib import Path
import pandas as pd
from utils_modelo import preparar_variables

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"

if __name__ == "__main__":
    ruta = DATA / "dataset_octavos_2026_para_predecir.csv"
    if not ruta.exists():
        raise FileNotFoundError("No se encontró data/dataset_octavos_2026_para_predecir.csv")

    octavos = pd.read_csv(ruta)
    octavos_modelo = preparar_variables(octavos)
    salida = DATA / "fixtures_octavos_modelo.csv"
    octavos_modelo.to_csv(salida, index=False)

    print("Fixture de octavos validado y preparado para el modelo:", salida)
    print(octavos[["match_number", "date", "home_team", "away_team", "stage"]].to_string(index=False))
