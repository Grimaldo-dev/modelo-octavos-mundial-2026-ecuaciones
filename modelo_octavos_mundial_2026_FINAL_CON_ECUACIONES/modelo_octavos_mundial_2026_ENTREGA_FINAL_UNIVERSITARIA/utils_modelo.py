# ============================================================
# utilidades del modelo predictivo - Mundial 2026 octavos
# Modelo: Poisson + simulación Monte Carlo
# ============================================================

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, f1_score, log_loss, mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42

VARIABLES_RESULTADO = [
    "elo_diff",
    "fifa_rank_advantage",
    "fifa_points_diff",
    "form_points_5_diff",
    "goals_for_5_diff",
    "defense_advantage_5",
    "win_rate_5_diff",
    "days_since_last_match_diff",
    "neutral",
    "home_is_host",
    "away_is_host",
    "tournament_importance",
]

VARIABLES_GOLES_LOCAL = [
    "elo_diff",
    "fifa_rank_advantage",
    "fifa_points_diff",
    "home_goals_for_5",
    "away_goals_against_5",
    "home_form_points_5",
    "away_form_points_5",
    "home_win_rate_5",
    "away_win_rate_5",
    "neutral",
    "home_is_host",
    "away_is_host",
    "tournament_importance",
]

VARIABLES_GOLES_VISITANTE = [
    "elo_diff",
    "fifa_rank_advantage",
    "fifa_points_diff",
    "away_goals_for_5",
    "home_goals_against_5",
    "away_form_points_5",
    "home_form_points_5",
    "away_win_rate_5",
    "home_win_rate_5",
    "neutral",
    "home_is_host",
    "away_is_host",
    "tournament_importance",
]

VARIABLES_TOTALES = sorted(set(VARIABLES_RESULTADO + VARIABLES_GOLES_LOCAL + VARIABLES_GOLES_VISITANTE))


def convertir_binaria(serie: pd.Series) -> pd.Series:
    """Convierte valores booleanos/texto a 0 y 1."""
    mapa = {
        True: 1, False: 0,
        "True": 1, "False": 0,
        "true": 1, "false": 0,
        "TRUE": 1, "FALSE": 0,
        1: 1, 0: 0,
        "1": 1, "0": 0,
    }
    return serie.map(mapa).fillna(serie).astype(int)


def preparar_variables(data: pd.DataFrame) -> pd.DataFrame:
    """Crea variables interpretables usadas por el modelo."""
    df = data.copy()

    for col in ["neutral", "home_is_host", "away_is_host"]:
        if col in df.columns:
            df[col] = convertir_binaria(df[col])
        else:
            df[col] = 0

    if "fifa_rank_diff" in df.columns:
        # En ranking FIFA, un número menor es mejor. Por eso se invierte el signo.
        df["fifa_rank_advantage"] = -df["fifa_rank_diff"].astype(float)
    else:
        df["fifa_rank_advantage"] = 0.0

    if {"away_goals_against_5", "home_goals_against_5"}.issubset(df.columns):
        # Mayor valor = ventaja defensiva para el equipo local.
        df["defense_advantage_5"] = (
            df["away_goals_against_5"].astype(float) - df["home_goals_against_5"].astype(float)
        )
    else:
        df["defense_advantage_5"] = 0.0

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    for col in VARIABLES_TOTALES:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def preparar_dataset_entrenamiento(ruta_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(ruta_csv)
    df = preparar_variables(df)
    columnas_necesarias = VARIABLES_TOTALES + ["date", "home_team", "away_team", "home_score", "away_score", "result"]
    faltantes = [c for c in columnas_necesarias if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas necesarias en el dataset de entrenamiento: {faltantes}")
    df = df.dropna(subset=["home_score", "away_score", "result"])
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce").fillna(0).clip(lower=0)
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce").fillna(0).clip(lower=0)
    return df


def crear_pipeline_poisson() -> Pipeline:
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("modelo", PoissonRegressor(alpha=0.1, max_iter=1000)),
    ])


def crear_pipeline_logistico() -> Pipeline:
    return Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("modelo", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def entrenar_modelos(data: pd.DataFrame, fecha_corte: str = "2023-01-01") -> Tuple[Dict[str, Pipeline], pd.DataFrame]:
    """Entrena modelos Poisson y modelo logístico complementario."""
    df = data.copy()
    train = df[df["date"] < pd.to_datetime(fecha_corte)].copy()
    test = df[df["date"] >= pd.to_datetime(fecha_corte)].copy()

    if train.empty or test.empty:
        train = df.sample(frac=0.8, random_state=RANDOM_STATE)
        test = df.drop(train.index)

    modelo_home = crear_pipeline_poisson()
    modelo_away = crear_pipeline_poisson()
    modelo_resultado = crear_pipeline_logistico()

    modelo_home.fit(train[VARIABLES_GOLES_LOCAL], train["home_score"])
    modelo_away.fit(train[VARIABLES_GOLES_VISITANTE], train["away_score"])
    modelo_resultado.fit(train[VARIABLES_RESULTADO], train["result"])

    lambdas_home_test = np.clip(modelo_home.predict(test[VARIABLES_GOLES_LOCAL]), 0.05, 6.0)
    lambdas_away_test = np.clip(modelo_away.predict(test[VARIABLES_GOLES_VISITANTE]), 0.05, 6.0)

    pred_home_score = np.rint(lambdas_home_test).astype(int)
    pred_away_score = np.rint(lambdas_away_test).astype(int)

    pred_resultado_poisson = []
    probs_resultado_poisson = []
    for lh, la in zip(lambdas_home_test, lambdas_away_test):
        p = probabilidades_resultado_poisson(lh, la, max_goals=10)
        probs_resultado_poisson.append([p["away_win"], p["draw"], p["home_win"]])
        pred_resultado_poisson.append(max(p, key=p.get))

    clases = ["away_win", "draw", "home_win"]
    y_true = test["result"].astype(str)

    metrics = []
    metrics.append({
        "modelo": "Poisson home_score",
        "variable": "home_score",
        "MAE": round(mean_absolute_error(test["home_score"], lambdas_home_test), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(test["home_score"], lambdas_home_test))), 4),
        "Accuracy": np.nan,
        "F1_macro": np.nan,
        "LogLoss": np.nan,
    })
    metrics.append({
        "modelo": "Poisson away_score",
        "variable": "away_score",
        "MAE": round(mean_absolute_error(test["away_score"], lambdas_away_test), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(test["away_score"], lambdas_away_test))), 4),
        "Accuracy": np.nan,
        "F1_macro": np.nan,
        "LogLoss": np.nan,
    })

    try:
        ll_poisson = log_loss(y_true, np.array(probs_resultado_poisson), labels=clases)
    except Exception:
        ll_poisson = np.nan
    metrics.append({
        "modelo": "Resultado derivado de Poisson",
        "variable": "result",
        "MAE": np.nan,
        "RMSE": np.nan,
        "Accuracy": round(accuracy_score(y_true, pred_resultado_poisson), 4),
        "F1_macro": round(f1_score(y_true, pred_resultado_poisson, average="macro"), 4),
        "LogLoss": round(float(ll_poisson), 4) if not pd.isna(ll_poisson) else np.nan,
    })

    try:
        pred_log = modelo_resultado.predict(test[VARIABLES_RESULTADO])
        prob_log = modelo_resultado.predict_proba(test[VARIABLES_RESULTADO])
        labels_log = list(modelo_resultado.classes_)
        ll_log = log_loss(y_true, prob_log, labels=labels_log)
        metrics.append({
            "modelo": "Regresión logística multinomial",
            "variable": "result",
            "MAE": np.nan,
            "RMSE": np.nan,
            "Accuracy": round(accuracy_score(y_true, pred_log), 4),
            "F1_macro": round(f1_score(y_true, pred_log, average="macro"), 4),
            "LogLoss": round(float(ll_log), 4),
        })
    except Exception:
        metrics.append({
            "modelo": "Regresión logística multinomial",
            "variable": "result",
            "MAE": np.nan,
            "RMSE": np.nan,
            "Accuracy": np.nan,
            "F1_macro": np.nan,
            "LogLoss": np.nan,
        })

    modelos = {
        "poisson_home": modelo_home,
        "poisson_away": modelo_away,
        "logistico_resultado": modelo_resultado,
    }
    return modelos, pd.DataFrame(metrics)


def guardar_modelos(modelos: Dict[str, Pipeline], carpeta: str | Path) -> None:
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    for nombre, modelo in modelos.items():
        joblib.dump(modelo, carpeta / f"{nombre}.joblib")


def cargar_modelos(carpeta: str | Path) -> Dict[str, Pipeline]:
    carpeta = Path(carpeta)
    return {
        "poisson_home": joblib.load(carpeta / "poisson_home.joblib"),
        "poisson_away": joblib.load(carpeta / "poisson_away.joblib"),
        "logistico_resultado": joblib.load(carpeta / "logistico_resultado.joblib"),
    }


def probabilidades_resultado_poisson(lambda_home: float, lambda_away: float, max_goals: int = 10) -> Dict[str, float]:
    goles = np.arange(0, max_goals + 1)
    p_home = poisson.pmf(goles, lambda_home)
    p_away = poisson.pmf(goles, lambda_away)
    matriz = np.outer(p_home, p_away)
    home_win = np.tril(matriz, -1).sum()
    draw = np.trace(matriz)
    away_win = np.triu(matriz, 1).sum()
    total = home_win + draw + away_win
    return {
        "home_win": float(home_win / total),
        "draw": float(draw / total),
        "away_win": float(away_win / total),
    }


def marcador_mas_probable(lambda_home: float, lambda_away: float, max_goals: int = 8) -> Tuple[int, int, float]:
    goles = np.arange(0, max_goals + 1)
    p_home = poisson.pmf(goles, lambda_home)
    p_away = poisson.pmf(goles, lambda_away)
    matriz = np.outer(p_home, p_away)
    idx = np.unravel_index(np.argmax(matriz), matriz.shape)
    return int(idx[0]), int(idx[1]), float(matriz[idx])


def top_marcadores(lambda_home: float, lambda_away: float, max_goals: int = 8, top_n: int = 10) -> pd.DataFrame:
    registros = []
    for gh in range(max_goals + 1):
        for ga in range(max_goals + 1):
            prob = poisson.pmf(gh, lambda_home) * poisson.pmf(ga, lambda_away)
            registros.append({"score_home": gh, "score_away": ga, "marcador": f"{gh} - {ga}", "probabilidad": prob})
    df = pd.DataFrame(registros).sort_values("probabilidad", ascending=False).head(top_n)
    df["probabilidad"] = (df["probabilidad"] * 100).round(2)
    return df.reset_index(drop=True)


def simular_partido(lambda_home: float, lambda_away: float, n_simulaciones: int = 10000, random_state: int = RANDOM_STATE) -> Dict[str, float]:
    rng = np.random.default_rng(random_state)
    h = rng.poisson(lambda_home, size=n_simulaciones)
    a = rng.poisson(lambda_away, size=n_simulaciones)
    return {
        "prob_home_win": float(np.mean(h > a)),
        "prob_draw": float(np.mean(h == a)),
        "prob_away_win": float(np.mean(h < a)),
    }


def predecir_octavos(modelos: Dict[str, Pipeline], ruta_octavos: str | Path, n_simulaciones: int = 10000) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    octavos = pd.read_csv(ruta_octavos)
    octavos = preparar_variables(octavos)

    lambdas_home = np.clip(modelos["poisson_home"].predict(octavos[VARIABLES_GOLES_LOCAL]), 0.05, 6.0)
    lambdas_away = np.clip(modelos["poisson_away"].predict(octavos[VARIABLES_GOLES_VISITANTE]), 0.05, 6.0)

    predicciones = []
    top10_all = []
    for i, fila in octavos.reset_index(drop=True).iterrows():
        lh = float(lambdas_home[i])
        la = float(lambdas_away[i])
        gh, ga, prob_score = marcador_mas_probable(lh, la)
        sim = simular_partido(lh, la, n_simulaciones=n_simulaciones, random_state=RANDOM_STATE + i)

        prob_home_win = sim["prob_home_win"]
        prob_draw = sim["prob_draw"]
        prob_away_win = sim["prob_away_win"]
        prob_clasifica_home = prob_home_win + prob_draw / 2
        prob_clasifica_away = prob_away_win + prob_draw / 2
        candidato = fila["home_team"] if prob_clasifica_home >= prob_clasifica_away else fila["away_team"]
        clase = "home_win" if prob_home_win > max(prob_draw, prob_away_win) else ("draw" if prob_draw > prob_away_win else "away_win")
        if clase == "home_win":
            resultado_90 = f"Gana {fila['home_team']}"
        elif clase == "away_win":
            resultado_90 = f"Gana {fila['away_team']}"
        else:
            resultado_90 = "Empate en 90 minutos"

        predicciones.append({
            "match_number": fila.get("match_number", i + 1),
            "date": str(fila.get("date", ""))[:10],
            "kickoff_utc": fila.get("kickoff_utc", ""),
            "stage": fila.get("stage", "round-of-16"),
            "home_team": fila["home_team"],
            "away_team": fila["away_team"],
            "stadium": fila.get("stadium", ""),
            "host_city": fila.get("host_city", ""),
            "host_country": fila.get("host_country", ""),
            "lambda_home": round(lh, 3),
            "lambda_away": round(la, 3),
            "score_home_pred": gh,
            "score_away_pred": ga,
            "marcador_estimado": f"{gh} - {ga}",
            "prob_marcador": round(prob_score * 100, 2),
            "prob_home_win": round(prob_home_win * 100, 2),
            "prob_draw": round(prob_draw * 100, 2),
            "prob_away_win": round(prob_away_win * 100, 2),
            "clase_resultado_90min": clase,
            "resultado_estimado_90min": resultado_90,
            "prob_clasifica_home": round(prob_clasifica_home * 100, 2),
            "prob_clasifica_away": round(prob_clasifica_away * 100, 2),
            "candidato_cuartos": candidato,
            "n_simulaciones": n_simulaciones,
        })

        top_df = top_marcadores(lh, la, max_goals=8, top_n=10)
        top_df.insert(0, "match_number", fila.get("match_number", i + 1))
        top_df.insert(1, "partido", f"{fila['home_team']} vs {fila['away_team']}")
        top10_all.append(top_df)

    pred = pd.DataFrame(predicciones)
    clasificados = pred[[
        "match_number", "date", "home_team", "away_team", "prob_clasifica_home", "prob_clasifica_away", "candidato_cuartos"
    ]].rename(columns={"candidato_cuartos": "clasificado_estimado_cuartos"})
    top10 = pd.concat(top10_all, ignore_index=True)
    return pred, clasificados, top10
