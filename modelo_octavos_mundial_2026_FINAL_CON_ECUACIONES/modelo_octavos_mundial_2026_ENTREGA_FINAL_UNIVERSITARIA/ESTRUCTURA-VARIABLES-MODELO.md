# Estructura de variables del modelo

## Variables base

- `home_team`: selección local o equipo A.
- `away_team`: selección visitante o equipo B.
- `home_score`: goles reales del equipo local en el dataset histórico.
- `away_score`: goles reales del equipo visitante en el dataset histórico.
- `result`: resultado real del partido en el dataset histórico.

## Variables de fuerza relativa

- `elo_diff`: diferencia Elo entre local y visitante.
- `fifa_rank_diff`: diferencia de ranking FIFA.
- `fifa_rank_advantage`: ventaja de ranking FIFA para el local. Se calcula como `-fifa_rank_diff` porque en ranking FIFA un número menor representa mejor posición.
- `fifa_points_diff`: diferencia de puntos FIFA.

## Variables de forma reciente

- `home_form_points_5`: puntos del local en sus últimos 5 partidos.
- `away_form_points_5`: puntos del visitante en sus últimos 5 partidos.
- `form_points_5_diff`: diferencia de puntos recientes.
- `home_goals_for_5`: goles a favor recientes del local.
- `away_goals_for_5`: goles a favor recientes del visitante.
- `goals_for_5_diff`: diferencia de goles a favor recientes.
- `home_goals_against_5`: goles recibidos recientes del local.
- `away_goals_against_5`: goles recibidos recientes del visitante.
- `defense_advantage_5`: ventaja defensiva calculada con goles recibidos recientes.

## Variables de contexto

- `neutral`: indica si el partido se juega en campo neutral.
- `home_is_host`: indica si el local es anfitrión.
- `away_is_host`: indica si el visitante es anfitrión.
- `tournament_importance`: nivel de importancia del torneo.
- `home_days_since_last_match`: días desde el último partido del local.
- `away_days_since_last_match`: días desde el último partido del visitante.
- `days_since_last_match_diff`: diferencia de descanso entre equipos.

## Variables de salida

- `lambda_home`: goles esperados del equipo local.
- `lambda_away`: goles esperados del equipo visitante.
- `marcador_estimado`: marcador más probable según Poisson.
- `prob_home_win`: probabilidad de victoria local en 90 minutos.
- `prob_draw`: probabilidad de empate en 90 minutos.
- `prob_away_win`: probabilidad de victoria visitante en 90 minutos.
- `prob_clasifica_home`: probabilidad estimada de que el local clasifique a cuartos.
- `prob_clasifica_away`: probabilidad estimada de que el visitante clasifique a cuartos.
- `candidato_cuartos`: selección candidata a pasar a cuartos.
