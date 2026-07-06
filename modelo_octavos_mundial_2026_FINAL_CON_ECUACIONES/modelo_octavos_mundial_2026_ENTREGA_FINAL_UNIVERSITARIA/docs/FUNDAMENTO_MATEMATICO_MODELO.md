# Fundamento matemático del modelo predictivo


## Fundamento matemático del modelo

El modelo utiliza **regresión de Poisson** porque el número de goles de un partido es una variable de conteo: 0, 1, 2, 3, etc. Para cada partido se estiman dos valores esperados de goles:

$$
\lambda_{home}=E(Goles_{home}\mid X)
$$

$$
\lambda_{away}=E(Goles_{away}\mid X)
$$

Donde $X$ representa las variables predictoras del partido, como diferencia ELO, ventaja por ranking FIFA, rendimiento reciente, goles a favor, goles en contra, localía, neutralidad e importancia del torneo.

La distribución de Poisson se define como:

$$
P(X=k)=\frac{e^{-\lambda}\lambda^k}{k!}
$$

Donde:

- $X$ = número de goles.
- $k$ = cantidad específica de goles: 0, 1, 2, 3, ...
- $\lambda$ = goles esperados estimados por el modelo.
- $e$ = constante matemática de Euler.
- $k!$ = factorial de $k$.

En el código, la regresión de Poisson estima $\lambda_{home}$ y $\lambda_{away}$ mediante una relación log-lineal:

$$
\log(\lambda_i)=\beta_0+\beta_1x_{i1}+\beta_2x_{i2}+...+\beta_px_{ip}
$$

Por lo tanto:

$$
\lambda_i=e^{\beta_0+\beta_1x_{i1}+\beta_2x_{i2}+...+\beta_px_{ip}}
$$

Se entrenan dos modelos:

$$
\lambda_{home}=f_{home}(X_{home})
$$

$$
\lambda_{away}=f_{away}(X_{away})
$$

El primero predice los goles esperados del equipo local y el segundo predice los goles esperados del equipo visitante.


## Probabilidad de marcador y resultado

Una vez estimados $\lambda_{home}$ y $\lambda_{away}$, se calcula la probabilidad de cada marcador posible. Si $H$ representa los goles del equipo local y $A$ los goles del equipo visitante, entonces:

$$
P(H=h, A=a)=P(H=h\mid\lambda_{home})\cdot P(A=a\mid\lambda_{away})
$$

La probabilidad de victoria local se obtiene sumando todos los escenarios donde el local anota más goles que el visitante:

$$
P(HomeWin)=\sum_{h>a}P(H=h,A=a)
$$

La probabilidad de empate se calcula con los casos donde ambos anotan la misma cantidad de goles:

$$
P(Draw)=\sum_{h=a}P(H=h,A=a)
$$

La probabilidad de victoria visitante se calcula con los casos donde el visitante anota más goles que el local:

$$
P(AwayWin)=\sum_{a>h}P(H=h,A=a)
$$

El marcador estimado corresponde al marcador con mayor probabilidad conjunta:

$$
(\hat{h},\hat{a})=\arg\max_{h,a} P(H=h,A=a)
$$


## Simulación Monte Carlo y clasificación a cuartos

Además del cálculo analítico de probabilidades, se aplica simulación Monte Carlo. Para cada partido se generan 10 000 escenarios posibles:

$$
H_s\sim Poisson(\lambda_{home})
$$

$$
A_s\sim Poisson(\lambda_{away})
$$

para:

$$
s=1,2,3,...,10000
$$

Con las simulaciones se estiman las probabilidades empíricas:

$$
\hat{P}(HomeWin)=\frac{1}{S}\sum_{s=1}^{S}I(H_s>A_s)
$$

$$
\hat{P}(Draw)=\frac{1}{S}\sum_{s=1}^{S}I(H_s=A_s)
$$

$$
\hat{P}(AwayWin)=\frac{1}{S}\sum_{s=1}^{S}I(H_s<A_s)
$$

Donde $I(\cdot)$ es una función indicadora: vale 1 si la condición se cumple y 0 si no se cumple.

Como octavos de final es una fase de eliminación directa, puede existir empate en los 90 minutos, pero no empate final. Por ello, la probabilidad de empate se distribuye entre ambos equipos para estimar la probabilidad de clasificación a cuartos:

$$
P(ClasificaHome)=P(HomeWin)+\frac{P(Draw)}{2}
$$

$$
P(ClasificaAway)=P(AwayWin)+\frac{P(Draw)}{2}
$$

Finalmente, el clasificado estimado a cuartos se define como:

$$
Clasificado=\arg\max\{P(ClasificaHome),P(ClasificaAway)\}
$$


## Ubicación de las ecuaciones dentro del código

La implementación matemática se encuentra en `utils_modelo.py`:

- `crear_pipeline_poisson()`: define el modelo de regresión de Poisson.
- `probabilidades_resultado_poisson()`: calcula probabilidades de victoria, empate y derrota con distribución de Poisson.
- `marcador_mas_probable()`: obtiene el marcador con mayor probabilidad.
- `simular_partido()`: ejecuta la simulación Monte Carlo.
- `predecir_octavos()`: calcula probabilidades de clasificación a cuartos.

La siguiente celda imprime las partes principales del código para visualizar dónde se aplican las fórmulas.
