"""Comparación justa de detectores en MetroPT-3.
Hiperparámetros fijados de antemano; umbral = percentil 99 del puntaje (suavizado 30 min) en entrenamiento.
Uso: python comparar_modelos.py "MetroPT3(AirCompressor).csv"
Autor: Kevin AML - DS
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, HistGradientBoostingClassifier
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

FALLAS = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in [
    ("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"),
    ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00")]]
CORTE = pd.Timestamp("2020-04-01")
PRE = pd.Timedelta("6h")

df = pd.read_csv(sys.argv[1])
df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.set_index("timestamp").sort_index()
ana = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
dig = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]
X = pd.concat([df[ana + dig].resample("1min").mean(), df[ana].resample("1min").std().add_suffix("_sd")], axis=1).dropna()


def evaluar(alarma, fallas):
    t = alarma[alarma].index
    ini = pd.Series(t).groupby((pd.Series(t).diff() > pd.Timedelta("10min")).cumsum().values).first() if len(t) else pd.Series([], dtype="datetime64[ns]")
    retraso = []
    for a, b in fallas:
        d = ini[(ini >= a - PRE) & (ini <= b)]
        retraso.append(round((d.min() - a).total_seconds() / 3600, 1) if len(d) else None)
    falsas = sum(not any((x >= a - PRE) & (x <= b) for a, b in FALLAS) for x in ini)
    sem = (alarma.index.max() - alarma.index.min()).days / 7
    det = [r for r in retraso if r is not None]
    return {"detectadas": f"{len(det)}/{len(fallas)}", "antes_2h": sum(r <= -2 for r in det),
            "retraso_h": retraso, "falsas_sem": round(falsas / sem, 1)}


tr, te = X[X.index < CORTE], X[X.index >= CORTE]
esc = StandardScaler().fit(tr)
Ztr, Zte = esc.transform(tr), esc.transform(te)
rng = np.random.default_rng(0)
sub = Ztr[rng.choice(len(Ztr), 10000, replace=False)]
suav = lambda s: s.rolling("30min").median()

modelos = {
    "Isolation Forest": lambda: IsolationForest(n_estimators=200, random_state=0, n_jobs=1).fit(Ztr).score_samples,
    "LOF (k=20)": lambda: LocalOutlierFactor(n_neighbors=20, novelty=True).fit(sub).score_samples,
    "One-Class SVM (nu=0.01)": lambda: OneClassSVM(nu=0.01, gamma="scale").fit(sub).score_samples,
}
res = {}
for nombre, f in modelos.items():
    s = f()
    ptr = suav(pd.Series(-s(Ztr), tr.index)); pte = suav(pd.Series(-s(Zte), te.index))
    res[nombre] = evaluar(pte > ptr.quantile(0.99), FALLAS)

# Autoencoder liviano (red 22-8-3-8-22): error de reconstrucción
ae = MLPRegressor(hidden_layer_sizes=(8, 3, 8), max_iter=200, random_state=0).fit(sub, sub)
err = lambda Z: ((Z - ae.predict(Z)) ** 2).sum(1)
ptr = suav(pd.Series(err(Ztr), tr.index)); pte = suav(pd.Series(err(Zte), te.index))
res["Autoencoder liviano"] = evaluar(pte > ptr.quantile(0.99), FALLAS)

# Supervisado con validación temporal: entrena hasta el 15-may (incluye la falla 1), prueba fallas 2-4.
# Etiqueta = minuto dentro de una falla. Umbral de probabilidad fijo en 0.5.
c2 = pd.Timestamp("2020-05-15")
y = np.zeros(len(X), int)
for a, b in FALLAS:
    y[(X.index >= a) & (X.index <= b)] = 1
m_tr, m_te = X.index < c2, X.index >= c2
gb = HistGradientBoostingClassifier(random_state=0).fit(X[m_tr], y[m_tr])
prob = suav(pd.Series(gb.predict_proba(X[m_te])[:, 1], X.index[m_te]))
res["Supervisado (gradient boosting)*"] = evaluar(prob > 0.5, FALLAS[1:])

# Combinación (definida antes de ver resultados): el mismo supervisado + puntaje de Isolation Forest
# (entrenado solo con feb-mar, suavizado 30 min) como variable extra. Mismo corte, mismo umbral 0.5.
iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=1).fit(Ztr)
X2 = X.copy()
X2["puntaje_iso"] = suav(pd.Series(-iso.score_samples(esc.transform(X)), X.index))
gb2 = HistGradientBoostingClassifier(random_state=0).fit(X2[m_tr], y[m_tr])
prob2 = suav(pd.Series(gb2.predict_proba(X2[m_te])[:, 1], X.index[m_te]))
res["Supervisado + Isolation Forest*"] = evaluar(prob2 > 0.5, FALLAS[1:])

for k, v in res.items():
    print(k, v)

# Gráfico comparativo
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
nombres = list(res)[::-1]
fa = [res[n]["falsas_sem"] for n in nombres]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
col = ["#1f5fa8" if "Supervisado" in n else "#9a9a9a" for n in nombres]
bars = ax.barh(nombres, fa, color=col, height=0.6)
for r, n, v in zip(bars, nombres, fa):
    ax.text(v + 0.2, r.get_y() + r.get_height() / 2, f"{v}/sem · detecta {res[n]['detectadas']}", va="center", fontsize=10)
ax.set_xlim(0, max(fa) * 1.6)
ax.set_xlabel("Falsas alarmas por semana (menos es mejor)")
ax.set_title("Los modelos supervisados casi no dan falsas alarmas", loc="left")
fig.text(0.0, -0.04, "* Entrenados hasta el 15-may con 1 falla; evaluados en las 3 fallas siguientes. Ninguno anticipó las fugas de forma confiable.", fontsize=9, color="#555555")
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("figuras")
out.mkdir(exist_ok=True)
fig.savefig(out / "4_comparacion_algoritmos.png"); plt.close(fig)
