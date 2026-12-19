"""Detección de fugas de aire en el compresor de un tren (MetroPT-3, UCI, CC BY 4.0).

Uso:  python analisis_metropt3.py "MetroPT3(AirCompressor).csv" carpeta_salida
Autor: Kevin AML - DS
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

CSV, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

# Fallas reportadas por la empresa (tabla oficial de UCI)
FALLAS = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in [
    ("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"),
    ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00")]]
CORTE = pd.Timestamp("2020-04-01")   # entrenar feb-mar (sin fallas), probar abr-ago
VENTANA_PREVIA = pd.Timedelta("6h")  # una alarma cuenta para una falla si cae entre 6 h antes y su fin

df = pd.read_csv(CSV)
df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.set_index("timestamp").sort_index()


def en_falla(idx):
    m = np.zeros(len(idx), bool)
    for a, b in FALLAS:
        m |= (idx >= a) & (idx <= b)
    return m


def evaluar(alarma):
    """alarma: serie booleana por minuto (solo periodo de prueba)."""
    t = alarma[alarma].index
    inicios = pd.Series(t).groupby((pd.Series(t).diff() > pd.Timedelta("10min")).cumsum().values).first() if len(t) else pd.Series([], dtype="datetime64[ns]")
    adelanto = []
    for a, b in FALLAS:
        d = inicios[(inicios >= a - VENTANA_PREVIA) & (inicios <= b)]
        adelanto.append((a - d.min()).total_seconds() / 3600 if len(d) else None)
    falsas = sum(not any((x >= a - VENTANA_PREVIA) & (x <= b) for a, b in FALLAS) for x in inicios)
    semanas = (alarma.index.max() - alarma.index.min()).days / 7
    return {"detectadas": sum(x is not None for x in adelanto),
            "anticipadas_2h": sum(x is not None and x >= 2 for x in adelanto),
            "adelanto_h": [None if x is None else round(x, 1) for x in adelanto],
            "falsas_semana": round(falsas / semanas, 1)}


# --- Variable física: % del tiempo con el motor del compresor encendido (corriente > 1 A), última hora
encendido = (df["Motor_current"] > 1).astype(float)
duty = encendido.rolling("60min").mean().resample("1min").last().dropna()
d_tr, d_te = duty[duty.index < CORTE], duty[duty.index >= CORTE]
umbral = d_tr.quantile(0.999)
r_regla = evaluar(d_te > umbral)

# --- Versión con el error que encontré: borrar minutos sin "caída de presión" medible
#     (dropna) eliminaba justo las horas con el compresor 100 % encendido.
gap = df.index.to_series().diff() > pd.Timedelta("1min")
caida = (df["TP3"].diff() / df.index.to_series().diff().dt.total_seconds()).where((encendido == 0) & ~gap)
caida60 = caida.rolling("60min", min_periods=30).mean().resample("1min").last()
duty_bug = pd.concat([duty, caida60], axis=1, sort=True).dropna().iloc[:, 0]
b_tr, b_te = duty_bug[duty_bug.index < CORTE], duty_bug[duty_bug.index >= CORTE]
r_bug = evaluar(b_te > b_tr.quantile(0.999))

# --- Isolation Forest con los sensores por minuto (umbral = p99 del entrenamiento, puntaje suavizado 30 min)
ana = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current"]
dig = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]
X = pd.concat([df[ana + dig].resample("1min").mean(), df[ana].resample("1min").std().add_suffix("_sd")], axis=1).dropna()
X_tr, X_te = X[X.index < CORTE], X[X.index >= CORTE]
esc = StandardScaler().fit(X_tr)
iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=1).fit(esc.transform(X_tr))
suav = lambda s: s.rolling("30min").median()
p_tr = suav(pd.Series(-iso.score_samples(esc.transform(X_tr)), X_tr.index))
p_te = suav(pd.Series(-iso.score_samples(esc.transform(X_te)), X_te.index))
r_iso = evaluar(p_te > p_tr.quantile(0.99))

# --- Números clave
fuga = en_falla(d_te.index)
num = {
    "duty_mediana_normal_%": round(d_te[~fuga].median() * 100, 1),
    "duty_mediana_fuga_%": round(d_te[fuga].median() * 100, 1),
    "min_100%_normal_entrenamiento_%": round((d_tr >= 1).mean() * 100, 1),
    "min_100%_normal_prueba_%": round((d_te[~fuga] >= 1).mean() * 100, 1),
    "min_100%_fuga_%": round((d_te[fuga] >= 1).mean() * 100, 1),
    "umbral_regla": round(umbral, 3),
}
print("NUMEROS", num)
print("REGLA", r_regla)
print("REGLA_CON_ERROR", r_bug)
print("ISOLATION_FOREST", r_iso)

# --- Gráficos (estilo simple: título = conclusión, poco texto, un color de énfasis)
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
AZUL, GRIS, NARANJA = "#1f5fa8", "#9a9a9a", "#d55e00"

# 1) Durante una fuga el compresor no para
a, b = FALLAS[2]
ven = duty[(duty.index >= a - pd.Timedelta("2D")) & (duty.index <= b + pd.Timedelta("1D"))] * 100
fig, ax = plt.subplots(figsize=(8, 4))
ax.axvspan(a, b, color=NARANJA, alpha=0.15, lw=0)
ax.plot(ven.index, ven.values, color=AZUL, lw=1)
ax.axhline(num["duty_mediana_normal_%"], color=GRIS, ls="--", lw=1)
ax.text(ven.index[0], num["duty_mediana_normal_%"] + 14, f"normal: {num['duty_mediana_normal_%']:.0f} % (mediana)", color="#555555", fontsize=10)
ax.text(a + (b - a) / 2, 104, "fuga de aire reportada", color=NARANJA, ha="center", fontsize=10)
ax.set_ylim(0, 112)
ax.set_ylabel("% de la última hora con\nel compresor encendido")
ax.set_title("Durante la fuga, el compresor trabaja casi sin parar", loc="left")
fig.autofmt_xdate()
fig.savefig(OUT / "1_fuga_compresor.png"); plt.close(fig)

# 2) Pero en operación normal también pasa
fig, ax = plt.subplots(figsize=(6.5, 4))
vals = [num["min_100%_normal_prueba_%"], num["min_100%_fuga_%"]]
bars = ax.bar(["Operación normal", "Durante fugas"], vals, color=[GRIS, NARANJA], width=0.55)
for r, v in zip(bars, vals):
    ax.text(r.get_x() + r.get_width() / 2, v + 1.5, f"{v:.0f} %", ha="center")
ax.set_ylim(0, max(vals) * 1.2)
ax.set_ylabel("% de minutos con 1 hora\nde compresor 100 % encendido")
ax.set_title("La señal existe, pero también aparece sin fallas", loc="left")
fig.savefig(OUT / "2_senal_no_exclusiva.png"); plt.close(fig)

# 3) El error que encontré y corregí
fig, ax = plt.subplots(figsize=(6.5, 4))
vals = [r_bug["detectadas"], r_regla["detectadas"]]
bars = ax.bar(["Con mi error\n(limpieza dropna)", "Corregido"], vals, color=[GRIS, AZUL], width=0.55)
for r, v in zip(bars, vals):
    ax.text(r.get_x() + r.get_width() / 2, v + 0.08, f"{v} de 4", ha="center")
ax.set_ylim(0, 4.5); ax.set_yticks(range(5))
ax.set_ylabel("Fugas detectadas por la regla")
ax.set_title("Una limpieza de datos inflaba el resultado", loc="left")
fig.savefig(OUT / "3_error_corregido.png"); plt.close(fig)
