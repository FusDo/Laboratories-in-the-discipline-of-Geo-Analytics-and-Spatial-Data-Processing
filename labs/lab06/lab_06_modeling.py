# %% [markdown]
# # Лабораторная работа 6. Моделирование пространственных отношений: интерполяция и пространственная регрессия
#
# **Курс:** Геоаналитика и обработка пространственных данных
#
# **Вариант 4 (N = 3):** `SEED = 4`, `N_POINTS = 300`, `N_LAGS = 8`, `IDW_POWER = 2.0`,
# `GRID_N = 12`; дополнительный пункт — параметры модели вариограммы при `N_LAGS = 8, 12, 16`.
#
# Часть A — геостатистика: эмпирическая вариограмма, подбор модели, ординарный кригинг,
# LOO-сравнение с IDW и ближайшим соседом.
# Часть B — пространственная регрессия: OLS и LM-тесты, SLM и SEM, GWR.

# %%
import math
import sys
import time
from pathlib import Path

NOTEBOOK_DIR = Path("/home/jovyan/work/labs/lab06")
if not NOTEBOOK_DIR.exists():
    NOTEBOOK_DIR = Path.cwd()
UTILS_DIR = NOTEBOOK_DIR.parent / "notebooks"
if not UTILS_DIR.exists():
    UTILS_DIR = Path("/home/jovyan/work/labs/notebooks")
sys.path.insert(0, str(UTILS_DIR))

import esda
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from libpysal.graph import Graph
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist, squareform

from geolab_utils import (
    DATA_DIR,
    checkpoint,
    checkpoint_summary,
    demo_points,
    demo_polygons,
    have,
    reset_checkpoints,
)

reset_checkpoints()
checkpoint("geolab_utils импортирован")

OUT = Path(DATA_DIR) / "lab06"
OUT.mkdir(parents=True, exist_ok=True)
FIG_DIR = NOTEBOOK_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
print("DATA_DIR:", DATA_DIR)
print("spreg:", have("spreg"), "| mgwr:", have("mgwr"), "| esda:", have("esda"))

# %% [markdown]
# ## Шаг 1. Точечные данные (часть A)
#
# Точки в EPSG:32640, показатель `z = ln(revenue)`; совпадающие координаты усредняются.

# %%
SEED = 4
N_POINTS = 300
N_LAGS = 8
IDW_POWER = 2.0
GRID_N = 12
PERMUTATIONS = 999
ALPHA = 0.05

pts = demo_points(n=N_POINTS, seed=SEED).to_crs(32640)
xy_all = np.column_stack([pts.geometry.x.to_numpy(), pts.geometry.y.to_numpy()])
z_all = np.log(pts["revenue"].to_numpy(dtype=float))

xy_key = pd.DataFrame(np.round(xy_all, 2), columns=["x", "y"])
if xy_key.duplicated().any():
    tmp = pd.DataFrame({"x": xy_all[:, 0], "y": xy_all[:, 1], "z": z_all})
    tmp = tmp.groupby(["x", "y"], as_index=False).agg(z=("z", "mean"))
    XY = tmp[["x", "y"]].to_numpy()
    Z = tmp["z"].to_numpy()
    print(f"усреднены совпадающие координаты: {len(Z)} уникальных точек")
else:
    XY, Z = xy_all, z_all
    print("совпадающих координат нет")

print(f"точек: {len(Z)} (исходно {len(pts)}) | CRS: EPSG:32640")
print(f"z: mean={Z.mean():.3f}, std={Z.std():.3f}, min={Z.min():.3f}, max={Z.max():.3f}")
checkpoint("точечные данные готовы (EPSG:32640, z=ln(revenue))", len(Z) > 0 and np.isfinite(Z).all())

# %% [markdown]
# ## Шаг 2. Эмпирическая вариограмма

# %%
def empirical_variogram(XY_arr, Z_arr, n_lags=N_LAGS, min_pairs=30):
    """Эмпирическая вариограмма: лаги до половины диаметра области, >= min_pairs пар."""
    dist = pdist(XY_arr)
    sqdiff = pdist(Z_arr.reshape(-1, 1), metric="sqeuclidean")
    max_dist = 0.5 * math.hypot(np.ptp(XY_arr[:, 0]), np.ptp(XY_arr[:, 1]))
    edges = np.linspace(0.0, max_dist, n_lags + 1)
    bin_idx = np.digitize(dist, edges) - 1
    rows = []
    for k in range(n_lags):
        mask = bin_idx == k
        n_pairs = int(mask.sum())
        if n_pairs < min_pairs:
            continue
        h = float(dist[mask].mean())
        gamma = float(0.5 * sqdiff[mask].mean())
        rows.append({"lag": k + 1, "h_m": h, "gamma": gamma, "n_pairs": n_pairs})
    return pd.DataFrame(rows)


vg_df = empirical_variogram(XY, Z, n_lags=N_LAGS)
print(f"лагов с числом пар >= 30: {len(vg_df)} из {N_LAGS}; max lag ~ {0.5 * math.hypot(np.ptp(XY[:, 0]), np.ptp(XY[:, 1])) / 1000:.1f} км")
print(vg_df.assign(h_km=(vg_df["h_m"] / 1000).round(2)).drop(columns="h_m").to_string(index=False))
checkpoint("эмпирическая вариограмма построена", len(vg_df) >= 3)

# %% [markdown]
# ## Шаг 3. Подбор модели вариограммы (+ пункт варианта 4: N_LAGS = 8, 12, 16)

# %%
def sph(h, nugget, psill, rng):
    u = np.clip(np.asarray(h) / rng, 0.0, 1.0)
    return nugget + psill * (1.5 * u - 0.5 * u ** 3)


def exp_model(h, nugget, psill, rng):
    return nugget + psill * (1.0 - np.exp(-3.0 * np.asarray(h) / rng))


def gauss_model(h, nugget, psill, rng):
    return nugget + psill * (1.0 - np.exp(-(np.asarray(h) / rng) ** 2))


MODELS = {
    "сферическая": sph,
    "экспоненциальная": exp_model,
    "гауссова": gauss_model,
}


def fit_variograms(h, g, n_pairs):
    sigma = 1.0 / np.sqrt(n_pairs)
    rows = []
    for name, fn in MODELS.items():
        p0 = [max(0.05, 0.3 * g.max()), max(0.05, 0.7 * g.max()), float(np.median(h)) * 1.2]
        bounds = ([0.0, 0.0, 0.2 * h.min()], [2.0 * g.max(), 3.0 * g.max(), 6.0 * h.max()])
        try:
            popt, _ = curve_fit(fn, h, g, p0=p0, bounds=bounds, sigma=sigma, maxfev=20000)
            pred = fn(h, *popt)
            wsse = float(np.sum(n_pairs * (g - pred) ** 2))
            nugget, psill, rng = [float(v) for v in popt]
            sill = nugget + psill
            rows.append({
                "модель": name, "nugget": nugget, "sill": sill, "range_km": rng / 1000.0,
                "доля_nugget": nugget / sill if sill > 0 else np.nan,
                "WSSE": wsse, "params": (nugget, psill, rng),
            })
        except Exception as exc:  # noqa: BLE001
            print(f"  fit {name}: {type(exc).__name__}: {exc}")
    return pd.DataFrame(rows)


fits = fit_variograms(vg_df["h_m"].to_numpy(), vg_df["gamma"].to_numpy(), vg_df["n_pairs"].to_numpy())
print(f"Подбор моделей при N_LAGS={N_LAGS}:")
print(fits.drop(columns="params").round(4).to_string(index=False))
best_row = fits.loc[fits["WSSE"].idxmin()]
best_model = best_row["модель"]
NUGGET, PSILL, RANGE_M = best_row["params"]
SILL = NUGGET + PSILL
print(f"\nВыбрана модель: {best_model} | nugget={NUGGET:.4f}, sill={SILL:.4f}, "
      f"range={RANGE_M / 1000:.2f} км, доля nugget={NUGGET / SILL:.3f}")

# вариант 4: параметры при N_LAGS = 8, 12, 16
variant_rows = []
variants = [8, 12, 16]
for nl in variants:
    vdf = empirical_variogram(XY, Z, n_lags=nl)
    v_fits = fit_variograms(vdf["h_m"].to_numpy(), vdf["gamma"].to_numpy(), vdf["n_pairs"].to_numpy())
    v_best = v_fits.loc[v_fits["WSSE"].idxmin()]
    for _, row in v_fits.iterrows():
        variant_rows.append({
            "N_LAGS": nl, "лагов_использовано": len(vdf), "модель": row["модель"],
            "nugget": round(row["nugget"], 4), "sill": round(row["sill"], 4),
            "range_km": round(row["range_km"], 2), "WSSE": round(row["WSSE"], 4),
            "лучшая": row["модель"] == v_best["модель"],
        })
variant_df = pd.DataFrame(variant_rows)
print("\nПункт варианта 4 — параметры моделей вариограммы при N_LAGS = 8, 12, 16:")
print(variant_df.to_string(index=False))
best_by_nl = variant_df[variant_df["лучшая"]].reset_index(drop=True)
print("\nЛучшая модель при каждом N_LAGS:")
print(best_by_nl[["N_LAGS", "модель", "nugget", "sill", "range_km", "WSSE"]].to_string(index=False))
checkpoint("вариант 4: вариограммы подобраны для N_LAGS 8, 12, 16", len(best_by_nl) == 3)


def make_gamma(nugget, psill, rng, model_name):
    fn = MODELS[model_name]

    def gamma(h):
        h = np.asarray(h, dtype=float)
        out = np.where(h > 0, fn(np.maximum(h, 1e-12), nugget, psill, rng), 0.0)
        return out

    return gamma


gamma_best = make_gamma(NUGGET, PSILL, RANGE_M, best_model)

fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(vg_df["h_m"] / 1000, vg_df["gamma"], s=25 + vg_df["n_pairs"] / 15, color="black",
           label="эмпирическая γ(h)", zorder=5)
hh = np.linspace(0, vg_df["h_m"].max() * 1.05, 200)
for _, row in fits.iterrows():
    nu, ps, rg = row["params"]
    ax.plot(hh / 1000, MODELS[row["модель"]](hh, nu, ps, rg), label=f"{row['модель']} (WSSE={row['WSSE']:.2f})")
ax.axhline(SILL, color="grey", ls=":", lw=1)
ax.axvline(RANGE_M / 1000, color="grey", ls=":", lw=1)
ax.set_xlabel("Расстояние h, км")
ax.set_ylabel("Полувариограмма γ(h)")
ax.set_title(f"Эмпирическая вариограмма и модели (SEED={SEED}, N_LAGS={N_LAGS})")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.text(0.01, 0.01, "Источник: demo_points, собственный расчёт", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_1_variogram.png", dpi=120)
fig.savefig(FIG_DIR / "fig_1_variogram.png", dpi=120)
plt.close(fig)

# %% [markdown]
# ## Шаг 4. Ординарный кригинг

# %%
def ok_predict(XY_train, Z_train, targets, gamma_fn):
    """Ординарный кригинг: прогноз и дисперсия прогноза для массива targets (m × 2)."""
    n = len(XY_train)
    G = gamma_fn(cdist(XY_train, XY_train))
    np.fill_diagonal(G, 0.0)
    A = np.ones((n + 1, n + 1))
    A[:n, :n] = G
    A[n, :n] = 1.0
    A[:n, n] = 1.0
    A[n, n] = 0.0
    A_inv = np.linalg.inv(A)
    Gt = gamma_fn(cdist(targets, XY_train))
    lam_mu = Gt @ A_inv[:n, :] + A_inv[n, :][None, :]
    weights = lam_mu[:, :n]
    mu = lam_mu[:, n]
    pred = weights @ Z_train
    var = np.sum(weights * Gt, axis=1) + mu
    return pred, var


minx, miny, maxx, maxy = XY[:, 0].min(), XY[:, 1].min(), XY[:, 0].max(), XY[:, 1].max()
pad_x = 0.03 * (maxx - minx)
pad_y = 0.03 * (maxy - miny)
gx = np.linspace(minx - pad_x, maxx + pad_x, 60)
gy = np.linspace(miny - pad_y, maxy + pad_y, 60)
GX, GY = np.meshgrid(gx, gy)
grid_xy = np.column_stack([GX.ravel(), GY.ravel()])
z_grid, var_grid = ok_predict(XY, Z, grid_xy, gamma_best)
z_grid = z_grid.reshape(GX.shape)
var_grid = var_grid.reshape(GX.shape)

print(f"дисперсия прогноза: min={var_grid.min():.4f}, median={np.median(var_grid):.4f}, "
      f"max={var_grid.max():.4f} (nugget={NUGGET:.4f}, sill={SILL:.4f})")
print(f"прогноз z: min={z_grid.min():.2f}, max={z_grid.max():.2f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
im0 = axes[0].imshow(z_grid, origin="lower", extent=[gx.min(), gx.max(), gy.min(), gy.max()],
                     cmap="viridis")
axes[0].scatter(XY[:, 0], XY[:, 1], s=6, color="white", edgecolor="black", linewidth=0.3)
axes[0].set_title("Ординарный кригинг: прогноз z")
fig.colorbar(im0, ax=axes[0], shrink=0.8)
im1 = axes[1].imshow(var_grid, origin="lower", extent=[gx.min(), gx.max(), gy.min(), gy.max()],
                     cmap="magma")
axes[1].scatter(XY[:, 0], XY[:, 1], s=6, color="white", edgecolor="black", linewidth=0.3)
axes[1].set_title("Дисперсия прогноза кригинга")
fig.colorbar(im1, ax=axes[1], shrink=0.8)
for ax in axes:
    ax.set_xlabel("X, м (EPSG:32640)")
    ax.set_ylabel("Y, м")
fig.suptitle(f"Кригинг ({best_model} модель, N={len(Z)}, SEED={SEED})")
fig.text(0.01, 0.01, "Источник: собственный расчёт", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_2_kriging.png", dpi=120)
fig.savefig(FIG_DIR / "fig_2_kriging.png", dpi=120)
plt.close(fig)
checkpoint("кригинг: дисперсия положительна и сопоставима с nugget/sill",
           bool(np.isfinite(var_grid).all() and var_grid.min() > 0 and var_grid.max() < 5 * SILL))

# %% [markdown]
# ## Шаг 5. Сравнение методов по LOO-кросс-валидации

# %%
def idw_predict(XY_train, Z_train, targets, power=IDW_POWER):
    dist = cdist(targets, XY_train)
    dist = np.maximum(dist, 1e-9)
    w = 1.0 / dist ** power
    return (w @ Z_train) / w.sum(axis=1)


def loo_kriging(XY_arr, Z_arr, gamma_fn):
    n = len(XY_arr)
    preds = np.empty(n)
    vars_ = np.empty(n)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        p, v = ok_predict(XY_arr[mask], Z_arr[mask], XY_arr[i:i + 1], gamma_fn)
        preds[i] = p[0]
        vars_[i] = v[0]
    return preds, vars_


t0 = time.perf_counter()
pred_ok, var_ok = loo_kriging(XY, Z, gamma_best)
print(f"LOO-кригинг: {len(Z)} точек за {time.perf_counter() - t0:.1f} с")

pred_idw = np.empty(len(Z))
pred_nn = np.empty(len(Z))
pred_mean = np.empty(len(Z))
tree_all = cKDTree(XY)
d2, idx2 = tree_all.query(XY, k=2)
nn_idx = idx2[:, 1]
for i in range(len(Z)):
    m = np.ones(len(Z), dtype=bool)
    m[i] = False
    pred_idw[i] = idw_predict(XY[m], Z[m], XY[i:i + 1], power=IDW_POWER)[0]
    pred_nn[i] = Z[nn_idx[i]]
    pred_mean[i] = Z[m].mean()


def metrics(y_true, y_pred, var=None):
    err = y_true - y_pred
    out = {"RMSE": float(np.sqrt(np.mean(err ** 2))), "MAE": float(np.mean(np.abs(err)))}
    out["RMSSE"] = float(np.sqrt(np.mean(err ** 2 / var))) if var is not None else np.nan
    return out


metrics_rows = []
for name, pred, var in (
    (f"ординарный кригинг ({best_model})", pred_ok, var_ok),
    (f"IDW, p={IDW_POWER:.0f}", pred_idw, None),
    ("ближайший сосед", pred_nn, None),
    ("среднее значение", pred_mean, None),
):
    m = metrics(Z, pred, var)
    metrics_rows.append({"метод": name, "RMSE": round(m["RMSE"], 4), "MAE": round(m["MAE"], 4),
                         "RMSSE": round(m["RMSSE"], 3) if np.isfinite(m["RMSSE"]) else np.nan})
cv_df = pd.DataFrame(metrics_rows)
print(cv_df.to_string(index=False))
rmse_ok = cv_df.loc[0, "RMSE"]
rmse_idw = cv_df.loc[1, "RMSE"]
rmse_nn = cv_df.loc[2, "RMSE"]
rmse_mean = cv_df.loc[3, "RMSE"]
print(f"\nкригинг точнее ближайшего соседа на {100 * (rmse_nn - rmse_ok) / rmse_nn:.1f} %")
print(f"кригинг точнее IDW на {100 * (rmse_idw - rmse_ok) / rmse_idw:.1f} %, "
      f"среднего — на {100 * (rmse_mean - rmse_ok) / rmse_mean:.1f} %")
checkpoint("кригинг лучше IDW, ближайшего соседа и среднего по RMSE",
           rmse_ok < rmse_idw and rmse_ok < rmse_nn and rmse_ok < rmse_mean)

# %% [markdown]
# ## Часть B. Шаг 6. OLS и проверка остатков на автокорреляцию

# %%
gdf = demo_polygons(GRID_N, GRID_N, seed=SEED).to_crs(32640)
DEP = "card_penetration"
y_b = gdf[DEP].to_numpy(dtype=float)
log_pop = np.log(gdf["population"].to_numpy(dtype=float))
log_income = np.log(gdf["income"].to_numpy(dtype=float))
X_b = np.column_stack([log_pop, log_income])
print(f"районов: {len(gdf)}")
print(f"{DEP}: mean={y_b.mean():.3f}, std={y_b.std():.3f}, min={y_b.min():.3f}, max={y_b.max():.3f}")

g_queen = Graph.build_contiguity(gdf, rook=False)
g_main = g_queen.transform("r")
pts_centroids = gdf.geometry.centroid

import spreg

ols = spreg.OLS(
    y_b.reshape(-1, 1), X_b, w=g_main, spat_diag=True,
    name_y=DEP, name_x=["log_pop", "log_income"],
)
ols_names = list(getattr(ols, "name_x", ["CONSTANT", "log_pop", "log_income"]))
ols_betas = np.asarray(ols.betas).ravel()
print("\nOLS:")
for nm, b, se in zip(ols_names, ols_betas, np.asarray(ols.std_err).ravel()):
    print(f"  {nm:10s}: beta={b:9.4f} (se={se:.4f})")
print(f"  R2={float(ols.r2):.4f}, logL={float(ols.logll):.2f}, AIC={float(ols.aic):.2f}")

res_ols = np.asarray(ols.u).ravel()
np.random.seed(SEED)
moran_res = esda.Moran(res_ols, g_main, permutations=PERMUTATIONS)
print(f"\nMoran's I остатков OLS: I={moran_res.I:.4f}, z={moran_res.z_sim:.2f}, p_sim={moran_res.p_sim:.4f}")

lm_rows = [
    ("LM lag", *ols.lm_lag),
    ("LM error", *ols.lm_error),
    ("Robust LM lag", *ols.rlm_lag),
    ("Robust LM error", *ols.rlm_error),
]
lm_df = pd.DataFrame([{"тест": n, "статистика": round(float(s), 2), "p": round(float(p), 4)}
                      for n, s, p in lm_rows])
print("\nLM-тесты Анселина:")
print(lm_df.to_string(index=False))
choice = "spatial lag (SLM)" if float(ols.rlm_lag[0]) >= float(ols.rlm_error[0]) else "spatial error (SEM)"
if float(ols.lm_lag[1]) <= ALPHA and float(ols.lm_error[1]) > ALPHA:
    choice = "spatial lag (SLM)"
elif float(ols.lm_error[1]) <= ALPHA and float(ols.lm_lag[1]) > ALPHA:
    choice = "spatial error (SEM)"
print("выбор по LM-тестам (робастным при обоих значимых):", choice)
checkpoint("OLS и LM-тесты выполнены", np.isfinite(float(ols.aic)) and len(lm_df) == 4)

# %% [markdown]
# ## Шаг 7. Spatial lag (SLM) и spatial error (SEM)

# %%
slm = spreg.ML_Lag(y_b.reshape(-1, 1), X_b, w=g_main, name_y=DEP, name_x=["log_pop", "log_income"])
sem = spreg.ML_Error(y_b.reshape(-1, 1), X_b, w=g_main, name_y=DEP, name_x=["log_pop", "log_income"])

rho = float(slm.rho)
lam = float(sem.lam)
slm_betas = np.asarray(slm.betas).ravel()
sem_betas = np.asarray(sem.betas).ravel()
# порядок в spreg: CONSTANT, log_pop, log_income, [rho/lambda]
slm_res = np.asarray(slm.u).ravel()
sem_res = np.asarray(sem.e_filtered).ravel()  # отфильтрованные остатки SEM: (I - lambda W) u
np.random.seed(SEED)
mi_slm = esda.Moran(slm_res, g_main, permutations=PERMUTATIONS)
np.random.seed(SEED)
mi_sem = esda.Moran(sem_res, g_main, permutations=PERMUTATIONS)

models_df = pd.DataFrame([
    {"модель": "OLS", "параметр": "—", "logL": round(float(ols.logll), 2),
     "AIC": round(float(ols.aic), 2), "I_остатков": round(float(moran_res.I), 3),
     "p_sim": round(float(moran_res.p_sim), 3)},
    {"модель": "SLM", "параметр": f"rho={rho:.3f}", "logL": round(float(slm.logll), 2),
     "AIC": round(float(slm.aic), 2), "I_остатков": round(float(mi_slm.I), 3),
     "p_sim": round(float(mi_slm.p_sim), 3)},
    {"модель": "SEM", "параметр": f"lambda={lam:.3f}", "logL": round(float(sem.logll), 2),
     "AIC": round(float(sem.aic), 2), "I_остатков": round(float(mi_sem.I), 3),
     "p_sim": round(float(mi_sem.p_sim), 3)},
])
print(models_df.to_string(index=False))
print(f"\nSLM коэффициенты (CONSTANT, log_pop, log_income): {np.round(slm_betas[:3], 4)}")
print(f"SEM коэффициенты (CONSTANT, log_pop, log_income): {np.round(sem_betas[:3], 4)}")
print(f"Множитель SLM 1/(1-rho) = {1 / (1 - rho):.2f}")
print(f"Полный эффект log_income в SLM: beta/(1-rho) = {slm_betas[2]:.4f}/{1 - rho:.4f} = "
      f"{slm_betas[2] / (1 - rho):.4f} (при beta={slm_betas[2]:.4f})")
print(f"Полный эффект log_pop в SLM: {slm_betas[1] / (1 - rho):.4f}")
best_part_b = models_df.loc[models_df["AIC"].idxmin(), "модель"]
print("лучшая модель по AIC:", best_part_b)
checkpoint("SLM и SEM оценены; сравнение AIC и остатков выполнено",
           np.isfinite(slm_betas).all() and np.isfinite(sem_betas).all())

# %% [markdown]
# ## Шаг 8. Локальная регрессия GWR

# %%
GWR_OK = False
coords = np.column_stack([gdf.geometry.centroid.x.to_numpy(), gdf.geometry.centroid.y.to_numpy()])
ys = ((y_b - y_b.mean()) / y_b.std()).reshape(-1, 1)
xs = np.column_stack([
    (log_pop - log_pop.mean()) / log_pop.std(),
    (log_income - log_income.mean()) / log_income.std(),
])
try:
    from mgwr.gwr import GWR
    from mgwr.sel_bw import Sel_BW

    bw = Sel_BW(coords, ys, xs).search(criterion="AICc")
    gwr_res = GWR(coords, ys, xs, bw).fit()
    local_r2 = np.asarray(gwr_res.localR2).ravel()
    coef_pop = np.asarray(gwr_res.params)[:, 1]
    coef_inc = np.asarray(gwr_res.params)[:, 2]
    print(f"GWR (mgwr): полоса = {bw} соседей | AICc = {float(gwr_res.aicc):.2f}")
    print(f"локальный R2: {local_r2.min():.3f} – {local_r2.max():.3f}")
    print(f"коэффициент log_pop (станд.): {coef_pop.min():.3f} – {coef_pop.max():.3f}")
    print(f"коэффициент log_income (станд.): {coef_inc.min():.3f} – {coef_inc.max():.3f}")
    gdf["gwr_local_r2"] = local_r2
    gdf["gwr_log_pop"] = coef_pop
    gdf["gwr_log_income"] = coef_inc

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, col, title in zip(
        axes,
        ["gwr_local_r2", "gwr_log_pop", "gwr_log_income"],
        ["Локальный R²", "Локальный коэффициент log_pop (z)", "Локальный коэффициент log_income (z)"],
    ):
        gdf.plot(column=col, ax=ax, legend=True, cmap="coolwarm", edgecolor="white", linewidth=0.3,
                 legend_kwds={"shrink": 0.75})
        ax.set_title(title, fontsize=9)
        ax.set_axis_off()
    fig.suptitle(f"GWR (полоса={bw}, AICc={float(gwr_res.aicc):.2f}, SEED={SEED})")
    fig.tight_layout()
    fig.savefig(OUT / "fig_3_gwr.png", dpi=120)
    fig.savefig(FIG_DIR / "fig_3_gwr.png", dpi=120)
    plt.close(fig)
    GWR_OK = True
except Exception as exc:  # noqa: BLE001
    print("mgwr недоступен или ошибка GWR:", type(exc).__name__, str(exc)[:200])
checkpoint("GWR (mgwr) оценена", GWR_OK)

# %% [markdown]
# ## Сводная таблица и выводы

# %%
summary_rows = []
for _, row in models_df.iterrows():
    summary_rows.append({"часть": "B: регрессия", "модель/метод": row["модель"],
                         "параметр": row["параметр"], "метрика": "AIC",
                         "значение": row["AIC"], "I_остатков": row["I_остатков"],
                         "p_sim": row["p_sim"]})
for _, row in cv_df.iterrows():
    summary_rows.append({"часть": "A: интерполяция", "модель/метод": row["метод"],
                         "параметр": "—", "метрика": "RMSE", "значение": row["RMSE"],
                         "I_остатков": np.nan, "p_sim": np.nan})
summary_rows.append({"часть": "A: вариограмма", "модель/метод": best_model,
                     "параметр": f"nugget={NUGGET:.4f}, sill={SILL:.4f}, range={RANGE_M / 1000:.2f} км",
                     "метрика": "WSSE", "значение": round(float(best_row["WSSE"]), 4),
                     "I_остатков": np.nan, "p_sim": np.nan})
if GWR_OK:
    summary_rows.append({"часть": "B: GWR", "модель/метод": f"GWR (bw={bw})",
                         "параметр": f"local R2 {local_r2.min():.3f}-{local_r2.max():.3f}",
                         "метрика": "AICc", "значение": round(float(gwr_res.aicc), 2),
                         "I_остатков": np.nan, "p_sim": np.nan})
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUT / "lab06_results.csv", index=False)
variant_df.to_csv(OUT / "variogram_nlags_variant.csv", index=False)
print(summary_df.to_string(index=False))

print("\n--- Выводы ---")
print(f"Шаг 2-3: лучшая модель — {best_model}: nugget={NUGGET:.4f}, sill={SILL:.4f}, "
      f"range={RANGE_M / 1000:.2f} км; доля nugget {NUGGET / SILL:.1%} — значительная часть "
      "изменчивости не объясняется расстоянием; плато достигается примерно к range.")
print("Шаг 4: минимальная дисперсия кригинга близка к nugget, так как nugget — разрыв "
      "вариограммы при h→0 (шум/микромасштаб), который не устраняется интерполяцией.")
print(f"Шаг 5: кригинг RMSE={rmse_ok:.4f} против IDW={rmse_idw:.4f}, NN={rmse_nn:.4f}, "
      f"среднего={rmse_mean:.4f}; RMSSE={cv_df.loc[0, 'RMSSE']} (~1 — дисперсия прогноза согласована).")
print(f"Шаг 6-7: OLS R2={float(ols.r2):.3f}; Moran I остатков={moran_res.I:.3f} (p={moran_res.p_sim:.3f}); "
      f"Robust LM lag={ols.rlm_lag[0]:.1f} vs error={ols.rlm_error[0]:.1f} -> {choice}.")
print(f"SLM: rho={rho:.3f}, AIC={float(slm.aic):.1f}, I остатков={mi_slm.I:.3f} (p={mi_slm.p_sim:.3f}); "
      f"SEM: lambda={lam:.3f}, AIC={float(sem.aic):.1f}, I остатков={mi_sem.I:.3f} (p={mi_sem.p_sim:.3f}). "
      f"Лучшая по AIC — {best_part_b}; полный эффект log_income в SLM = {slm_betas[2] / (1 - rho):.3f} "
      f"против beta={slm_betas[2]:.3f} (множитель {1 / (1 - rho):.2f}).")
if GWR_OK:
    print(f"Шаг 8: GWR bw={bw}, AICc={float(gwr_res.aicc):.2f}, local R2 {local_r2.min():.3f}-{local_r2.max():.3f}; "
          "локальные коэффициенты стандартизованы и знак по территории может меняться — "
          "GWR разведочный инструмент.")
print(f"Вариант 4: при N_LAGS 8/12/16 лучшие модели: " +
      "; ".join(f"{r.N_LAGS}: {r['модель']} (nugget={r.nugget}, sill={r.sill}, range={r.range_km} км)"
                for _, r in best_by_nl.iterrows()))

# %% [markdown]
# ## Самопроверка

# %%
figs = sorted(p.name for p in FIG_DIR.glob("*.png"))
print("рисунки:", figs)
checkpoint("сохранены lab06_results.csv и variant CSV",
           (OUT / "lab06_results.csv").exists() and (OUT / "variogram_nlags_variant.csv").exists())
checkpoint("построены 3 рисунка", len(figs) >= 3)
ok = checkpoint_summary("ЛР6")
if not ok:
    print("Есть непройденные проверки — см. сводку выше.")
