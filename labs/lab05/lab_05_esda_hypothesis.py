# %% [markdown]
# # Лабораторная работа 5. Разведочный пространственный анализ и проверка гипотез: автокорреляция и горячие точки
#
# **Курс:** Геоаналитика и обработка пространственных данных
#
# **Вариант 4 (N = 3):** `SEED = 4`, `GRID_N = 12`, `K_NEIGHBORS = 6`, показатель —
# `population`; дополнительный пункт — сравнить глобальный Moran's I для `population`
# и `log(population)`.
#
# Матрицы весов: Rook, Queen, KNN-6 (основная — Queen со строчной стандартизацией).
# Глобальный Moran's I с перестановочным тестом (999 перестановок), LISA и Gi*,
# поправки на множественные сравнения (Бонферрони и FDR).

# %%
import math
import sys
from pathlib import Path

NOTEBOOK_DIR = Path("/home/jovyan/work/labs/lab05")
if not NOTEBOOK_DIR.exists():
    NOTEBOOK_DIR = Path.cwd()
UTILS_DIR = NOTEBOOK_DIR.parent / "notebooks"
if not UTILS_DIR.exists():
    UTILS_DIR = Path("/home/jovyan/work/labs/notebooks")
sys.path.insert(0, str(UTILS_DIR))

import esda
import geopandas as gpd
import libpysal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from libpysal.graph import Graph

from geolab_utils import (
    DATA_DIR,
    checkpoint,
    checkpoint_summary,
    demo_polygons,
    have,
    reset_checkpoints,
)

reset_checkpoints()
checkpoint("geolab_utils импортирован")

OUT = Path(DATA_DIR) / "lab05"
OUT.mkdir(parents=True, exist_ok=True)
FIG_DIR = NOTEBOOK_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
print("DATA_DIR:", DATA_DIR)
print("esda:", esda.__version__, "| libpysal:", libpysal.__version__)

# %% [markdown]
# ## Шаг 1. Данные и метрическая проекция (параметры варианта 4)

# %%
SEED = 4
GRID_N = 12
VALUE_COL = "population"
K_NEIGHBORS = 6
PERMUTATIONS = 999
ALPHA = 0.05

gdf = demo_polygons(GRID_N, GRID_N, seed=SEED).to_crs(32640)
y = gdf[VALUE_COL].to_numpy(dtype=float)
log_y = np.log(y)

print(f"районов: {len(gdf)} | CRS: {gdf.crs.to_epsg()}")
print(f"{VALUE_COL}: mean={y.mean():.1f}, std={y.std():.1f}, min={y.min():.0f}, max={y.max():.0f}, "
      f"skew={pd.Series(y).skew():.2f}")
print(f"log({VALUE_COL}): mean={log_y.mean():.2f}, std={log_y.std():.2f}, "
      f"skew={pd.Series(log_y).skew():.2f}")
print("поля:", [c for c in gdf.columns if c != "geometry"])
checkpoint("144 района в EPSG:32640", len(gdf) == 144 and gdf.crs.to_epsg() == 32640)

# %% [markdown]
# ## Шаг 2. Три матрицы пространственных весов: Rook, Queen, KNN-6

# %%
pts = gdf.geometry.centroid
GRAPHS = {
    "Rook": Graph.build_contiguity(gdf, rook=True),
    "Queen": Graph.build_contiguity(gdf, rook=False),
    f"KNN-{K_NEIGHBORS}": Graph.build_knn(pts, k=K_NEIGHBORS),
}

w_rows = []
for name, g in GRAPHS.items():
    card = np.asarray(g.cardinalities, dtype=float)
    w_rows.append({
        "W": name,
        "среднее_соседей": round(float(card.mean()), 2),
        "min": int(card.min()),
        "max": int(card.max()),
        "островов": int(len(g.isolates)),
    })
w_df = pd.DataFrame(w_rows)
print(w_df.to_string(index=False))

g_main = GRAPHS["Queen"].transform("r")
print("\nосновная матрица: Queen, строчная стандартизация (сумма весов в строке = 1)")
checkpoint("матрицы весов без островов; у KNN все степени равны k",
           (w_df["островов"] == 0).all()
           and w_df.loc[w_df["W"].str.startswith("KNN"), "min"].iloc[0] == K_NEIGHBORS
           and w_df.loc[w_df["W"].str.startswith("KNN"), "max"].iloc[0] == K_NEIGHBORS)

# %% [markdown]
# ## Шаг 3. Пространственный лаг и диаграмма Морана

# %%
z = (y - y.mean()) / y.std()
wz = np.asarray(g_main.lag(z), dtype=float)
slope = float(np.polyfit(z, wz, 1)[0])

quad_counts = {
    "HH": int(((z > 0) & (wz > 0)).sum()),
    "LL": int(((z <= 0) & (wz <= 0)).sum()),
    "HL": int(((z > 0) & (wz <= 0)).sum()),
    "LH": int(((z <= 0) & (wz > 0)).sum()),
}
print(f"наклон диаграммы Морана (равен I): {slope:.4f}")
print("квадранты:", quad_counts)

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(z, wz, s=22, alpha=0.7, color="steelblue")
xs = np.linspace(z.min(), z.max(), 10)
ax.plot(xs, slope * xs, color="crimson", lw=2, label=f"наклон = {slope:.3f}")
ax.axhline(0, color="grey", lw=0.6)
ax.axvline(0, color="grey", lw=0.6)
ax.set_xlabel("z — стандартизованный population")
ax.set_ylabel("Wz — пространственный лаг (Queen, row-standardized)")
ax.set_title(f"Диаграмма Морана (SEED={SEED}, GRID_N={GRID_N})")
ax.legend(fontsize=8)
fig.text(0.01, 0.01, "Источник: собственный расчёт по demo_polygons", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_1_moran_scatter.png", dpi=120)
fig.savefig(FIG_DIR / "fig_1_moran_scatter.png", dpi=120)
plt.close(fig)
checkpoint("положительный наклон диаграммы Морана", slope > 0)

# %% [markdown]
# ## Шаг 4. Глобальный Moran's I и перестановочный тест

# %%
np.random.seed(SEED)
mi = esda.Moran(y, g_main, permutations=PERMUTATIONS)
min_p = 1.0 / (PERMUTATIONS + 1)
print(f"I = {mi.I:.4f} | E[I] = {mi.EI:.4f} | z_sim = {mi.z_sim:.2f} | p_sim = {mi.p_sim:.4f} "
      f"(минимально возможное p = {min_p:.3f})")
print(f"H0: значения {VALUE_COL} размещены по районам случайно (нет пространственной автокорреляции)")
print(f"Наблюдённое I {'правее' if mi.I > mi.EI else 'левее'} распределения перестановок; "
      f"H0 {'отвергается' if mi.p_sim <= ALPHA else 'не отвергается'} при alpha={ALPHA}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(mi.sim, bins=30, color="lightsteelblue", edgecolor="white")
ax.axvline(mi.I, color="crimson", lw=2, label=f"наблюдённое I = {mi.I:.3f}")
ax.axvline(mi.EI, color="grey", ls="--", lw=1, label=f"E[I] = {mi.EI:.3f}")
ax.set_xlabel("Moran's I по перестановкам")
ax.set_ylabel("Число перестановок")
ax.set_title(f"Перестановочное распределение Moran's I (R={PERMUTATIONS}, p_sim={mi.p_sim:.3f})")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_2_permutations.png", dpi=120)
fig.savefig(FIG_DIR / "fig_2_permutations.png", dpi=120)
plt.close(fig)
checkpoint("глобальный Moran's I значим и положителен", mi.I > mi.EI and mi.p_sim <= ALPHA)

# %% [markdown]
# ## Шаг 5. Чувствительность к выбору матрицы весов

# %%
global_rows = []
for name, g in GRAPHS.items():
    g_r = g.transform("r")
    np.random.seed(SEED)
    m = esda.Moran(y, g_r, permutations=PERMUTATIONS)
    card = np.asarray(g.cardinalities, dtype=float)
    global_rows.append({
        "W": name,
        "среднее_соседей": round(float(card.mean()), 2),
        "I": round(float(m.I), 4),
        "E[I]": round(float(m.EI), 4),
        "z_sim": round(float(m.z_sim), 2),
        "p_sim": float(m.p_sim),
    })
global_df = pd.DataFrame(global_rows)
print(global_df.to_string(index=False))
checkpoint("вывод устойчив: I > E[I] и p_sim <= alpha для всех W",
           bool((global_df["I"] > global_df["E[I]"]).all() and (global_df["p_sim"] <= ALPHA).all()))

# %% [markdown]
# ## Шаг 6. Локальные индикаторы: LISA и Gi*

# %%
lisa = esda.Moran_Local(y, g_main, permutations=PERMUTATIONS, seed=SEED)
qmap = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
lisa_sig = lisa.p_sim <= ALPHA
lisa_label = np.where(lisa_sig, pd.Series(lisa.q).map(qmap).to_numpy(), "не значимо")
gdf["lisa"] = lisa_label
print("LISA (без поправки, alpha=0.05):")
print(pd.Series(lisa_label).value_counts().to_string())

y_pos = y - y.min() + 1.0  # Gi* требует неотрицательных значений
g_bin = GRAPHS["Queen"].transform("b")
gi = esda.G_Local(y_pos, g_bin, star=True, permutations=PERMUTATIONS, seed=SEED)
gi_sig = gi.p_sim <= ALPHA
gi_class = np.where(gi_sig & (gi.Zs > 0), "горячая",
                    np.where(gi_sig & (gi.Zs < 0), "холодная", "не значимо"))
gdf["gi"] = gi_class
print("\nGi* (star=True, бинарная Queen, alpha=0.05):")
print(pd.Series(gi_class).value_counts().to_string())

print("\nсопоставление LISA и Gi*:")
ct = pd.crosstab(pd.Series(lisa_label, name="LISA"), pd.Series(gi_class, name="Gi*"))
print(ct.to_string())
same_sig = bool((lisa_sig == gi_sig).all())
print("значимые множества районов совпадают:", same_sig,
      f"({int(lisa_sig.sum())} районов)")

colors_lisa = {"HH": "#d62728", "LL": "#1f77b4", "HL": "#ff9896", "LH": "#9ecae1", "не значимо": "#dddddd"}
colors_gi = {"горячая": "#d62728", "холодная": "#1f77b4", "не значимо": "#dddddd"}
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for ax, col, colors, title in (
    (axes[0], "lisa", colors_lisa, "LISA (без поправки)"),
    (axes[1], "gi", colors_gi, "Gi* (без поправки)"),
):
    gdf.plot(color=gdf[col].map(colors), ax=ax, edgecolor="white", linewidth=0.4)
    ax.set_title(title)
    ax.set_axis_off()
fig.suptitle(f"Локальные индикаторы, {VALUE_COL} (SEED={SEED}, alpha={ALPHA}, R={PERMUTATIONS})")
fig.tight_layout()
fig.savefig(OUT / "fig_3_local.png", dpi=120)
fig.savefig(FIG_DIR / "fig_3_local.png", dpi=120)
plt.close(fig)
checkpoint("LISA и Gi* выделяют одни и те же значимые районы", same_sig and int(lisa_sig.sum()) > 0)

# %% [markdown]
# ## Шаг 7. Множественные сравнения: без поправки, Бонферрони, FDR

# %%
def bh_fdr(pvalues, alpha=ALPHA):
    """Поправка Бенджамини — Хохберга: возвращает маску отклонений и p_star."""
    p = np.asarray(pvalues, dtype=float)
    n_p = len(p)
    order = np.argsort(p)
    ranked = p[order] * n_p / np.arange(1, n_p + 1)
    monotone = np.minimum.accumulate(ranked[::-1])[::-1]
    p_star = np.empty(n_p, dtype=float)
    p_star[order] = np.minimum(monotone, 1.0)
    return p_star <= alpha, p_star


n_districts = len(gdf)
rej_none = lisa.p_sim <= ALPHA
rej_bonf = lisa.p_sim <= ALPHA / n_districts
rej_fdr, p_star = bh_fdr(lisa.p_sim)
fdr_threshold = float(lisa.p_sim[rej_fdr].max()) if rej_fdr.any() else 0.0
bonf_threshold = ALPHA / n_districts
print(f"Бонферрони порог = {bonf_threshold:.6f}; минимально возможное p_sim = {min_p:.3f} "
      f"-> порог меньше минимального p, карта пуста предопределена числом перестановок")
fdr_df = pd.DataFrame([
    {"правило": "без поправки", "порог_p": round(ALPHA, 4), "значимых_районов": int(rej_none.sum())},
    {"правило": "Бонферрони", "порог_p": round(bonf_threshold, 6), "значимых_районов": int(rej_bonf.sum())},
    {"правило": "FDR (BH)", "порог_p": round(fdr_threshold, 4), "значимых_районов": int(rej_fdr.sum())},
])
print(fdr_df.to_string(index=False))

print("\nLISA после FDR по квадрантам:")
lisa_fdr = np.where(rej_fdr, pd.Series(lisa.q).map(qmap).to_numpy(), "не значимо")
print(pd.Series(lisa_fdr).value_counts().to_string())
gdf["lisa_fdr"] = lisa_fdr

# рисунок: число значимых по правилам и карта после FDR
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].bar(fdr_df["правило"], fdr_df["значимых_районов"], color=["#999999", "#d62728", "#1f77b4"])
axes[0].set_ylabel("Число значимых районов LISA")
axes[0].set_title("Влияние поправки на множественные сравнения")
for i, v in enumerate(fdr_df["значимых_районов"]):
    axes[0].text(i, v, str(int(v)), ha="center", va="bottom")
gdf.plot(color=gdf["lisa_fdr"].map(colors_lisa), ax=axes[1], edgecolor="white", linewidth=0.4)
axes[1].set_title("LISA после поправки FDR")
axes[1].set_axis_off()
fig.tight_layout()
fig.savefig(OUT / "fig_4_fdr.png", dpi=120)
fig.savefig(FIG_DIR / "fig_4_fdr.png", dpi=120)
plt.close(fig)

lisa_out = gdf[["id", "row", "col", VALUE_COL, "lisa", "lisa_fdr", "gi"]].copy()
lisa_out["p_sim"] = lisa.p_sim
lisa_out["p_star"] = p_star
lisa_out.to_csv(OUT / "lisa_local.csv", index=False)
checkpoint("FDR даёт меньше значимых, чем без поправки (и не пусто)",
           0 < int(rej_fdr.sum()) < int(rej_none.sum()))

# %% [markdown]
# ## Шаг 8. Пункт варианта 4: Moran's I для population и log(population)

# %%
variant_rows = []
for label, series in [("population", y), ("log(population)", log_y)]:
    np.random.seed(SEED)
    m = esda.Moran(series, g_main, permutations=PERMUTATIONS)
    loc = esda.Moran_Local(series, g_main, permutations=PERMUTATIONS, seed=SEED)
    rej, _ = bh_fdr(loc.p_sim)
    variant_rows.append({
        "показатель": label,
        "skew": round(float(pd.Series(series).skew()), 2),
        "I": round(float(m.I), 4),
        "E[I]": round(float(m.EI), 4),
        "z_sim": round(float(m.z_sim), 2),
        "p_sim": float(m.p_sim),
        "LISA_без_поправки": int((loc.p_sim <= ALPHA).sum()),
        "LISA_FDR": int(rej.sum()),
    })
variant_df = pd.DataFrame(variant_rows)
print("Сравнение population и log(population) (Queen, row-standardized):")
print(variant_df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (label, series) in zip(axes, [("population", y), ("log(population)", log_y)]):
    zz = (series - series.mean()) / series.std()
    ww = np.asarray(g_main.lag(zz), dtype=float)
    sl = float(np.polyfit(zz, ww, 1)[0])
    ax.scatter(zz, ww, s=18, alpha=0.7, color="steelblue")
    xs = np.linspace(zz.min(), zz.max(), 10)
    ax.plot(xs, sl * xs, color="crimson", lw=2)
    ax.set_title(f"{label}: I = {sl:.3f}")
    ax.set_xlabel("z")
    ax.set_ylabel("Wz")
fig.suptitle("Moran scatter: population vs log(population)")
fig.tight_layout()
fig.savefig(OUT / "fig_5_variant.png", dpi=120)
fig.savefig(FIG_DIR / "fig_5_variant.png", dpi=120)
plt.close(fig)

checkpoint("вариант 4: Moran's I посчитан для population и log(population)",
           len(variant_df) == 2 and variant_df["I"].notna().all())

# %% [markdown]
# ## Шаг 9. Итоговая таблица результатов и выводы

# %%
results_rows = []
for _, row in global_df.iterrows():
    results_rows.append({
        "раздел": "глобальный Moran", "W": row["W"], "стандартизация": "row",
        "permutations": PERMUTATIONS, "seed": SEED, "alpha": ALPHA,
        "поправка": "—", "I": row["I"], "E[I]": row["E[I]"], "z_sim": row["z_sim"],
        "p_sim": row["p_sim"], "значимых_LISA": np.nan, "значимых_FDR": np.nan,
    })
for rule, rej in [("без поправки", rej_none), ("Бонферрони", rej_bonf), ("FDR", rej_fdr)]:
    results_rows.append({
        "раздел": "локальный LISA", "W": "Queen", "стандартизация": "row",
        "permutations": PERMUTATIONS, "seed": SEED, "alpha": ALPHA,
        "поправка": rule, "I": round(float(mi.I), 4), "E[I]": round(float(mi.EI), 4),
        "z_sim": round(float(mi.z_sim), 2), "p_sim": float(mi.p_sim),
        "значимых_LISA": int(rej.sum()),
        "значимых_FDR": int(rej_fdr.sum()) if rule == "FDR" else np.nan,
    })
for _, row in variant_df.iterrows():
    results_rows.append({
        "раздел": "вариант 4", "W": "Queen", "стандартизация": "row",
        "permutations": PERMUTATIONS, "seed": SEED, "alpha": ALPHA,
        "поправка": "FDR", "I": row["I"], "E[I]": row["E[I]"], "z_sim": row["z_sim"],
        "p_sim": row["p_sim"], "значимых_LISA": row["LISA_без_поправки"],
        "значимых_FDR": row["LISA_FDR"], "примечание": row["показатель"],
    })
results_df = pd.DataFrame(results_rows)
results_df.to_csv(OUT / "lab05_results.csv", index=False)
print(results_df.to_string(index=False))

print("\n--- Выводы по шагам ---")
print(f"Шаг 2: у KNN степень каждого района ровно {K_NEIGHBORS}, поэтому min=max={K_NEIGHBORS}; "
      "у Rook/Queen степень зависит от положения (у краёв меньше).")
print(f"Шаг 3: наклон диаграммы Морана {slope:.4f} > 0; в квадрантах HH и LL "
      f"{quad_counts['HH'] + quad_counts['LL']} районов против {quad_counts['HL'] + quad_counts['LH']} "
      "в HL/LH — преобладает положительная автокорреляция.")
print(f"Шаг 4: H0 — случайное размещение значений по районам; I={mi.I:.4f}, E[I]={mi.EI:.4f}, "
      f"z_sim={mi.z_sim:.2f}, p_sim={mi.p_sim:.4f} — H0 отвергается.")
print(f"Шаг 5: знак и значимость I не зависят от W (I от {global_df['I'].min():.4f} до "
      f"{global_df['I'].max():.4f}, p_sim=0.001 везде); z_sim различается из-за разной структуры соседства.")
print("Шаг 6: Gi* не различает выбросы: он оценивает локальную сумму (окружение), а не отклонение "
      "собственного значения района от окружения; HH и LH попадают в горячие, LL и HL — в холодные.")
print(f"Шаг 7: без поправки значимо {int(rej_none.sum())}, Бонферрони {int(rej_bonf.sum())} "
      f"(порог {bonf_threshold:.5f} < min p={min_p:.3f}), FDR {int(rej_fdr.sum())}; "
      "FDR предпочтительнее для разведки: контролирует долю ложных открытий, не убивая мощность.")
print(f"Шаг 8: значимый I не доказывает причину, не исключает тренд и не говорит о центре/периферии; "
      f"для population I={variant_df.loc[0,'I']}, для log(population) I={variant_df.loc[1,'I']} — "
      "логарифмирование снижает влияние хвоста распределения (skew "
      f"{variant_df.loc[0,'skew']} → {variant_df.loc[1,'skew']}) и меняет I.")

# %% [markdown]
# ## Самопроверка

# %%
figs = sorted(p.name for p in FIG_DIR.glob("*.png"))
print("рисунки:", figs)
checkpoint("сохранены lab05_results.csv и lisa_local.csv",
           (OUT / "lab05_results.csv").exists() and (OUT / "lisa_local.csv").exists())
checkpoint("построены все 5 рисунков", len(figs) >= 5)
ok = checkpoint_summary("ЛР5")
if not ok:
    print("Есть непройденные проверки — см. сводку выше.")
