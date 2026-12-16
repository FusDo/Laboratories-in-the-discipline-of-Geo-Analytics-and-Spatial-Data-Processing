# %% [markdown]
# # Лабораторная работа 4. Первичный пространственный анализ: центрография, плотность, агрегация на сетке
#
# **Курс:** Геоаналитика и обработка пространственных данных
#
# **Вариант 4 (N = 3):** `SEED = 4`, `N_POINTS = 8000`, `CLUSTERS = 4`;
# дополнительный пункт — оболочка функции G при `NSIM = 19, 99, 199` и анализ того,
# как меняется её ширина.
#
# Все шаги 1–8 основной части выполняются полностью; расчёты — в метрической проекции
# EPSG:32640 (UTM 40N, Уфа).

# %%
import json
import math
import sys
from collections import Counter
from pathlib import Path

NOTEBOOK_DIR = Path("/home/jovyan/work/labs/lab04")
if not NOTEBOOK_DIR.exists():
    NOTEBOOK_DIR = Path.cwd()
UTILS_DIR = NOTEBOOK_DIR.parent / "notebooks"
if not UTILS_DIR.exists():
    UTILS_DIR = Path("/home/jovyan/work/labs/notebooks")
sys.path.insert(0, str(UTILS_DIR))

import geopandas as gpd
import h3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.patches import Circle, Ellipse
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde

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

OUT = Path(DATA_DIR) / "lab04"
OUT.mkdir(parents=True, exist_ok=True)
FIG_DIR = NOTEBOOK_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)
print("DATA_DIR:", DATA_DIR)
print("OUT     :", OUT)
print("scipy:", have("scipy"), "| h3:", have("h3"), "| duckdb:", have("duckdb"))

# %% [markdown]
# ## Шаг 1. Данные и метрическая проекция (параметры варианта 4)

# %%
SEED = 4
N_POINTS = 8000
CLUSTERS = 4
KDE_H_M = [200, 800, 3000]
GRID_STEP_M = 1000
NSIM = 99
NSIM_VARIANTS = [19, 99, 199]
CITY_CRS_PROJ = "EPSG:32640"

pts_ll = demo_points(n=N_POINTS, seed=SEED, clusters=CLUSTERS)
pts_m = pts_ll.to_crs(CITY_CRS_PROJ)
XY = np.column_stack([pts_m.geometry.x.to_numpy(), pts_m.geometry.y.to_numpy()])

minx, miny, maxx, maxy = pts_m.total_bounds
width_km = (maxx - minx) / 1000
height_km = (maxy - miny) / 1000
print(f"точек: {len(pts_m)} | CRS: {pts_m.crs.to_epsg()}")
print(f"область (bbox): {width_km:.1f} × {height_km:.1f} км")
print("колонки:", list(pts_m.columns))
print(f"групп: {pts_m['group'].nunique()} | категорий: {pts_m['category'].nunique()}")
checkpoint("данные переведены в метры EPSG:32640",
           pts_m.crs.to_epsg() == 32640 and (maxx - minx) > 10000)

# %% [markdown]
# ## Шаг 2. Описательные статистики и радиальный разрез
#
# Среднее, медиана, стандартное отклонение и асимметрия для `revenue` и `visits`;
# медианы по кольцам расстояния от среднего центра.

# %%
def mean_center(XY_arr, weights=None):
    if weights is None:
        return XY_arr.mean(axis=0)
    w = np.asarray(weights, dtype=float)
    return (XY_arr * w[:, None]).sum(axis=0) / w.sum()


def median_center(XY_arr, tol=1e-7, max_iter=1000):
    """Взвешенный медианный центр: итерации Вейсфельда."""
    point = XY_arr.mean(axis=0)
    for _ in range(max_iter):
        diff = XY_arr - point
        dist = np.hypot(diff[:, 0], diff[:, 1])
        dist = np.maximum(dist, 1e-9)
        w = 1.0 / dist
        new_point = (XY_arr * w[:, None]).sum(axis=0) / w.sum()
        if np.hypot(*(new_point - point)) < tol:
            point = new_point
            break
        point = new_point
    return point


desc = pd.DataFrame(
    {
        col: {
            "mean": pts_m[col].mean(),
            "median": pts_m[col].median(),
            "std": pts_m[col].std(ddof=0),
            "skew": pts_m[col].skew(),
        }
        for col in ["revenue", "visits"]
    }
).T
print("Описательные статистики:")
print(desc.round(2).to_string())

C_MEAN = mean_center(XY)
dist_km = np.hypot(XY[:, 0] - C_MEAN[0], XY[:, 1] - C_MEAN[1]) / 1000.0
pts_m["dist_km"] = dist_km
pts_m["ring"] = pd.cut(
    pts_m["dist_km"], bins=[0, 2, 5, 10, 20, np.inf],
    labels=["0-2 км", "2-5 км", "5-10 км", "10-20 км", ">20 км"],
)
rings = pts_m.groupby("ring", observed=False).agg(
    n=("revenue", "size"),
    revenue_mediana=("revenue", "median"),
    visits_mediana=("visits", "median"),
)
print("\nРадиальный разрез (от среднего центра):")
print(rings.round(1).to_string())
checkpoint("описательные статистики и радиальный разрез посчитаны", len(rings) > 0)

# %% [markdown]
# ## Шаг 3. Центрография
#
# Средний, взвешенный (по `revenue`) и медианный центры; стандартное расстояние;
# эллипс стандартных отклонений (полуоси, отношение, азимут главной оси).

# %%
def standard_distance(XY_arr, center=None):
    c = XY_arr.mean(axis=0) if center is None else center
    return float(np.sqrt(np.mean(((XY_arr - c) ** 2).sum(axis=1))))


def std_dev_ellipse(XY_arr):
    centered = XY_arr - XY_arr.mean(axis=0)
    n = len(XY_arr)
    cov = centered.T @ centered / n
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    semi_major = float(np.sqrt(eigvals[0]))
    semi_minor = float(np.sqrt(eigvals[1]))
    angle_from_x = math.degrees(math.atan2(eigvecs[1, 0], eigvecs[0, 0]))
    azimuth_from_north = (90.0 - angle_from_x) % 180.0
    return {
        "semi_major": semi_major,
        "semi_minor": semi_minor,
        "ratio": semi_major / semi_minor,
        "angle_x_deg": angle_from_x,
        "azimuth_deg": azimuth_from_north,
    }


W = pts_m["revenue"].to_numpy(dtype=float)
C_WMEAN = mean_center(XY, W)
C_MED = median_center(XY)
SD = standard_distance(XY, C_MEAN)
ELL = std_dev_ellipse(XY)

off_w = float(np.hypot(*(C_WMEAN - C_MEAN)))
off_med = float(np.hypot(*(C_MED - C_MEAN)))
sum_mean = float(np.hypot(XY[:, 0] - C_MEAN[0], XY[:, 1] - C_MEAN[1]).sum())
sum_med = float(np.hypot(XY[:, 0] - C_MED[0], XY[:, 1] - C_MED[1]).sum())

print(f"средний центр      : {C_MEAN.round(1)}")
print(f"взвешенный (revenue): {C_WMEAN.round(1)} | смещение от среднего {off_w:.0f} м")
print(f"медианный центр    : {C_MED.round(1)} | смещение от среднего {off_med:.0f} м")
print(f"стандартное расстояние SD: {SD:.0f} м")
print(f"эллипс: полуоси {ELL['semi_major']:.0f} и {ELL['semi_minor']:.0f} м, "
      f"отношение {ELL['ratio']:.2f}, азимут главной оси {ELL['azimuth_deg']:.0f}°")
print(f"сумма расстояний до среднего центра  : {sum_mean / 1000:.1f} тыс. км")
print(f"сумма расстояний до медианного центра: {sum_med / 1000:.1f} тыс. км")
checkpoint("медианный центр не хуже среднего по сумме расстояний", sum_med <= sum_mean + 1e-6)

# %% [markdown]
# ## Шаг 4. Расстояние до ближайшего соседа и индекс R
#
# Три окна наблюдения: прямоугольник (bbox), выпуклая оболочка, bbox + 5 км.

# %%
tree = cKDTree(XY)
d2, _ = tree.query(XY, k=2)
NND = d2[:, 1]
mean_nnd = float(NND.mean())

bbox_poly = shapely.geometry.box(minx, miny, maxx, maxy)
hull_poly = pts_m.geometry.union_all().convex_hull
bbox5_poly = shapely.geometry.box(minx - 5000, miny - 5000, maxx + 5000, maxy + 5000)

n = len(XY)
windows = {
    "прямоугольник (bbox)": bbox_poly,
    "выпуклая оболочка": hull_poly,
    "прямоугольник + 5 км": bbox5_poly,
}
rows_r = []
for name, poly in windows.items():
    area = poly.area
    d_exp = 0.5 * math.sqrt(area / n)
    R = mean_nnd / d_exp
    se = 0.26136 * math.sqrt(area) / n
    z = (mean_nnd - d_exp) / se
    rows_r.append({"окно": name, "площадь_км2": round(area / 1e6, 1), "d_exp_м": round(d_exp, 1),
                   "R": round(R, 3), "z": round(z, 1)})
nnd_df = pd.DataFrame(rows_r)
print(f"среднее расстояние до ближайшего соседа: {mean_nnd:.1f} м")
print(nnd_df.to_string(index=False))
checkpoint("индекс R < 1 во всех окнах", bool((nnd_df["R"] < 1).all()))

# %% [markdown]
# ## Шаг 5. Функция G и проверка на случайность (+ пункт варианта 4: NSIM 19/99/199)
#
# Наблюдённая `G(r)` сравнивается с симуляционной оболочкой (CSR — равномерные точки
# в выпуклой оболочке). Для варианта 4 считаем оболочки на вложенных подвыборках
# из 19, 99 и 199 симуляций и измеряем ширину оболочки.

# %%
R_GRID = np.linspace(100.0, 3000.0, 40)


def g_func(dists, grid):
    d = np.sort(np.asarray(dists, dtype=float))
    return np.searchsorted(d, grid, side="right") / len(d)


def sample_csr(n_points, rng, hull_geom, bounds):
    bx0, by0, bx1, by1 = bounds
    chunks = []
    total = 0
    while total < n_points:
        m = max((n_points - total) * 2, 1000)
        xs = rng.uniform(bx0, bx1, m)
        ys = rng.uniform(by0, by1, m)
        keep = shapely.contains_xy(hull_geom, xs, ys)
        acc = np.column_stack([xs[keep], ys[keep]])
        if len(acc):
            take = acc[: n_points - total]
            chunks.append(take)
            total += len(take)
    return np.vstack(chunks)[:n_points]


G_OBS = g_func(NND, R_GRID)
max_nsim = max(NSIM_VARIANTS + [NSIM])
sim_G = np.empty((max_nsim, len(R_GRID)))
hull_bounds = hull_poly.bounds
for s in range(max_nsim):
    rng = np.random.default_rng(SEED + 1000 + s)
    sim_xy = sample_csr(len(XY), rng, hull_poly, hull_bounds)
    sim_d2, _ = cKDTree(sim_xy).query(sim_xy, k=2)
    sim_G[s] = g_func(sim_d2[:, 1], R_GRID)

# пункт варианта 4: оболочки при NSIM = 19, 99, 199
nsim_rows = []
env_store = {}
for nsim in NSIM_VARIANTS:
    lo, hi = np.percentile(sim_G[:nsim], [2.5, 97.5], axis=0)
    env_store[nsim] = (lo, hi)
    idx100 = int(np.argmin(np.abs(R_GRID - 100.0)))
    above = G_OBS > hi
    below = G_OBS < lo
    nsim_rows.append({
        "NSIM": nsim,
        "средняя_ширина_оболочки": round(float(np.mean(hi - lo)), 4),
        "ширина_при_r100": round(float(hi[idx100] - lo[idx100]), 4),
        "точек_выше_оболочки": int(above.sum()),
        "точек_ниже_оболочки": int(below.sum()),
    })
nsim_df = pd.DataFrame(nsim_rows)
G_LO_MAIN, G_HI_MAIN = env_store[NSIM]
idx100 = int(np.argmin(np.abs(R_GRID - 100.0)))
print(f"G(100 м): наблюдённое {G_OBS[idx100]:.3f}, оболочка NSIM={NSIM} "
      f"[{G_LO_MAIN[idx100]:.3f}; {G_HI_MAIN[idx100]:.3f}]")
print(f"наблюдённая кривая выше оболочки на {int((G_OBS > G_HI_MAIN).sum())} из {len(R_GRID)} значений r")
print("\nПункт варианта 4 — влияние числа симуляций NSIM на ширину оболочки G:")
print(nsim_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 5))
colors = {19: "#d62728", 99: "#1f77b4", 199: "#2ca02c"}
for nsim in NSIM_VARIANTS:
    lo, hi = env_store[nsim]
    ax.fill_between(R_GRID, lo, hi, color=colors[nsim], alpha=0.15, label=f"оболочка NSIM={nsim}")
    ax.plot(R_GRID, lo, color=colors[nsim], lw=0.8)
    ax.plot(R_GRID, hi, color=colors[nsim], lw=0.8)
ax.plot(R_GRID, G_OBS, color="black", lw=2, label="наблюдённая G(r)")
ax.set_xlabel("Порог расстояния r, м")
ax.set_ylabel("G(r) — доля точек с ближайшим соседом ≤ r")
ax.set_title(f"Функция G и оболочки CSR (N={N_POINTS}, SEED={SEED})")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.text(0.01, 0.01, "Источник: собственный расчёт; симуляции CSR в выпуклой оболочке", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_5_g_function.png", dpi=120)
fig.savefig(FIG_DIR / "fig_5_g_function.png", dpi=120)
plt.close(fig)

checkpoint("для функции G наблюдается выход за оболочку CSR", bool((G_OBS > G_HI_MAIN).any()))
checkpoint("оболочка G при r=100 растёт с NSIM (приближается к 95%-й оболочке)",
           float(nsim_df.loc[nsim_df["NSIM"] == 199, "ширина_при_r100"].iloc[0])
           > float(nsim_df.loc[nsim_df["NSIM"] == 19, "ширина_при_r100"].iloc[0]))

# %% [markdown]
# ## Шаг 6. Плотность: KDE с разной шириной ядра
#
# Карты для `h` = 200, 800, 3000 м и `h` по правилу Скотта; общая цветовая шкала.

# %%
std_iso = float(np.sqrt(0.5 * (np.var(XY[:, 0]) + np.var(XY[:, 1]))))
kde_default = gaussian_kde(XY.T)
H_SCOTT = float(kde_default.factor * std_iso)
H_LIST = list(KDE_H_M) + [H_SCOTT]
print(f"std_iso: {std_iso:.0f} м | коэффициент Скотта: {kde_default.factor:.4f} | h_Скотт: {H_SCOTT:.0f} м")

pad = 1000.0
gx = np.linspace(minx - pad, maxx + pad, 110)
gy = np.linspace(miny - pad, maxy + pad, 110)
XX, YY = np.meshgrid(gx, gy)
positions = np.vstack([XX.ravel(), YY.ravel()])

kde_maps = {}
for h in H_LIST:
    kde = gaussian_kde(XY.T, bw_method=h / std_iso)
    # gaussian_kde возвращает плотность вероятности на м²; умножаем на число точек и 1e6 (км²)
    dens = kde(positions).reshape(XX.shape) * len(XY) * 1e6
    kde_maps[h] = dens
vmax = max(float(m.max()) for m in kde_maps.values())
print("h, м | макс плотность, точек/км² | средняя плотность")
for h in H_LIST:
    print(f"{h:6.0f} | {kde_maps[h].max():10.1f} | {kde_maps[h].mean():10.1f}")

fig, axes = plt.subplots(2, 2, figsize=(11, 10))
extent = [(gx.min() - minx) / 1000, (gx.max() - minx) / 1000,
          (gy.min() - miny) / 1000, (gy.max() - miny) / 1000]
im_last = None
for ax, h in zip(axes.ravel(), H_LIST):
    im_last = ax.imshow(kde_maps[h], origin="lower", extent=extent, vmin=0, vmax=vmax,
                        cmap="magma", aspect="equal")
    ax.scatter((XY[:, 0] - minx) / 1000, (XY[:, 1] - miny) / 1000, s=0.3, color="white", alpha=0.15)
    label = f"{h:.0f} м" + (" (Скотт)" if abs(h - H_SCOTT) < 1e-6 else "")
    ax.set_title(f"KDE, h = {label}")
    ax.set_xlabel("x от bbox, км")
    ax.set_ylabel("y от bbox, км")
fig.colorbar(im_last, ax=axes.ravel().tolist(), shrink=0.8, label="Плотность, точек/км²")
fig.suptitle(f"KDE с разной шириной ядра (N={N_POINTS}, SEED={SEED})", y=0.98)
fig.savefig(OUT / "fig_2_kde.png", dpi=120, bbox_inches="tight")
fig.savefig(FIG_DIR / "fig_2_kde.png", dpi=120, bbox_inches="tight")
plt.close(fig)
checkpoint("карты KDE построены (3 ширины + Скотт)", len(kde_maps) == 4)

# %% [markdown]
# ## Шаг 7. Агрегация на сетке и MAUP
#
# Эффект масштаба (шаг 500, 1000, 2000 м), эффект зонирования (сдвиги на полшага),
# агрегация H3 r8.

# %%
def grid_counts(XY_arr, step, shift=(0.0, 0.0)):
    x_origin = minx + shift[0] * step
    y_origin = miny + shift[1] * step
    ix = np.floor((XY_arr[:, 0] - x_origin) / step).astype(int)
    iy = np.floor((XY_arr[:, 1] - y_origin) / step).astype(int)
    ix0, iy0 = ix.min(), iy.min()
    ix = ix - ix0
    iy = iy - iy0
    counts = np.zeros((iy.max() + 1, ix.max() + 1), dtype=int)
    np.add.at(counts, (iy, ix), 1)
    meta = {"ix0": int(ix0), "iy0": int(iy0), "x_origin": x_origin, "y_origin": y_origin,
            "step": step}
    return counts, meta


def grid_summary(counts):
    mean = float(counts.mean())
    var = float(counts.var())
    return {
        "ячеек_всего": int(counts.size),
        "занятых": int((counts > 0).sum()),
        "среднее": round(mean, 2),
        "VMR": round(var / mean, 2) if mean > 0 else float("nan"),
        "максимум": int(counts.max()),
    }


def densest_cell_center(counts, meta):
    iy, ix = np.unravel_index(int(np.argmax(counts)), counts.shape)
    abs_ix = meta["ix0"] + ix
    abs_iy = meta["iy0"] + iy
    cx = meta["x_origin"] + (abs_ix + 0.5) * meta["step"]
    cy = meta["y_origin"] + (abs_iy + 0.5) * meta["step"]
    return (cx - minx) / 1000.0, (cy - miny) / 1000.0


maup_rows = []
print("Эффект масштаба (шаг сетки):")
for step in (GRID_STEP_M // 2, GRID_STEP_M, 2 * GRID_STEP_M):
    counts, meta = grid_counts(XY, step)
    s = grid_summary(counts)
    cx, cy = densest_cell_center(counts, meta)
    maup_rows.append({"тип": "масштаб", "шаг_м": step, "сдвиг_x": 0.0, "сдвиг_y": 0.0,
                      **s, "центр_макс_x_км": round(cx, 2), "центр_макс_y_км": round(cy, 2)})
    print(f"  шаг {step:5d} м: ячеек {s['ячеек_всего']}, занятых {s['занятых']}, "
          f"среднее {s['среднее']}, VMR {s['VMR']}, максимум {s['максимум']}")

print("\nЭффект зонирования (шаг 1000 м, сдвиги на полшага):")
shift_values = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]
shift_vmrs, shift_maxs, shift_centers = [], [], []
fig, ax_maup = plt.subplots(1, 2, figsize=(12, 5))
for sx, sy in shift_values:
    counts, meta = grid_counts(XY, GRID_STEP_M, shift=(sx, sy))
    s = grid_summary(counts)
    cx, cy = densest_cell_center(counts, meta)
    maup_rows.append({"тип": "сдвиг", "шаг_м": GRID_STEP_M, "сдвиг_x": sx, "сдвиг_y": sy,
                      **s, "центр_макс_x_км": round(cx, 2), "центр_макс_y_км": round(cy, 2)})
    shift_vmrs.append(s["VMR"])
    shift_maxs.append(s["максимум"])
    shift_centers.append((round(cx, 2), round(cy, 2)))
    print(f"  сдвиг ({sx:.1f}, {sy:.1f}): VMR {s['VMR']}, максимум {s['максимум']}, "
          f"центр макс. ячейки ({cx:.2f}; {cy:.2f}) км")

print(f"\nдиапазон VMR при сдвигах: {min(shift_vmrs)}–{max(shift_vmrs)}; "
      f"максимум точек: {min(shift_maxs)}–{max(shift_maxs)}")
print("центры самой заполненной ячейки:", shift_centers)

# карта агрегации шага 1000 м и график VMR от шага
counts0, meta0 = grid_counts(XY, GRID_STEP_M)
im = ax_maup[0].imshow(counts0, origin="lower", cmap="viridis")
ax_maup[0].set_title(f"Число точек в ячейках, шаг {GRID_STEP_M} м")
ax_maup[0].set_xlabel("индекс ячейки по x")
ax_maup[0].set_ylabel("индекс ячейки по y")
fig.colorbar(im, ax=ax_maup[0], label="точек в ячейке")
scale_steps = [500, 1000, 2000]
scale_vmr = [row["VMR"] for row in maup_rows if row["тип"] == "масштаб"]
ax_maup[1].plot(scale_steps, scale_vmr, marker="o")
ax_maup[1].set_xlabel("Шаг сетки, м")
ax_maup[1].set_ylabel("VMR (дисперсия / среднее)")
ax_maup[1].set_title("Эффект масштаба MAUP")
ax_maup[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_3_grid_maup.png", dpi=120)
fig.savefig(FIG_DIR / "fig_3_grid_maup.png", dpi=120)
plt.close(fig)

maup_df = pd.DataFrame(maup_rows)
maup_df.to_csv(OUT / "maup_summary.csv", index=False)

# --- H3 r8 ---
lat = pts_ll.geometry.y.to_numpy()
lon = pts_ll.geometry.x.to_numpy()
h3_cells = [h3.latlng_to_cell(float(la), float(lo), 8) for la, lo in zip(lat, lon)]
h3_counts = Counter(h3_cells)
h3_areas = [h3.cell_area(c, unit="km^2") for c in h3_counts]
print(f"\nH3 r8: занятых ячеек {len(h3_counts)} | средняя площадь {np.mean(h3_areas):.2f} км² | "
      f"максимум {max(h3_counts.values())} точек")
checkpoint("MAUP: VMR растёт с шагом сетки", scale_vmr[0] < scale_vmr[1] < scale_vmr[2])
checkpoint("H3 агрегация выполнена", len(h3_counts) > 0)

# %% [markdown]
# ## Шаг 8. Нормирование на площадь и население
#
# Сырой счётчик, плотность на км² и интенсивность на 1000 жителей по 144 районам.

# %%
districts = demo_polygons(12, 12, seed=SEED).to_crs(CITY_CRS_PROJ)
districts["area_km2"] = districts.geometry.area / 1e6
joined = gpd.sjoin(pts_m[["geometry"]], districts[["id", "geometry"]], how="inner", predicate="within")
counts_district = joined.groupby("id").size()
dz = districts[["id", "population", "area_km2", "geometry"]].copy()
dz["n"] = dz["id"].map(counts_district).fillna(0).astype(int)
dz["density_km2"] = dz["n"] / dz["area_km2"]
dz["per_1000"] = 1000.0 * dz["n"] / dz["population"]

inside = int(dz["n"].sum())
print(f"точек внутри районов: {inside} из {len(pts_m)}")
print(f"площади районов: {dz['area_km2'].min():.2f}–{dz['area_km2'].max():.2f} км²")

cols_top = ["id", "population", "n", "density_km2", "per_1000"]
top_n = dz.sort_values("n", ascending=False).head(5)[cols_top].reset_index(drop=True)
top_dens = dz.sort_values("density_km2", ascending=False).head(5)[cols_top].reset_index(drop=True)
top_per = dz.sort_values("per_1000", ascending=False).head(5)[cols_top].reset_index(drop=True)
print("\nТоп-5 по сырому счётчику:")
print(top_n.round(1).to_string(index=False))
print("\nТоп-5 по плотности на км²:")
print(top_dens.round(1).to_string(index=False))
print("\nТоп-5 по интенсивности на 1000 жителей:")
print(top_per.round(1).to_string(index=False))
same_top = list(top_n["id"]) == list(top_dens["id"])
print("топ-5 по счётчику и плотности совпадают:", same_top)

leader = top_per.iloc[0]
print(f"\nПример лидера по интенсивности: {leader['id']} — население {int(leader['population'])}, "
      f"точек {int(leader['n'])}, {leader['per_1000']:.1f} на 1000 жителей")
dz.drop(columns="geometry").to_csv(OUT / "districts_stats.csv", index=False)

# картограммы трёх показателей
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col, title in zip(
    axes,
    ["n", "density_km2", "per_1000"],
    ["Сырой счётчик, точек", "Плотность, точек/км²", "Интенсивность, на 1000 жителей"],
):
    dz.plot(column=col, ax=ax, legend=True, cmap="YlOrRd", edgecolor="grey", linewidth=0.3,
            legend_kwds={"shrink": 0.8})
    ax.set_title(title)
    ax.set_axis_off()
fig.suptitle(f"Районы: три способа нормировки (N={N_POINTS}, SEED={SEED})")
fig.tight_layout()
fig.savefig(OUT / "fig_4_districts.png", dpi=120)
fig.savefig(FIG_DIR / "fig_4_districts.png", dpi=120)
plt.close(fig)

# карта центрографии: точки, центры, эллипс, стандартное расстояние
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter((XY[:, 0] - minx) / 1000, (XY[:, 1] - miny) / 1000, s=0.5, alpha=0.15, color="gray")
for c, label, color in (
    (C_MEAN, "средний центр", "tab:blue"),
    (C_WMEAN, f"взвешенный по revenue (+{off_w:.0f} м)", "tab:orange"),
    (C_MED, f"медианный (+{off_med:.0f} м)", "tab:red"),
):
    ax.scatter([(c[0] - minx) / 1000], [(c[1] - miny) / 1000], s=70, color=color, label=label, zorder=5)
ax.add_patch(Circle(((C_MEAN[0] - minx) / 1000, (C_MEAN[1] - miny) / 1000),
                    SD / 1000, fill=False, color="tab:blue", ls="--", label=f"SD = {SD:.0f} м"))
ax.add_patch(Ellipse(((C_MEAN[0] - minx) / 1000, (C_MEAN[1] - miny) / 1000),
                     2 * ELL["semi_major"] / 1000, 2 * ELL["semi_minor"] / 1000,
                     angle=ELL["angle_x_deg"], fill=False, color="green",
                     label=f"эллипс {ELL['semi_major']:.0f}×{ELL['semi_minor']:.0f} м"))
ax.set_xlabel("x от bbox, км")
ax.set_ylabel("y от bbox, км")
ax.set_aspect("equal")
ax.set_title(f"Центрография облака точек (N={N_POINTS}, SEED={SEED})")
ax.legend(fontsize=7, loc="upper right")
fig.text(0.01, 0.01, "Источник: собственные расчёты в EPSG:32640", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_1_centrography.png", dpi=120)
fig.savefig(FIG_DIR / "fig_1_centrography.png", dpi=120)
plt.close(fig)
checkpoint("нормирование на площадь и население посчитано", inside > 0 and dz["per_1000"].notna().all())

# %% [markdown]
# ## Выводы (ответы на вопросы шагов с числами варианта 4)

# %%
print("1) revenue: медиана информативнее среднего, т.к. распределение скошено вправо "
      f"(асимметрия {desc.loc['revenue','skew']:.2f}); среднее утягивают крупные точки.")
print(f"2) взвешенный центр по revenue смещён от среднего на {off_w:.0f} м в сторону высоких оборотов; "
      f"медианный — на {off_med:.0f} м и устойчивее к выбросам.")
print("3) R<1 во всех окнах: точки кластеризованы. Чем шире окно (bbox+5 км), тем меньше R "
      f"({nnd_df.loc[nnd_df['окно'].str.contains('\\+ 5', regex=True),'R'].iloc[0]}), т.к. d_exp растёт с площадью.")
print(f"4) G(r) выходит за оболочку CSR: на {int((G_OBS > G_HI_MAIN).sum())} из {len(R_GRID)} значений r; "
      f"G(100)={G_OBS[idx100]:.2f} против оболочки [{G_LO_MAIN[idx100]:.2f}; {G_HI_MAIN[idx100]:.2f}]. "
      "CSR отклонена, но это не доказывает конкретный механизм кластеризации (нужна модель застройки/спроса).")
print("5) Для выбора одной новой точки — карта KDE с малым h (внутренняя структура скоплений); "
      "для оценки покрытия города — большое h/Скотт (слияние скоплений).")
print("6) При сдвиге сетки на полшага VMR меняется слабо "
      f"({min(shift_vmrs)}–{max(shift_vmrs)}), максимум — {min(shift_maxs)}–{max(shift_maxs)}; "
      "смена масштаба меняет VMR в разы сильнее — эффект масштаба доминирует.")
print("7) Для распределения бригад — сырой счётчик (нагрузка); для оценки риска на жителя — "
      "интенсивность на 1000 жителей с порогом по населению/сглаживанием ставок.")
print(f"8) Вариант 4: ширина оболочки G при r=100 растёт и стабилизируется с ростом NSIM: "
      f"{nsim_df.iloc[0]['ширина_при_r100']} (19) → {nsim_df.iloc[1]['ширина_при_r100']} (99) → "
      f"{nsim_df.iloc[2]['ширина_при_r100']} (199); при 19 симуляциях 2.5/97.5-процентили "
      "фактически совпадают с крайними значениями выборки, оболочка грубее и уже; больше симуляций — "
      "устойчивее оценка 95%-й оболочки.")

# %% [markdown]
# ## Самопроверка

# %%
import os

figures = sorted(p.name for p in FIG_DIR.glob("*.png"))
print("рисунки:", figures)
checkpoint("сохранены maup_summary.csv и districts_stats.csv",
           (OUT / "maup_summary.csv").exists() and (OUT / "districts_stats.csv").exists())
checkpoint("построены все 5 рисунков", len(figures) >= 5)
ok = checkpoint_summary("ЛР4")
if not ok:
    print("Есть непройденные проверки — см. сводку выше.")
