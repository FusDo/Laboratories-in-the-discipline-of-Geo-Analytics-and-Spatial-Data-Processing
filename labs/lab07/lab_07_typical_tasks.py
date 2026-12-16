# %% [markdown]
# # Лабораторная работа 7. Типовые задачи геоаналитики: кластеризация, доступность, выбор местоположения
#
# **Курс:** Геоаналитика и обработка пространственных данных
#
# **Вариант 4 (N = 3, K = 10):** зарядные станции для электромобилей — 5 станций,
# порог доступности **15 минут на авто**; дополнительное требование — учесть ёмкость
# станции `S_j ∈ {2, 4, 8}` в 2SFCA и сравнить решения при разных ёмкостях.
# `SEED = 100 + V = 104`.
#
# Сквозной кейс: кластеризация (DBSCAN/HDBSCAN/KMeans) → горячие точки Getis-Ord Gi*
# на H3 → сетевой граф и изохроны → 2SFCA → MCLP/p-median → MCDA с чувствительностью
# весов → траектории.

# %%
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

NOTEBOOK_DIR = Path("/home/jovyan/work/labs/lab07")
if not NOTEBOOK_DIR.exists():
    NOTEBOOK_DIR = Path.cwd()
UTILS_DIR = NOTEBOOK_DIR.parent / "notebooks"
if not UTILS_DIR.exists():
    UTILS_DIR = Path("/home/jovyan/work/labs/notebooks")
sys.path.insert(0, str(UTILS_DIR))

import esda
import geopandas as gpd
import h3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import shapely
from libpysal.graph import Graph
from scipy.optimize import LinearConstraint, Bounds, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint, Point, Polygon
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from geolab_utils import (
    CITY_CRS_GEO,
    CITY_CRS_PROJ,
    DATA_DIR,
    checkpoint,
    checkpoint_summary,
    demo_grid,
    demo_points,
    demo_polygons,
    demo_trajectories,
    env_report,
    have,
    offline,
    reset_checkpoints,
)

reset_checkpoints()
checkpoint("geolab_utils импортирован")

OUT = Path(DATA_DIR) / "lab07"
OUT.mkdir(parents=True, exist_ok=True)
FIG_DIR = NOTEBOOK_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

print("--- окружение (шаг 0) ---")
env_report(extra=["osmnx", "networkx", "spopt", "movingpandas"])
print("offline:", offline())

# %% [markdown]
# ## Шаг 1. Точки и метрический контекст

# %%
VARIANT = 4
SEED = 100 + VARIANT  # 104
N_POINTS = 2500
THRESHOLD_MIN = 15  # вариант 4: 15 минут на авто
THRESHOLD_S = THRESHOLD_MIN * 60
N_NEW = 5
MIN_SAMPLES = 10
CAPACITIES = [2, 4, 8]
ALPHA = 0.05

pts_ll = demo_points(n=N_POINTS, seed=SEED)
pts_m = pts_ll.to_crs(CITY_CRS_PROJ)
XY = np.column_stack([pts_m.geometry.x.to_numpy(), pts_m.geometry.y.to_numpy()])
LL = np.radians(np.column_stack([pts_ll.geometry.y.to_numpy(), pts_ll.geometry.x.to_numpy()]))


def haversine_m(lat1, lon1, lat2, lon2):
    r = 6_371_000.0
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


rng = np.random.default_rng(SEED)
ii = rng.integers(0, len(XY), 1000)
jj = rng.integers(0, len(XY), 1000)
d_euc = np.hypot(XY[ii, 0] - XY[jj, 0], XY[ii, 1] - XY[jj, 1])
d_hav = haversine_m(LL[ii, 0], LL[ii, 1], LL[jj, 0], LL[jj, 1])
mask = d_euc > 100
rel_err = float(np.mean(np.abs(d_hav[mask] - d_euc[mask]) / d_hav[mask]))
print(f"XY.shape={XY.shape} | разброс X {np.ptp(XY[:,0])/1000:.1f} км, Y {np.ptp(XY[:,1])/1000:.1f} км")
print(f"средняя относительная ошибка проекция vs haversine: {100*rel_err:.3f} %")
checkpoint("точки в метрах EPSG:32640, ошибка проекции < 0.5%", XY.shape == (2500, 2) and rel_err < 0.005)

# %% [markdown]
# ## Шаг 2. k-dist график и подбор ε

# %%
nn = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(XY)
dists, _ = nn.kneighbors(XY)
kdist = np.sort(dists[:, -1])  # расстояние до 9-го соседа (k = minPts - 1)
x_norm = np.linspace(0, 1, len(kdist))
y_norm = (kdist - kdist.min()) / max(kdist.max() - kdist.min(), 1e-9)
chord = y_norm[0] + (y_norm[-1] - y_norm[0]) * x_norm
knee_idx = int(np.argmax(np.abs(y_norm - chord)))
EPS_M = float(kdist[knee_idx])
print(f"knee index: {knee_idx} из {len(kdist)} | eps = {EPS_M:.1f} м | "
      f"доля k-dist <= eps: {float((kdist <= EPS_M).mean()):.3f}")

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(np.arange(len(kdist)), kdist, lw=1.2)
ax.axhline(EPS_M, color="crimson", ls="--", label=f"eps={EPS_M:.0f} м (knee={knee_idx})")
ax.axvline(knee_idx, color="crimson", ls=":")
ax.set_xlabel("Точки, отсортированные по k-dist")
ax.set_ylabel("Расстояние до 9-го соседа, м")
ax.set_title(f"k-dist график (k={MIN_SAMPLES-1}, SEED={SEED})")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_0_kdist.png", dpi=110)
fig.savefig(FIG_DIR / "fig_0_kdist.png", dpi=110)
plt.close(fig)
checkpoint("ε подобрано по k-dist (knee)", EPS_M > 0)

# %% [markdown]
# ## Шаг 3. DBSCAN: проекция против haversine (+ контрпример с неверным ε)

# %%
db_proj = DBSCAN(eps=EPS_M, min_samples=MIN_SAMPLES).fit_predict(XY)
db_hav = DBSCAN(eps=EPS_M / 6_371_000, min_samples=MIN_SAMPLES,
                metric="haversine", algorithm="ball_tree").fit_predict(LL)


def cluster_summary(labels, name):
    n_cl = len(set(labels)) - (1 if -1 in labels else 0)
    noise = float((labels == -1).mean())
    return {"метод": name, "кластеров": n_cl, "доля_шума": round(noise, 3)}


ari_hav = adjusted_rand_score(db_proj, db_hav)
print(pd.DataFrame([cluster_summary(db_proj, "DBSCAN (проекция, м)"),
                    cluster_summary(db_hav, "DBSCAN (haversine, рад)")]).to_string(index=False))
print(f"ARI(проекция, haversine) = {ari_hav:.3f}")

counter_rows = []
for factor in (0.25, 0.5, 2.0, 4.0):
    lab = DBSCAN(eps=EPS_M * factor, min_samples=MIN_SAMPLES).fit_predict(XY)
    counter_rows.append({"eps_м": round(EPS_M * factor, 1), **cluster_summary(lab, f"eps×{factor}")})
print("\nКонтрпример: чувствительность DBSCAN к неверному ε:")
print(pd.DataFrame(counter_rows).drop(columns="метод").to_string(index=False))
checkpoint("ARI(проекция, haversine) > 0.95", ari_hav > 0.95)

# %% [markdown]
# ## Шаг 4. HDBSCAN и K-means

# %%
hdb_labels = HDBSCAN(min_cluster_size=25, min_samples=MIN_SAMPLES).fit_predict(XY)
n_cl_db = max(2, len(set(db_proj)) - (1 if -1 in db_proj else 0))
km_labels = KMeans(n_clusters=n_cl_db, n_init=10, random_state=SEED).fit_predict(XY)

alg_rows = []
for name, labels in (("DBSCAN", db_proj), ("HDBSCAN", hdb_labels), ("K-means", km_labels)):
    n_cl = len(set(labels)) - (1 if -1 in labels else 0)
    mask_ok = labels != -1
    sil = float(silhouette_score(XY[mask_ok], labels[mask_ok])) if len(set(labels[mask_ok])) > 1 else float("nan")
    sizes = pd.Series(labels[mask_ok]).value_counts()
    alg_rows.append({"метод": name, "кластеров": n_cl, "доля_шума": round(float((labels == -1).mean()), 3),
                     "силуэт_без_шума": round(sil, 3), "крупнейший_кластер": int(sizes.max())})
print(pd.DataFrame(alg_rows).to_string(index=False))
print(f"ARI(DBSCAN, HDBSCAN) = {adjusted_rand_score(db_proj, hdb_labels):.3f} | "
      f"ARI(DBSCAN, KMeans) = {adjusted_rand_score(db_proj, km_labels):.3f}")

pts_m["cluster_dbscan"] = db_proj
pts_m["cluster_hdbscan"] = hdb_labels
pts_m["cluster_kmeans"] = km_labels

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col, title in zip(axes, ["cluster_dbscan", "cluster_hdbscan", "cluster_kmeans"],
                          ["DBSCAN (проекция)", "HDBSCAN", f"K-means (k={n_cl_db})"]):
    cmap = plt.get_cmap("tab20")
    labs = pts_m[col].to_numpy()
    for lab in sorted(set(labs)):
        m = labs == lab
        ax.scatter(XY[m, 0] / 1000, XY[m, 1] / 1000, s=4, alpha=0.7,
                   color="lightgrey" if lab == -1 else cmap(lab % 20))
    ax.set_title(title)
    ax.set_xlabel("X, км (от 0 = xmin)")
fig.suptitle(f"Кластеризация точек (N={N_POINTS}, SEED={SEED})")
fig.tight_layout()
fig.savefig(OUT / "fig_1_clusters.png", dpi=110)
fig.savefig(FIG_DIR / "fig_1_clusters.png", dpi=110)
plt.close(fig)
checkpoint("DBSCAN, HDBSCAN и K-means обучены", len(db_proj) == len(XY) == len(hdb_labels) == len(km_labels))

# %% [markdown]
# ## Шаг 5. Устойчивость при bootstrap (B = 20, 80 %)

# %%
B = 20
rng_bs = np.random.default_rng(SEED + 7)
boot_rows = []
for name, labels_full, fit_fn in (
    ("DBSCAN", db_proj, lambda sub: DBSCAN(eps=EPS_M, min_samples=MIN_SAMPLES).fit_predict(sub)),
    ("HDBSCAN", hdb_labels, lambda sub: HDBSCAN(min_cluster_size=25, min_samples=MIN_SAMPLES).fit_predict(sub)),
):
    aris, ks = [], []
    for _ in range(B):
        idx = rng_bs.choice(len(XY), size=int(0.8 * len(XY)), replace=False)
        sub_labels = fit_fn(XY[idx])
        aris.append(adjusted_rand_score(labels_full[idx], sub_labels))
        ks.append(len(set(sub_labels)) - (1 if -1 in sub_labels else 0))
    boot_rows.append({"метод": name, "ARI_mean": round(float(np.mean(aris)), 3),
                      "ARI_std": round(float(np.std(aris)), 3), "кластеров_среднее": round(float(np.mean(ks)), 2)})
boot_df = pd.DataFrame(boot_rows)
print(boot_df.to_string(index=False))
checkpoint("bootstrap-устойчивость посчитана", len(boot_df) == 2)

# %% [markdown]
# ## Шаг 6. H3-агрегация и горячие точки Gi*

# %%
lat = pts_ll.geometry.y.to_numpy()
lon = pts_ll.geometry.x.to_numpy()
h3_cells = [h3.latlng_to_cell(float(la), float(lo), 8) for la, lo in zip(lat, lon)]
pts_tbl = pd.DataFrame({"h3": h3_cells, "revenue": pts_ll["revenue"].to_numpy(),
                        "visits": pts_ll["visits"].to_numpy(), "cluster": db_proj})
cells_agg = pts_tbl.groupby("h3").agg(revenue=("revenue", "sum"), n_points=("revenue", "size"),
                                      cluster_share=("cluster", lambda s: float((s >= 0).mean()))).reset_index()

cell_ids_all = cells_agg["h3"].tolist()
occupied = set(cell_ids_all)
neighbors = {}
for c in cell_ids_all:
    nb = [x for x in h3.grid_disk(c, 1) if x != c and x in occupied]
    if nb:
        neighbors[c] = nb
kept_cells = sorted(neighbors)
isolated = len(cell_ids_all) - len(kept_cells)
id2idx = {c: i for i, c in enumerate(kept_cells)}
rows_i, cols_i = [], []
for c in kept_cells:
    for nb in neighbors[c]:
        if c < nb:
            rows_i += [id2idx[c], id2idx[nb]]
            cols_i += [id2idx[nb], id2idx[c]]
adj_sparse = coo_matrix((np.ones(len(rows_i)), (rows_i, cols_i)), shape=(len(kept_cells),) * 2).tocsr()
g_h3 = Graph.from_sparse(adj_sparse, ids=kept_cells).transform("b")

cell_tbl = cells_agg.set_index("h3").loc[kept_cells].reset_index()
y_cell = cell_tbl["revenue"].to_numpy(dtype=float)
np.random.seed(SEED)
try:
    gi = esda.G_Local(y_cell, g_h3, star=True, permutations=9999, alternative="two-sided", seed=SEED)
except TypeError:
    gi = esda.G_Local(y_cell, g_h3, star=True, permutations=9999, seed=SEED)


def bh_fdr(pvalues, alpha=ALPHA):
    p = np.asarray(pvalues, dtype=float)
    n_p = len(p)
    order = np.argsort(p)
    ranked = p[order] * n_p / np.arange(1, n_p + 1)
    monotone = np.minimum.accumulate(ranked[::-1])[::-1]
    p_star = np.empty(n_p)
    p_star[order] = np.minimum(monotone, 1.0)
    return p_star <= alpha, p_star


p_gi = np.asarray(gi.p_sim)
zs_gi = np.asarray(gi.Zs)
sig = p_gi <= ALPHA
rej_fdr, p_star_gi = bh_fdr(p_gi)
hot = sig & (zs_gi > 0)
cold = sig & (zs_gi < 0)
hot_fdr = rej_fdr & (zs_gi > 0)
cold_fdr = rej_fdr & (zs_gi < 0)
print(f"H3 r8: ячеек всего {len(cell_ids_all)}, изолированных {isolated}, в проверке {len(kept_cells)}")
print(f"значимых до FDR: {int(sig.sum())} (hot {int(hot.sum())}, cold {int(cold.sum())}); "
      f"после FDR: {int(rej_fdr.sum())} (hot {int(hot_fdr.sum())}, cold {int(cold_fdr.sum())}); "
      f"сокращение {100 * (1 - rej_fdr.sum() / max(sig.sum(), 1)):.0f} %")
print(f"макс. G_i*(z) = {zs_gi.max():.2f} | мин. = {zs_gi.min():.2f}")

cell_tbl["gi_z"] = zs_gi
cell_tbl["p_sim"] = p_gi
cell_tbl["p_star"] = p_star_gi
cell_tbl["gi_class"] = np.where(hot_fdr, "hot", np.where(cold_fdr, "cold", "not_sig"))
hot_share = float(cell_tbl.loc[hot_fdr, "cluster_share"].mean()) if hot_fdr.any() else np.nan
other_share = float(cell_tbl.loc[~hot_fdr, "cluster_share"].mean())
print(f"доля точек в кластерах DBSCAN: hot-ячейки {hot_share:.2f} vs остальные {other_share:.2f} — "
      "кластеризация про плотность объектов, Gi* — про уровень показателя")

gdf_cells = demo_grid(8).set_crs(CITY_CRS_GEO)
gdf_cells = gdf_cells[gdf_cells["h3"].isin(cell_tbl["h3"])].copy()
gdf_cells = gdf_cells.merge(cell_tbl[["h3", "revenue", "n_points", "gi_class"]], on="h3", how="left")

fig, ax = plt.subplots(figsize=(9, 7))
colors_hot = {"hot": "#d62728", "cold": "#1f77b4", "not_sig": "#e0e0e0"}
gdf_cells.plot(color=gdf_cells["gi_class"].map(colors_hot), ax=ax, edgecolor="white", linewidth=0.3)
ax.set_title(f"Горячие точки Gi* на H3 r8, revenue (FDR alpha={ALPHA}, R=9999)")
ax.set_xlabel("Долгота")
ax.set_ylabel("Широта")
fig.text(0.01, 0.01, f"hot={int(hot_fdr.sum())}, cold={int(cold_fdr.sum())}; SEED={SEED}", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_2_hotspots.png", dpi=120)
fig.savefig(FIG_DIR / "fig_2_hotspots.png", dpi=120)
plt.close(fig)
checkpoint("G_i* посчитан, горячие/холодные ячейки выделены", int(rej_fdr.sum()) > 0)

# %% [markdown]
# ## Шаг 7. Дорожный граф (синтетическая решётка 40×40, шаг 600 м)

# %%
GRID_SIDE = 40
STEP_M = 600.0
center_x, center_y = float(XY[:, 0].mean()), float(XY[:, 1].mean())
G = nx.Graph()
node_xy = {}
for i in range(GRID_SIDE):
    for j in range(GRID_SIDE):
        nid = i * GRID_SIDE + j
        node_xy[nid] = (center_x + (i - GRID_SIDE / 2 + 0.5) * STEP_M,
                        center_y + (j - GRID_SIDE / 2 + 0.5) * STEP_M)
        G.add_node(nid, x=node_xy[nid][0], y=node_xy[nid][1])
rng_speed = np.random.default_rng(SEED + 11)
for i in range(GRID_SIDE):
    for j in range(GRID_SIDE):
        u = i * GRID_SIDE + j
        for di, dj in ((1, 0), (0, 1)):
            ii2, jj2 = i + di, j + dj
            if ii2 < GRID_SIDE and jj2 < GRID_SIDE:
                v = ii2 * GRID_SIDE + jj2
                speed_kmh = float(rng_speed.choice([30, 50, 70]))
                t_time = STEP_M / (speed_kmh * 1000.0 / 3600.0)
                G.add_edge(u, v, length=STEP_M, travel_time=t_time)

node_ids = np.arange(len(node_xy))
node_coords = np.array([node_xy[i] for i in node_ids])
tree_nodes = cKDTree(node_coords)
pdist_node, pnode = tree_nodes.query(XY)
in_cov_pts = pdist_node <= 500.0
outside_share = float((~in_cov_pts).mean())
print(f"вершин: {G.number_of_nodes()}, рёбер: {G.number_of_edges()}; атрибуты: length, travel_time")
print(f"точек вне покрытия графа (>500 м от вершины): {100 * outside_share:.1f} % "
      f"({int((~in_cov_pts).sum())} из {len(XY)})")
checkpoint("граф с атрибутами length и travel_time построен",
           all("travel_time" in d for _, _, d in G.edges(data=True)) and G.number_of_nodes() > 1000)

# %% [markdown]
# ## Шаг 8. Кратчайшие пути и изохроны

# %%
cov_idx = np.where(in_cov_pts)[0]
sample3 = [cov_idx[k] for k in (0, len(cov_idx) // 2, len(cov_idx) - 1)]
print("кратчайшие пути между 3 существующими точками (по времени):")
for a, b in ((0, 1), (1, 2)):
    u, v = int(pnode[sample3[a]]), int(pnode[sample3[b]])
    t_s = nx.shortest_path_length(G, u, v, weight="travel_time")
    d_m = nx.shortest_path_length(G, u, v, weight="length")
    print(f"  точка {sample3[a]} -> {sample3[b]}: {d_m/1000:.2f} км, {t_s/60:.1f} мин")

iso_start = int(pnode[cov_idx[0]])
iso_rows = []
iso_polys = {}
for T in (5, 10, 15):
    sub = nx.ego_graph(G, iso_start, radius=T * 60, distance="travel_time")
    pts_iso = np.array([node_xy[n] for n in sub.nodes])
    hull = MultiPoint(pts_iso).convex_hull if len(pts_iso) >= 3 else Point(pts_iso[0]).buffer(0)
    iso_polys[T] = hull
    iso_rows.append({"минут": T, "вершин_достижимо": sub.number_of_nodes(),
                     "площадь_оболочки_км2": round(hull.area / 1e6, 2)})
iso_df = pd.DataFrame(iso_rows)
print("\nИзохроны от существующей точки:")
print(iso_df.to_string(index=False))
checkpoint("площадь изохрон растёт с порогом времени",
           bool((iso_df["площадь_оболочки_км2"].diff().dropna() > 0).all()))

fig, ax = plt.subplots(figsize=(8, 8))
for u, v in G.edges():
    ax.plot([node_xy[u][0], node_xy[v][0]], [node_xy[u][1], node_xy[v][1]], color="#cccccc", lw=0.3)
for T, col in ((5, "tab:green"), (10, "tab:orange"), (15, "tab:red")):
    xh, yh = iso_polys[T].exterior.xy
    ax.plot(xh, yh, color=col, lw=2, label=f"изохрона {T} мин")
ax.scatter(XY[in_cov_pts, 0], XY[in_cov_pts, 1], s=1, color="steelblue", alpha=0.3)
xs0, ys0 = node_xy[iso_start]
ax.scatter([xs0], [ys0], s=50, color="black", zorder=5, label="стартовая точка")
ax.set_aspect("equal")
ax.set_title(f"Изохроны 5/10/15 мин (порог варианта 4 — {THRESHOLD_MIN} мин)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_3_isochrones.png", dpi=110)
fig.savefig(FIG_DIR / "fig_3_isochrones.png", dpi=110)
plt.close(fig)

# %% [markdown]
# ## Шаг 9. Метрики доступности и 2SFCA (учёт ёмкостей 2SFCA: вариант 4)

# %%
# Население H3-ячеек: перенос населения районов пропорционально площади пересечения
districts = demo_polygons(12, 12, seed=SEED).to_crs(CITY_CRS_PROJ)[["population", "geometry"]]
districts["d_area"] = districts.geometry.area
cells_proj = gdf_cells[["h3", "geometry"]].to_crs(CITY_CRS_PROJ).copy()
inter = gpd.overlay(cells_proj, districts[["population", "d_area", "geometry"]], how="intersection",
                    keep_geom_type=True)
inter["w"] = inter.geometry.area / inter["d_area"]
cell_pop = (inter.assign(part=inter["w"] * inter["population"]).groupby("h3")["part"].sum())
cells_proj["population"] = cells_proj["h3"].map(cell_pop).fillna(0.0)
cells_proj["area_km2"] = cells_proj.geometry.area / 1e6
centroids = cells_proj.geometry.centroid
c_xy = np.column_stack([centroids.x.to_numpy(), centroids.y.to_numpy()])
c_dist, c_node = tree_nodes.query(c_xy)
cells_proj["in_coverage"] = c_dist <= 500.0
print(f"ячеек H3: {len(cells_proj)}, в покрытии графа: {int(cells_proj['in_coverage'].sum())}, "
      f"население в покрытии: {int(cells_proj.loc[cells_proj['in_coverage'], 'population'].sum())}")

# существующие точки в покрытии и их ёмкости S_j in {2,4,8}
rng_cap = np.random.default_rng(SEED + 13)
pt_caps = rng_cap.choice(CAPACITIES, size=int(in_cov_pts.sum()), p=[0.5, 0.3, 0.2])
pt_nodes = pnode[in_cov_pts].astype(int)
n_nodes = G.number_of_nodes()
svc_count = np.bincount(pt_nodes, minlength=n_nodes).astype(float)
svc_cap_base = np.bincount(pt_nodes, weights=pt_caps, minlength=n_nodes)

# матрица времени: ячейки в покрытии x все вершины
cov_cells = cells_proj["in_coverage"].to_numpy()
cov_cell_nodes = c_node[cov_cells].astype(int)
unique_src = np.unique(cov_cell_nodes)
dist_cache = {}
for s in unique_src:
    d = nx.single_source_dijkstra_path_length(G, int(s), weight="travel_time")
    dist_cache[int(s)] = d
times_all = np.full((int(cov_cells.sum()), n_nodes), np.inf)
for row_i, s in enumerate(cov_cell_nodes):
    dd = dist_cache[int(s)]
    keys = np.fromiter(dd.keys(), dtype=int)
    vals = np.fromiter(dd.values(), dtype=float)
    times_all[row_i, keys] = vals

demand = cells_proj.loc[cov_cells, "population"].to_numpy(dtype=float)
svc_nodes = np.where(svc_count > 0)[0]
t_svc = times_all[:, svc_nodes]
within_svc = t_svc <= THRESHOLD_S
count_within = within_svc @ svc_count[svc_nodes]
min_time_min = t_svc.min(axis=1) / 60.0
print(f"медианное время до ближайшей точки: {np.nanmedian(min_time_min):.2f} мин; "
      f"ячеек без покрытия в {THRESHOLD_MIN} мин: {int((count_within == 0).sum())} "
      f"({100 * (count_within == 0).mean():.1f} %)")


def sfca(cap_by_node):
    svc = np.where(cap_by_node > 0)[0]
    t_sub = times_all[:, svc]
    within = t_sub <= THRESHOLD_S
    demand_sum = within.T @ demand
    R = cap_by_node[svc] / np.maximum(demand_sum, 1e-9)
    return within @ R


A_base = sfca(svc_cap_base)
A_uniform = {S: sfca(svc_count * S) for S in CAPACITIES}
cells_cov_tbl = cells_proj.loc[cov_cells, ["h3", "population", "area_km2"]].copy()
cells_cov_tbl["n_within"] = count_within.astype(int)
cells_cov_tbl["min_time_min"] = np.round(min_time_min, 2)
cells_cov_tbl["A_2sfca"] = A_base
print("\n2SFCA (ёмкости S_j ∈ {2,4,8} неоднородно, порог %.0f мин):" % THRESHOLD_MIN)
print(f"A_2sfca: min={A_base.min():.4f}, median={np.median(A_base):.4f}, max={A_base.max():.4f}")

# сравнение решений при разных ёмкостях: однородные 2/4/8 (масштабируют A) vs неоднородные
cap_rows = []
for S in CAPACITIES:
    A_u = A_uniform[S]
    top_def_u = cells_cov_tbl.assign(A=A_u).sort_values("A").head(10)["h3"].tolist()
    top_def_base = cells_cov_tbl.assign(A=A_base).sort_values("A").head(10)["h3"].tolist()
    cap_rows.append({"сценарий": f"все S_j={S}", "median_A": round(float(np.median(A_u)), 4),
                     "совпадение_топ10_дефицита_с_базовым": len(set(top_def_u) & set(top_def_base))})
cap_rows.append({"сценарий": "неоднородные 2/4/8 (база)", "median_A": round(float(np.median(A_base)), 4),
                 "совпадение_топ10_дефицита_с_базовым": 10})
cap_df = pd.DataFrame(cap_rows)
print("\nСравнение сценариев ёмкости в 2SFCA:")
print(cap_df.to_string(index=False))
print("однородное масштабирование S_j умножает A_i на константу → ранжирование ячеек не меняется; "
      "решение меняет пространственное распределение ёмкостей (разные S_j у станций)")

print("\nТоп-10 дефицитных ячеек (низкий 2SFCA, высокое население):")
deficit_tbl = cells_cov_tbl.sort_values(["A_2sfca", "population"], ascending=[True, False]).head(10)
print(deficit_tbl.round(4).to_string(index=False))

gdf_map = cells_proj[cov_cells].copy()
gdf_map["A_2sfca"] = A_base
fig, ax = plt.subplots(figsize=(9, 7))
gdf_map.to_crs(CITY_CRS_GEO).plot(column="A_2sfca", scheme="Quantiles", k=5, cmap="viridis",
                                  legend=True, ax=ax, edgecolor="none")
pts_in = gpd.GeoSeries(gpd.points_from_xy(XY[in_cov_pts, 0], XY[in_cov_pts, 1]), crs=CITY_CRS_PROJ).to_crs(CITY_CRS_GEO)
pts_in.plot(color="red", markersize=1.5, ax=ax, alpha=0.4)
ax.set_title(f"2SFCA (порог {THRESHOLD_MIN} мин, ёмкости 2/4/8), квинтили")
fig.text(0.01, 0.01, f"SEED={SEED}; красные точки — существующие станции", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_4_accessibility.png", dpi=110)
fig.savefig(FIG_DIR / "fig_4_accessibility.png", dpi=110)
plt.close(fig)
checkpoint("2SFCA и метрики доступности посчитаны для сценариев ёмкостей", len(cap_df) == 4)

# %% [markdown]
# ## Шаг 10. Кандидаты и оптимизация размещения (MCLP, p-median)

# %%
pts_xy_all = XY
tree_pts_all = cKDTree(pts_xy_all)
pop = cells_proj.loc[cov_cells, "population"].to_numpy(dtype=float)
deficit_score = pop * (1.0 / (A_base + 1e-3))
cand_nodes = []
# 1) центроиды ячеек с максимальным дефицитом (только прошедшие фильтр 800 м)
for cell_idx in np.argsort(deficit_score)[::-1]:
    node = int(cov_cell_nodes[cell_idx])
    if node in cand_nodes:
        continue
    if tree_pts_all.query(node_coords[node])[0] < 800.0:
        continue
    cand_nodes.append(node)
    if len(cand_nodes) >= 20:
        break
# 2) случайные перекрёстки/вершины, не ближе 800 м к существующим точкам
rng_cand = np.random.default_rng(SEED + 17)
for node in rng_cand.permutation(n_nodes):
    if len(cand_nodes) >= 38:
        break
    if int(node) in cand_nodes:
        continue
    xy = node_coords[int(node)]
    if tree_pts_all.query(xy)[0] >= 800.0:
        cand_nodes.append(int(node))
cand_nodes = np.array(cand_nodes[:40], dtype=int)
m_cand = len(cand_nodes)
cand_coords = node_coords[cand_nodes]
cand_time = times_all[:, cand_nodes]
cand_cover = cand_time <= THRESHOLD_S
cand_d_existing = tree_pts_all.query(cand_coords)[0]
print(f"кандидатов после фильтра (>=800 м от существующих): {m_cand}")


def weighted_avg_time(selected_idx):
    if len(selected_idx) == 0:
        return float("inf")
    best = cand_time[:, selected_idx].min(axis=1)
    return float(np.sum(pop * np.where(np.isfinite(best), best, 1e6)) / pop.sum())


# --- MCLP ---
def greedy_mclp(m_idx, p):
    chosen = []
    covered = np.zeros(cand_time.shape[0], dtype=bool)
    total = pop.sum()
    for _ in range(p):
        best_i, best_gain = None, -1.0
        for j in range(len(m_idx)):
            cand = m_idx[j]
            new_cov = covered | cand_cover[:, cand]
            gain = float(pop[new_cov].sum())
            if gain > best_gain:
                best_i, best_gain = j, gain
        cand = m_idx[best_i]
        chosen.append(cand)
        covered |= cand_cover[:, cand]
    return chosen, float(pop[covered].sum() / total)


all_idx = list(range(m_cand))
mclp_greedy, mclp_greedy_cov = greedy_mclp(all_idx, N_NEW)
print(f"MCLP жадный: покрыто {100 * mclp_greedy_cov:.1f} % взвешенного спроса; "
      f"кандидаты {[f'C{i:02d}' for i in mclp_greedy]}")

# точное MCLP через MILP (HiGHS)
mclp_exact = None
try:
    n_dem = cand_time.shape[0]
    n_vars = m_cand + n_dem  # y_j, z_i
    c_obj = np.concatenate([np.zeros(m_cand), -pop])
    # ограничения: z_i - sum_{j in N_i} y_j <= 0
    con_rows, con_cols, con_vals = [], [], []
    for i in range(n_dem):
        con_rows.append(i); con_cols.append(m_cand + i); con_vals.append(1.0)
        for j in np.where(cand_cover[i])[0]:
            con_rows.append(i); con_cols.append(int(j)); con_vals.append(-1.0)
    n_cov_row = con_rows[-1] if con_rows else 0
    A_cov = coo_matrix((con_vals, (con_rows, con_cols)), shape=(n_dem, n_vars)).tocsr()
    # sum y_j = p
    A_sum = coo_matrix((np.ones(m_cand), (np.zeros(m_cand, dtype=int), np.arange(m_cand))), shape=(1, n_vars)).tocsr()
    constraints = [
        LinearConstraint(A_cov, lb=-np.inf, ub=0.0),
        LinearConstraint(A_sum, lb=N_NEW, ub=N_NEW),
    ]
    res = milp(c=c_obj, integrality=np.ones(n_vars), bounds=Bounds(0, 1), constraints=constraints,
               options={"time_limit": 25})
    if res.x is not None:
        y = res.x[:m_cand]
        mclp_exact = list(np.where(y > 0.5)[0])
        edge_covered = np.any(cand_cover[:, mclp_exact], axis=1)
        exact_cov = float(pop[edge_covered].sum() / pop.sum())
        print(f"MCLP MILP: покрыто {100 * exact_cov:.1f} %; кандидаты {[f'C{i:02d}' for i in mclp_exact]}; "
              f"разрыв жадного {100 * (exact_cov - mclp_greedy_cov):.1f} п.п.")
except Exception as exc:  # noqa: BLE001
    print("MCLP MILP недоступно:", type(exc).__name__, str(exc)[:150])


# --- p-median ---
def greedy_pmedian(m_idx, p):
    chosen = []
    best_t = np.full(cand_time.shape[0], np.inf)
    for _ in range(p):
        best_j, best_val = None, np.inf
        for cand in m_idx:
            if cand in chosen:
                continue
            new_t = np.minimum(best_t, cand_time[:, cand])
            val = float(np.sum(pop * np.where(np.isfinite(new_t), new_t, 1e6)))
            if val < best_val:
                best_val, best_j = val, cand
        chosen.append(best_j)
        best_t = np.minimum(best_t, cand_time[:, best_j])
    return chosen, float(np.sum(pop * np.where(np.isfinite(best_t), best_t, 1e6)) / pop.sum())


def interchange(m_idx, chosen):
    chosen = list(chosen)
    cur = weighted_avg_time(chosen)
    improved = True
    while improved:
        improved = False
        for pos in range(len(chosen)):
            for cand in m_idx:
                if cand in chosen:
                    continue
                trial = chosen.copy()
                trial[pos] = cand
                val = weighted_avg_time(trial)
                if val < cur - 1e-9:
                    chosen, cur, improved = trial, val, True
    return chosen, cur


pm_greedy, pm_greedy_avg = greedy_pmedian(all_idx, N_NEW)
pm_inter, pm_inter_avg = interchange(all_idx, pm_greedy)
print(f"\np-median жадный: средневзвешенное время {pm_greedy_avg/60:.2f} мин; "
      f"после interchange: {pm_inter_avg/60:.2f} мин; кандидаты {[f'C{i:02d}' for i in pm_inter]}")

# малая контрольная задача: p=3 из 10 кандидатов, полный перебор
small_idx = all_idx[:10]
best_mclp_val, best_mclp_set = -1.0, None
best_pm_val, best_pm_set = np.inf, None
for combo in combinations(small_idx, 3):
    cov = np.any(cand_cover[:, list(combo)], axis=1)
    val_cov = float(pop[cov].sum())
    if val_cov > best_mclp_val:
        best_mclp_val, best_mclp_set = val_cov, combo
    tmin = cand_time[:, list(combo)].min(axis=1)
    val_pm = float(np.sum(pop * np.where(np.isfinite(tmin), tmin, 1e6)) / pop.sum())
    if val_pm < best_pm_val:
        best_pm_val, best_pm_set = val_pm, combo
gm_set, gm_cov = greedy_mclp(small_idx, 3)
gp_set, gp_avg = greedy_pmedian(small_idx, 3)
gap_mclp = 100 * (best_mclp_val / pop.sum() - gm_cov)
gap_pm = 100 * (gp_avg - best_pm_val) / best_pm_val
print(f"малая задача (p=3 из 10): MCLP перебор {100*best_mclp_val/pop.sum():.1f} % vs жадный {100*gm_cov:.1f} % "
      f"(разрыв {gap_mclp:.2f} п.п.); p-median перебор {best_pm_val/60:.2f} мин vs жадный "
      f"{gp_avg/60:.2f} мин (разрыв {gap_pm:.2f} %)")
checkpoint("MCLP покрывает не менее 60 % взвешенного спроса", mclp_greedy_cov >= 0.60)

# %% [markdown]
# ## Шаг 11. MCDA-скоринг, чувствительность весов и экспорт площадок

# %%
raw = np.zeros((m_cand, 5))
for j in range(m_cand):
    within = cand_cover[:, j]
    pop_cov = float(pop[within].sum())
    deficit_crit = float(np.sum(pop[within] * (1.0 / (A_base[within] + 1e-4))))
    near_pts = tree_pts_all.query_ball_point(cand_coords[j], 1500.0)
    visits_pot = float(np.sum(pts_ll["visits"].to_numpy()[near_pts])) if near_pts else 0.0
    center_d = float(np.hypot(cand_coords[j, 0] - center_x, cand_coords[j, 1] - center_y))
    rental_cost = 1.0 / (1.0 + center_d / 3000.0) + 0.1 * math.sin(j * 1.7) ** 2
    cannib_risk = math.exp(-(cand_d_existing[j] - 800.0) / 1500.0)
    raw[j] = [pop_cov, deficit_crit, visits_pot, rental_cost, cannib_risk]

directions = np.array([1, 1, 1, -1, -1])  # 1 — больше лучше, -1 — меньше лучше
norm = np.zeros_like(raw)
for k in range(raw.shape[1]):
    col = raw[:, k]
    if col.max() - col.min() < 1e-12:
        norm[:, k] = 0.0
    else:
        z = (col - col.min()) / (col.max() - col.min())
        norm[:, k] = z if directions[k] == 1 else 1.0 - z

base_weights = np.array([0.30, 0.25, 0.20, 0.15, 0.10])
base_score = norm @ base_weights
order = np.argsort(base_score)[::-1]
rank = np.empty(m_cand, dtype=int)
rank[order] = np.arange(1, m_cand + 1)

rng_w = np.random.default_rng(SEED + 23)
w_samples = rng_w.dirichlet(base_weights * 30.0, size=500)
score_samples = norm @ w_samples.T
top5_samples = np.argsort(score_samples, axis=0)[-5:, :]
freq_top5 = np.array([(top5_samples == j).any(axis=0).mean() for j in range(m_cand)])

mcda_tbl = pd.DataFrame({
    "cand_id": [f"C{i:02d}" for i in range(m_cand)],
    "score": base_score.round(3), "rank": rank, "freq_top5": freq_top5.round(3),
    "covered_pop": raw[:, 0].round(1), "visits_pot": raw[:, 2].round(0),
    "rental_cost": raw[:, 3].round(3), "cannib_risk": raw[:, 4].round(3),
})
mcda_tbl = mcda_tbl.sort_values("rank")
print("MCDA-топ-10 (базовые веса 0.30/0.25/0.20/0.15/0.10, 500 сценариев Дирихле):")
print(mcda_tbl.head(10).to_string(index=False))
robust_ids = set(mcda_tbl.loc[(mcda_tbl["rank"] <= 5) & (mcda_tbl["freq_top5"] >= 0.8), "cand_id"])
print("робастные кандидаты (rank<=5 и частота>=0.8):", sorted(robust_ids))

selected_idx = order[:5].tolist()
selected_gdf = gpd.GeoDataFrame({
    "candidate_id": [f"C{i:02d}" for i in selected_idx],
    "node_id": cand_nodes[selected_idx],
    "score": base_score[selected_idx].round(4),
    "rank": rank[selected_idx],
    "freq_top5": freq_top5[selected_idx].round(3),
    "covered_pop": raw[selected_idx, 0].round(1),
    "visits_potential": raw[selected_idx, 2].round(1),
    "rental_cost": raw[selected_idx, 3].round(4),
    "cannibalization_risk": raw[selected_idx, 4].round(4),
    "robust": [f"C{i:02d}" in robust_ids for i in selected_idx],
}, geometry=[Point(*cand_coords[i]) for i in selected_idx], crs=CITY_CRS_PROJ)
selected_wgs = selected_gdf.to_crs(CITY_CRS_GEO)
out_geojson = OUT / "site_selection_result.geojson"
selected_wgs.to_file(out_geojson, driver="GeoJSON")
mcda_tbl.to_csv(OUT / "mcda_candidates.csv", index=False)
print("\nВыбранные 5 площадок:")
print(selected_gdf.drop(columns="geometry").to_string(index=False))
print("GeoJSON сохранён:", out_geojson)
checkpoint("выбрано ровно 5 площадок, GeoJSON сохранён",
           len(selected_gdf) == 5 and out_geojson.exists())

# %% [markdown]
# ## Шаг 12. Траектории и детекция стоянок

# %%
traj = demo_trajectories(n_tracks=30, n_points=200, seed=SEED).to_crs(CITY_CRS_PROJ)
traj = traj.sort_values(["track_id", "point_id"]).reset_index(drop=True)

track_rows = []
all_true, all_pred = [], []
for tid, grp in traj.groupby("track_id"):
    xs = grp.geometry.x.to_numpy()
    ys = grp.geometry.y.to_numpy()
    step_d = np.hypot(np.diff(xs), np.diff(ys))
    speed = step_d / 15.0
    is_stop = grp["is_stop"].to_numpy(dtype=bool)
    pred = np.zeros(len(grp), dtype=bool)
    win = 9
    for start in range(0, len(grp) - win + 1):
        wx = xs[start:start + win]
        wy = ys[start:start + win]
        cx_, cy_ = wx.mean(), wy.mean()
        radius = float(np.max(np.hypot(wx - cx_, wy - cy_)))
        if radius < 40.0:
            pred[start:start + win] = True
    all_true.append(is_stop)
    all_pred.append(pred)
    track_rows.append({
        "track_id": tid, "длина_км": round(float(step_d.sum() / 1000), 2),
        "длительность_мин": round((len(grp) - 1) * 15 / 60, 1),
        "средняя_скорость_мс": round(float(speed.mean()), 2),
        "макс_скорость_мс": round(float(speed.max()), 2),
        "доля_в_стоянках": round(float(is_stop.mean()), 3),
    })
track_df = pd.DataFrame(track_rows)
all_true = np.concatenate(all_true)
all_pred = np.concatenate(all_pred)
tp = int((all_true & all_pred).sum())
fp = int((~all_true & all_pred).sum())
fn = int((all_true & ~all_pred).sum())
precision = tp / max(tp + fp, 1)
recall = tp / max(tp + fn, 1)
print("Метрики треков (средние по 30 трекам):")
print(track_df.drop(columns="track_id").mean().round(2).to_string())
print(f"детекция стоянок (окно 9×15с, радиус <40 м): precision={precision:.2f}, recall={recall:.2f} "
      f"(TP={tp}, FP={fp}, FN={fn})")

# карта одного трека
tid0 = 0
g0 = traj[traj["track_id"] == tid0]
xs0 = g0.geometry.x.to_numpy(); ys0 = g0.geometry.y.to_numpy()
pred0 = all_pred[:len(g0)] if tid0 == 0 else None
fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(xs0 / 1000, ys0 / 1000, color="#888888", lw=0.8, zorder=1)
ax.scatter(xs0[g0["is_stop"].to_numpy()] / 1000, ys0[g0["is_stop"].to_numpy()] / 1000,
           s=16, color="tab:red", label="эталонные стоянки")
ax.scatter(xs0[pred0] / 1000, ys0[pred0] / 1000, s=8, facecolors="none", edgecolors="tab:blue",
           label="детектированные стоянки")
ax.set_xlabel("X, км")
ax.set_ylabel("Y, км")
ax.set_title(f"Трек {tid0}: стоянки (шаг 15 с, окно 120 с)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_5_track.png", dpi=110)
fig.savefig(FIG_DIR / "fig_5_track.png", dpi=110)
plt.close(fig)
checkpoint("детекция стоянок precision и recall >= 0.6", precision >= 0.6 and recall >= 0.6)

# %% [markdown]
# ## Шаг 13. Сводка и самопроверка

# %%
summary = pd.DataFrame([
    {"блок": "кластеризация", "показатель": "DBSCAN кластеров/шум", "значение": f"{alg_rows[0]['кластеров']} / {alg_rows[0]['доля_шума']}"},
    {"блок": "кластеризация", "показатель": "ARI проекция vs haversine", "значение": round(ari_hav, 3)},
    {"блок": "кластеризация", "показатель": "bootstrap ARI DBSCAN/HDBSCAN", "значение": f"{boot_df.iloc[0]['ARI_mean']} / {boot_df.iloc[1]['ARI_mean']}"},
    {"блок": "горячие точки", "показатель": "значимых до/после FDR", "значение": f"{int(sig.sum())} / {int(rej_fdr.sum())}"},
    {"блок": "доступность", "показатель": f"изохрона {THRESHOLD_MIN} мин, км2", "значение": float(iso_df.loc[iso_df['минут'] == THRESHOLD_MIN, 'площадь_оболочки_км2'].iloc[0])},
    {"блок": "доступность", "показатель": "медиана A_2SFCA", "значение": round(float(np.median(A_base)), 4)},
    {"блок": "размещение", "показатель": "MCLP жадный, % спроса", "значение": round(100 * mclp_greedy_cov, 1)},
    {"блок": "размещение", "показатель": "p-median avg, мин", "значение": round(pm_inter_avg / 60, 2)},
    {"блок": "MCDA", "показатель": "робастных из топ-5", "значение": len(robust_ids)},
    {"блок": "траектории", "показатель": "precision/recall стоянок", "значение": f"{precision:.2f}/{recall:.2f}"},
])
summary.to_csv(OUT / "lab07_summary.csv", index=False)
print(summary.to_string(index=False))

figs = sorted(p.name for p in FIG_DIR.glob("*.png"))
print("\nрисунки:", figs)
checkpoint("метки кластеров сохранены", "cluster_dbscan" in pts_m.columns and "cluster_hdbscan" in pts_m.columns)
checkpoint("набор горячих точек непустой", int(hot_fdr.sum()) > 0)
checkpoint("файл результата site_selection_result.geojson на диске", out_geojson.exists())
checkpoint("сценарии ёмкостей 2SFCA (2/4/8) посчитаны", set(A_uniform.keys()) == set(CAPACITIES))
checkpoint("построены все 6 рисунков", len(figs) >= 6)
ok = checkpoint_summary("ЛР7")
if not ok:
    print("Есть непройденные проверки — см. сводку выше.")
