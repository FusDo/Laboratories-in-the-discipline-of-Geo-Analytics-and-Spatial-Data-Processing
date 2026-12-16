# %% [markdown]
# # Лабораторная работа 8. Геоаналитический дашборд: Streamlit + DuckDB + deck.gl
#
# **Курс:** Геоаналитика и обработка пространственных данных
#
# **Вариант 4 (N = 3, K = 10):** Городская мобильность (треки) — число поездок, средняя
# скорость, доля стоянок; разрез OD-пары H3 × час; слой `ArcLayer` для OD-потоков с
# порогом по числу поездок. `SEED = 200 + V = 204`.
#
# Ноутбук-прототип: подключение к `mart.duckdb`, параметризованные запросы, сравнение
# схем классификации, график k-анонимности и замер «предагрегаты против на лету».
# Само приложение — `labs/dashboard/app.py`, витрина — `labs/dashboard/data_prep.py`.

# %%
import json
import sys
import time
from pathlib import Path

NOTEBOOK_DIR = Path("/home/jovyan/work/labs/lab08")
if not NOTEBOOK_DIR.exists():
    NOTEBOOK_DIR = Path.cwd()
UTILS_DIR = Path("/home/jovyan/work/labs/notebooks")
if not UTILS_DIR.exists():
    UTILS_DIR = NOTEBOOK_DIR.parent / "notebooks"
sys.path.insert(0, str(UTILS_DIR))

import duckdb
import geopandas as gpd
import h3
import mapclassify as mc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from geolab_utils import DATA_DIR, checkpoint, checkpoint_summary, reset_checkpoints

reset_checkpoints()
checkpoint("geolab_utils импортирован")

MART = Path(DATA_DIR) / "mart"
OUT = Path(DATA_DIR) / "lab08"
OUT.mkdir(parents=True, exist_ok=True)
FIG_DIR = NOTEBOOK_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

meta = json.loads((MART / "meta.json").read_text(encoding="utf-8"))
print("витрина:", MART)
print("файлы:", meta["files"])
print("фактов:", meta["n_facts"], "| треков:", meta["n_tracks"], "| OD-потоков:", meta["n_od_flows"])
print("k-анонимность k =", meta["k_anon"], "| seed =", meta["seed"])
checkpoint("витрина mart и meta.json на месте", (MART / "mart.duckdb").exists() and (MART / "meta.json").exists())

sup_df = pd.DataFrame(meta["suppression"]).T[
    ["cells", "groups", "suppressed_groups", "suppressed_group_share",
     "points_suppressed_share", "cells_fully_suppressed"]]
print("\nПодавление по k-анонимности:")
print(sup_df.to_string())
print("сходимость r8:", meta["convergence"])
checkpoint("сходимость агрегата с фактами проверена", bool(meta["convergence"]["matches_suppression_share"]))

# %% [markdown]
# ## Подключение к DuckDB и параметризованные запросы

# %%
con = duckdb.connect(str(MART / "mart.duckdb"), read_only=True)
con.execute(f"SET GLOBAL file_search_path = '{MART.as_posix()}'")
SPATIAL_OK = False
try:
    con.execute("LOAD spatial")
    SPATIAL_OK = True
except Exception as exc:  # noqa: BLE001
    print("spatial не загружен (offline fallback):", type(exc).__name__)
print("DuckDB:", con.execute("SELECT version()").fetchone()[0], "| spatial:", SPATIAL_OK)

DATES = meta["dates"]
CATS = tuple(meta["categories"])
K = int(meta["k_anon"])
d0, d1 = DATES[0], DATES[-1]
where = "date BETWEEN ? AND ? AND hour BETWEEN ? AND ? AND category IN (SELECT unnest(?))"
base_params = [d0, d1, 0, 23, list(CATS)]


def timed(sql, params, label, repeats=5):
    times, rows = [], 0
    for _ in range(repeats):
        cur = con.cursor()
        t0 = time.perf_counter()
        df = cur.execute(sql, params).df()
        times.append((time.perf_counter() - t0) * 1000)
        cur.close()
        rows = len(df)
    return df, {"запрос": label, "медиана_мс": round(float(np.median(times)), 2), "строк": rows}


Q_SQL = {
    "KPI (предагрегат/факты)": (
        "SELECT count(DISTINCT track_id) AS trips, count(*) AS points, avg(speed_mps) AS avg_speed, "
        "avg(CASE WHEN is_stop THEN 1.0 ELSE 0.0 END) AS stop_share FROM facts WHERE " + where,
        base_params,
    ),
    "H3 r8 агрегат (agg_h3, k-анон)": (
        "SELECT h3, sum(n_points) AS n_points, sum(avg_speed*n_points)/sum(n_points) AS avg_speed "
        "FROM agg_h3 WHERE res = ? AND " + where +
        " GROUP BY h3 HAVING sum(n_points) >= ?", [8, *base_params, K],
    ),
    "динамика по дням": (
        "SELECT date, count(DISTINCT track_id) AS trips, avg(speed_mps) AS avg_speed "
        "FROM facts WHERE " + where + " GROUP BY date ORDER BY date", base_params,
    ),
    "категории": (
        "SELECT category, count(*) AS points, avg(speed_mps) AS avg_speed FROM facts WHERE " +
        where + " GROUP BY category ORDER BY category", base_params,
    ),
    "OD-потоки (H3 r5 × час)": (
        "SELECT origin_h3, dest_h3, sum(trips) AS trips FROM agg_od WHERE hour BETWEEN ? AND ? "
        "AND category IN (SELECT unnest(?)) GROUP BY origin_h3, dest_h3 ORDER BY trips DESC LIMIT 100",
        [0, 23, list(CATS)],
    ),
    "H3 r8 «на лету» по facts": (
        "SELECT h3_r8 AS h3, count(*) AS n_points FROM facts WHERE " + where +
        " GROUP BY h3_r8 HAVING count(*) >= ?", [*base_params, K],
    ),
}
query_rows = []
results = {}
for label, (sql, params) in Q_SQL.items():
    df, row = timed(sql, params, label)
    query_rows.append(row)
    results[label] = df
    print(f"{label:35s} {row['медиана_мс']:8.2f} мс | строк {row['строк']}")
qdf = pd.DataFrame(query_rows)
qdf.to_csv(OUT / "query_benchmark.csv", index=False)
checkpoint("все 6 запросов вернули результат", all(r["строк"] > 0 for r in query_rows))
print("\nKPI:", results["KPI (предагрегат/факты)"].round(3).to_dict("records")[0])

# детали по одной ячейке (drill-down)
cell0 = results["H3 r8 агрегат (agg_h3, k-анон)"].sort_values("n_points", ascending=False)["h3"].iloc[0]
det = con.execute(
    "SELECT fact_id, track_id, timestamp, category, speed_mps, is_stop FROM facts "
    "WHERE h3_r8 = ? AND date BETWEEN ? AND ? LIMIT 20", [cell0, d0, d1]).df()
print(f"\nдетали ячейки {cell0}: первых строк {len(det)}; порог k={K} "
      f"({'доступно' if len(det) >= K else 'заблокировано'})")

# %% [markdown]
# ## Сравнение схем классификации (H3 r8, число наблюдений) и график k-анонимности

# %%
cells = results["H3 r8 агрегат (agg_h3, k-анон)"].copy()
vals = cells["n_points"].to_numpy(float)
scheme_rows = []
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, scheme in zip(axes, ["Quantiles", "NaturalBreaks", "EqualInterval"]):
    cl = getattr(mc, scheme)(vals, k=5)
    cells["cls"] = np.clip(np.asarray(cl.yb), 0, 4)
    counts = cells["cls"].value_counts().sort_index().reindex(range(5), fill_value=0).tolist()
    scheme_rows.append({"схема": scheme, "верхние_границы": [round(float(b), 1) for b in cl.bins],
                        "ячеек_в_классах": counts})
    # карта ячеек H3 (полигоны)
    polys = []
    for row in cells.itertuples(index=False):
        boundary = h3.cell_to_boundary(row.h3)
        polys.append(Polygon([(lon, lat) for lat, lon in boundary]))
    gmap = gpd.GeoDataFrame(cells, geometry=polys, crs="EPSG:4326")
    gmap.plot(column="cls", cmap="YlGnBu", ax=ax, edgecolor="white", linewidth=0.2, vmin=0, vmax=4)
    ax.set_title(f"{scheme}\nграницы: {[round(float(b), 0) for b in cl.bins]}")
    ax.set_axis_off()
scheme_df = pd.DataFrame(scheme_rows)
print(scheme_df.to_string(index=False))
fig.suptitle(f"Три схемы классификации: наблюдений в ячейках H3 r8 (n={len(cells)})")
fig.tight_layout()
fig.savefig(OUT / "fig_1_classification.png", dpi=110)
fig.savefig(FIG_DIR / "fig_1_classification.png", dpi=110)
plt.close(fig)
checkpoint("сравнены 3 схемы классификации", len(scheme_df) == 3 and sum(scheme_df["ячеек_в_классах"].iloc[0]) == len(cells))

res_list = [7, 8, 9]
sup_share = [meta["suppression"][str(r)]["suppressed_group_share"] for r in res_list]
lost_share = [meta["suppression"][str(r)]["points_suppressed_share"] for r in res_list]
fig, ax = plt.subplots(figsize=(7, 4.5))
xpos = np.arange(len(res_list))
ax.bar(xpos - 0.18, sup_share, width=0.35, label="доля подавленных групп", color="#d95f02")
ax.bar(xpos + 0.18, lost_share, width=0.35, label="доля потерянных точек", color="#1b9e77")
ax.set_xticks(xpos)
ax.set_xticklabels([f"H3 r{r}" for r in res_list])
ax.set_ylabel("Доля")
ax.set_title("k-анонимность k=5: разрешение H3 → подавление")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
for i, (a, b) in enumerate(zip(sup_share, lost_share)):
    ax.text(i - 0.18, a + 0.01, f"{100*a:.1f}%", ha="center", fontsize=8)
    ax.text(i + 0.18, b + 0.01, f"{100*b:.1f}%", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig_2_suppression.png", dpi=110)
fig.savefig(FIG_DIR / "fig_2_suppression.png", dpi=110)
plt.close(fig)
print("\nПодавление:", {r: (round(100 * s, 1), round(100 * l, 1)) for r, s, l in zip(res_list, sup_share, lost_share)})
checkpoint("график k-анонимности построен", len(sup_share) == 3)

# %% [markdown]
# ## Производительность: предагрегат против «на лету» (медиана 5 повторов)

# %%
perf_rows = []
for label in ("H3 r8 агрегат (agg_h3, k-анон)", "H3 r8 «на лету» по facts"):
    sql, params = Q_SQL[label]
    _, row = timed(sql, params, label, repeats=7)
    perf_rows.append(row)
perf_df = pd.DataFrame(perf_rows)
speedup = perf_df["медиана_мс"].iloc[1] / max(perf_df["медиана_мс"].iloc[0], 1e-6)
print(perf_df.to_string(index=False))
print(f"ускорение предагрегата: ×{speedup:.2f}")
perf_df.to_csv(OUT / "preagg_vs_live.csv", index=False)

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["agg_h3 (предагрегат)", "facts (на лету)"], perf_df["медиана_мс"], color=["#2c7fb8", "#d95f02"])
ax.set_ylabel("Медиана времени, мс")
ax.set_title(f"Предагрегат vs «на лету» (H3 r8, ×{speedup:.2f})")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_3_performance.png", dpi=110)
fig.savefig(FIG_DIR / "fig_3_performance.png", dpi=110)
plt.close(fig)
checkpoint("замер производительности выполнен (7 повторов)", len(perf_df) == 2)

# %% [markdown]
# ## Самопроверка

# %%
figs = sorted(p.name for p in FIG_DIR.glob("*.png"))
print("рисунки:", figs)
print("SQL-запросы:", list(Q_SQL.keys()))
checkpoint("сохранены query_benchmark.csv и preagg_vs_live.csv",
           (OUT / "query_benchmark.csv").exists() and (OUT / "preagg_vs_live.csv").exists())
checkpoint("построены 3 рисунка", len(figs) >= 3)
ok = checkpoint_summary("ЛР8")
if not ok:
    print("Есть непройденные проверки — см. сводку выше.")
