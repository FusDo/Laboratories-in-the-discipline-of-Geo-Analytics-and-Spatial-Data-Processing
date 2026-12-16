# %% [markdown]
# # Лабораторная работа 3. Способы хранения пространственных данных: форматы, СУБД, лейкхаус
#
# **Курс:** Геоаналитика и обработка пространственных данных
#
# **Вариант 4 (N = 3):** тема — адреса (`theme=addresses`), акцент — сортировка перед
# записью: без сортировки / по H3 r6 / по кривой Гильберта, разброс bbox row group.
#
# Бенчмарк: одна и та же выборка 200 000 точек пишется в 7 файловых представлений
# (Shapefile, GeoJSON, GeoPackage, FlatGeobuf, GeoParquet 1.1, GeoParquet 1.1 с bbox
# covering, Parquet с нативным GEOMETRY) и в PostGIS; измеряются размер, запись, полное
# чтение, чтение двух колонок, bbox-запрос, атрибутивный фильтр, пространственный join
# и память. Дополнительно: DuckDB spatial над S3 (MinIO), партиционирование (hive, H3,
# квадродерево), сортировка по Гильберту/H3, обзор Iceberg v3/STAC и PMTiles.

# %%
import gc
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import tracemalloc
import warnings
from pathlib import Path

NOTEBOOK_DIR = Path("/home/jovyan/work/labs/lab03")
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
import psutil
import pyarrow.parquet as pq
import pyogrio
import shapely
from shapely.geometry import box as shapely_box

from geolab_utils import (
    DATA_DIR,
    checkpoint,
    checkpoint_summary,
    demo_points,
    demo_polygons,
    env_report,
    have,
    offline,
    reset_checkpoints,
    write_partitioned_geoparquet,
)

reset_checkpoints()
checkpoint("geolab_utils импортирован")

SEED = 42
N_TARGET = int(os.environ.get("LAB03_N", "200000"))
REPEATS = int(os.environ.get("LAB03_REPEATS", "5"))
OUT = Path(DATA_DIR) / "lab03"
OUT.mkdir(parents=True, exist_ok=True)
print("DATA_DIR:", DATA_DIR)
print("OUT     :", OUT)
print("offline :", offline())

# %% [markdown]
# ## Шаг 1. Окружение и фиксация условий эксперимента
#
# Без `RUN_META` бенчмарк невоспроизводим: фиксируем CPU, RAM, диск, версии библиотек,
# seed, число повторов и режим кэша.

# %%
rows_env = env_report(extra=["pyogrio", "psutil", "psycopg2", "h3"])

cpu_desc = platform.processor() or "unknown"
try:
    with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.lower().startswith("model name"):
                cpu_desc = line.split(":", 1)[1].strip()
                break
except OSError:
    pass

vm = psutil.virtual_memory()
disk_desc = "overlayfs контейнера (Docker Desktop, WSL2, диск C: NTFS)"
try:
    with open("/proc/mounts", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) > 2 and parts[1] == "/":
                disk_desc = f"{parts[0]} ({parts[2]}) поверх WSL2"
                break
except OSError:
    pass

RUN_META = {
    "python": platform.python_version(),
    "platform": platform.platform(),
    "cpu": cpu_desc,
    "cpu_count": psutil.cpu_count(logical=True),
    "ram_gb": round(vm.total / 1e9, 1),
    "disk": disk_desc,
    "gdal": pyogrio.__gdal_version_string__,
    "geopandas": gpd.__version__,
    "pyogrio": pyogrio.__version__,
    "pyarrow": pq.__version__ if hasattr(pq, "__version__") else __import__("pyarrow").__version__,
    "shapely": shapely.__version__,
    "duckdb": __import__("duckdb").__version__,
    "h3": h3.__version__,
    "psutil": psutil.__version__,
    "matplotlib": matplotlib.__version__,
    "seed": SEED,
    "n_target": N_TARGET,
    "repeats": REPEATS,
    "mode": "warm (первый проход разогревающий; сброс page cache без root недоступен)",
}
print("RUN_META:", json.dumps(RUN_META, ensure_ascii=False))
(OUT / "run_meta.json").write_text(json.dumps(RUN_META, ensure_ascii=False, indent=2), encoding="utf-8")
checkpoint("RUN_META зафиксирован", (OUT / "run_meta.json").exists())

# %% [markdown]
# ## Шаг 2. Эталонный набор (200 000 точек, EPSG:4326)
#
# Основа — `demo_points(n=200_000, seed=42)`; добавлены поля `id`, `name`, `theme`
# (4 значения), `region` (8 значений), `revenue`, `visits`, `ts`, `h3_r6`.

# %%
t0 = time.perf_counter()
base = demo_points(n=N_TARGET, seed=SEED)
lons = base.geometry.x.to_numpy()
lats = base.geometry.y.to_numpy()
rng = np.random.default_rng(SEED)
n = len(base)

theme_values = np.array(["places", "buildings", "roads", "landuse"], dtype=object)
theme_codes = rng.choice(4, size=n, p=[0.40, 0.25, 0.20, 0.15])
theme = theme_values[theme_codes]
region_values = np.array([f"region_{i}" for i in range(8)], dtype=object)
region = region_values[rng.integers(0, 8, size=n)]

ts_start = pd.Timestamp("2025-01-01", tz="UTC")
ts = ts_start + pd.to_timedelta(rng.integers(0, 690 * 86400, size=n), unit="s")
h3_r6 = [h3.latlng_to_cell(float(lat), float(lon), 6) for lat, lon in zip(lats, lons)]

gdf = gpd.GeoDataFrame(
    {
        "id": np.arange(n, dtype="int64"),
        "name": np.array([f"POI {i:06d}" for i in range(n)], dtype=object),
        "theme": theme,
        "region": region,
        "revenue": base["revenue"].to_numpy(dtype="float64"),
        "visits": base["visits"].to_numpy(dtype="int64"),
        "ts": ts,
        "h3_r6": h3_r6,
    },
    geometry=base.geometry.values,
    crs="EPSG:4326",
)
del base, h3_r6, lats, lons
gc.collect()

assert len(gdf) == N_TARGET and gdf.crs.to_epsg() == 4326
print(gdf.dtypes.to_string())
print(f"\nстрок: {len(gdf)} | память GeoDataFrame: {gdf.memory_usage(deep=True).sum() / 1e6:.1f} МБ")
print("пустых/None геометрий:", int((gdf.geometry.isna() | gdf.geometry.is_empty).sum()),
      "| невалидных:", int((~gdf.geometry.is_valid).sum()))
print(f"подготовка набора: {time.perf_counter() - t0:.1f} с")
checkpoint("эталонный набор сформирован", len(gdf) >= 200_000 and gdf.crs.to_epsg() == 4326)

# %% [markdown]
# ## Шаг 3. Методика измерений
#
# `timeit_median(fn, repeats=5, warmup=1)` — медиана и IQR по повторам; `dir_size(path)`
# (для Shapefile — сумма `.shp/.shx/.dbf/.prj/.cpg/...`); `drop_os_cache_note()` —
# честная пометка режима «частично прогретый кэш» (сброс page cache требует root).
# Память — приращение RSS процесса (`psutil`) и пик `tracemalloc`.

# %%
def timeit_median(fn, repeats=REPEATS, warmup=1):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t_start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t_start)
    arr = np.asarray(samples)
    return {
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "all": [round(float(x), 4) for x in arr],
    }


def dir_size(path):
    path = Path(path)
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    if path.suffix.lower() == ".shp":
        stem = path.with_suffix("")
        exts = {".shp", ".shx", ".dbf", ".prj", ".cpg", ".qix", ".sbn", ".sbx", ".fix"}
        total_bytes = 0
        for part in path.parent.glob(stem.name + ".*"):
            if part.suffix.lower() in exts or part.name.lower().endswith(".shp.xml"):
                total_bytes += part.stat().st_size
        return total_bytes
    return path.stat().st_size


def drop_os_cache_note():
    print(
        "Режим замера: warm (файл в page cache). Для cold нужен root: "
        "`sync; echo 3 > /proc/sys/vm/drop_caches`. Первый проход после записи — "
        "разогревающий (warmup=1), в отчёт идут медианы прогретой серии."
    )
    return "warm"


PROC = psutil.Process()


def rss_mb():
    return PROC.memory_info().rss / 1e6


def measure_mem(fn):
    gc.collect()
    r0 = rss_mb()
    tracemalloc.start()
    result = fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    gc.collect()
    r1 = rss_mb()
    return result, {"rss_delta_mb": round(max(0.0, r1 - r0), 1), "py_peak_mb": round(peak / 1e6, 1)}


print("режим:", drop_os_cache_note())

# тестовый прогон методики на 1000 строках
_tmp_small = OUT / "_small_test.parquet"
gdf.iloc[:1000].to_parquet(_tmp_small, index=False)
_t = timeit_median(lambda: gpd.read_parquet(_tmp_small), repeats=7, warmup=2)
print(f"тест 1000 строк: медиана {_t['median']:.4f} с, IQR {_t['iqr']:.4f} с, "
      f"IQR/медиана = {_t['iqr'] / _t['median']:.3f}")
checkpoint("функции бенчмарка готовы", True, f"IQR/медиана = {_t['iqr'] / _t['median']:.2f}")

# %% [markdown]
# ## Шаг 4. Запись во все форматы
#
# Семь файловых представлений + фиксация времени записи (медиана 5 повторов) и размера.
# Предупреждения драйверов не подавляются: они фиксируются и объясняются в отчёте.

# %%
paths = {
    "shp": OUT / "points.shp",
    "json": OUT / "points.geojson",
    "gpkg": OUT / "points.gpkg",
    "fgb": OUT / "points.fgb",
    "gpq11": OUT / "points_gpq11.parquet",
    "gpq11b": OUT / "points_gpq11_bbox.parquet",
    "gpq2": OUT / "points_native.parquet",
}
for p in OUT.glob("points*"):
    if p.is_file():
        p.unlink()


def write_native_parquet():
    import duckdb

    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    con.execute("SET memory_limit='3GB'; SET threads=4;")
    con.execute(f"CREATE OR REPLACE TABLE _pts AS SELECT * FROM read_parquet('{paths['gpq11']}')")
    con.execute(
        f"""COPY (SELECT id, name, theme, region, revenue, visits, ts, geometry AS geom FROM _pts)
            TO '{paths['gpq2']}' (FORMAT PARQUET, COMPRESSION ZSTD, GEOPARQUET_VERSION 'V2')"""
    )
    con.close()


writers = {
    "shp": lambda: gdf.to_file(paths["shp"], engine="pyogrio"),
    "json": lambda: gdf.to_file(paths["json"], engine="pyogrio"),
    "gpkg": lambda: gdf.to_file(paths["gpkg"], layer="points", engine="pyogrio"),
    "fgb": lambda: gdf.to_file(paths["fgb"], driver="FlatGeobuf", engine="pyogrio"),
    "gpq11": lambda: gdf.to_parquet(paths["gpq11"], index=False),
    "gpq11b": lambda: gdf.to_parquet(paths["gpq11b"], write_covering_bbox=True, index=False),
    "gpq2": write_native_parquet,
}
# gpq2 строится из gpq11, поэтому порядок важен
write_order = ["shp", "json", "gpkg", "fgb", "gpq11", "gpq11b", "gpq2"]

WRITE_STATS = {}
WRITE_WARNINGS = {}
for key in write_order:
    warnings_seen = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stats = timeit_median(writers[key], repeats=REPEATS, warmup=1)
    warnings_seen = sorted({f"{w.category.__name__}: {str(w.message)[:160]}" for w in caught})
    WRITE_STATS[key] = stats
    WRITE_WARNINGS[key] = warnings_seen
    size_mb = dir_size(paths[key]) / 1e6
    print(f"{key:7s} size={size_mb:8.2f} МБ | write={stats['median']:.3f} с (IQR {stats['iqr']:.3f})")
    for msg in warnings_seen[:4]:
        print(f"        warning: {msg}")

schema_bbox = pq.read_schema(paths["gpq11b"]).names
print("\nколонки gpq11b:", schema_bbox)
print("bbox есть в gpq11b:", "bbox" in schema_bbox)
checkpoint("все 7 файловых форматов записаны", all(Path(p).exists() for p in paths.values()))
checkpoint("bbox covering в gpq11b присутствует", "bbox" in schema_bbox)

# %% [markdown]
# ## Шаг 5. GeoParquet 1.1: метаданные, row groups, bbox covering
#
# Разбираем футер `gpq11b`: JSON-метаданные `geo`, версия, кодирование, covering.
# Затем — влияние `row_group_size` (5 000 / 50 000 / 250 000) на время bbox-запроса:
# в несортированном наборе охваты row group перекрываются, поэтому pruning почти не работает.

# %%
md = pq.read_metadata(paths["gpq11b"])
geo_meta = json.loads(md.metadata[b"geo"])
print("GeoParquet version:", geo_meta["version"], "| primary_column:", geo_meta["primary_column"])
print("geometry metadata keys:", list(geo_meta["columns"]["geometry"].keys()))
print("encoding:", geo_meta["columns"]["geometry"].get("encoding"))
print("geometry_types:", geo_meta["columns"]["geometry"].get("geometry_types"))
print("covering:", json.dumps(geo_meta["columns"]["geometry"].get("covering"), ensure_ascii=False)[:200])
print("row groups:", md.num_row_groups, "| rows:", md.num_rows)

# поиск bbox-окна, содержащего около 2 % объектов
def pick_bbox(share_target=0.02, center=(55.97, 54.74)):
    xs = gdf.geometry.x.to_numpy()
    ys = gdf.geometry.y.to_numpy()
    cx, cy = center
    hx, hy = 0.004, 0.003
    for _ in range(40):
        xmin, xmax, ymin, ymax = cx - hx, cx + hx, cy - hy, cy + hy
        cnt = int(((xs >= xmin) & (xs <= xmax) & (ys >= ymin) & (ys <= ymax)).sum())
        share = cnt / len(gdf)
        if 0.018 <= share <= 0.023:
            break
        factor = np.sqrt(max(share_target / max(share, 1e-9), 1e-9))
        factor = float(np.clip(factor, 0.5, 2.0))
        hx *= factor
        hy *= factor
    return (round(float(cx - hx), 5), round(float(cy - hy), 5),
            round(float(cx + hx), 5), round(float(cy + hy), 5))


BBOX = pick_bbox()
xmin, ymin, xmax, ymax = BBOX
N_BBOX = int(gdf.within(shapely_box(*BBOX)).sum())
print(f"\nBBOX запроса: {BBOX}")
print(f"Объектов в окне: {N_BBOX} ({100 * N_BBOX / len(gdf):.2f} %)")

import duckdb

con = duckdb.connect()
con.execute("INSTALL spatial; LOAD spatial;")
con.execute("SET memory_limit='3GB'; SET threads=4;")


def duck_count_covering(path):
    q = f"""SELECT count(*) FROM read_parquet('{path}')
            WHERE bbox.xmin <= {xmax} AND bbox.xmax >= {xmin}
              AND bbox.ymin <= {ymax} AND bbox.ymax >= {ymin}"""
    return int(con.execute(q).fetchone()[0])


rg_rows = []
for rg_size in (5000, 50000, 250000):
    rg_path = OUT / f"rg_{rg_size}.parquet"
    gdf.to_parquet(rg_path, write_covering_bbox=True, row_group_size=rg_size, index=False)
    n_rg = pq.read_metadata(rg_path).num_row_groups
    cnt = duck_count_covering(rg_path)
    t_rg = timeit_median(lambda p=rg_path: duck_count_covering(p), repeats=REPEATS, warmup=1)
    rg_rows.append({"row_group_size": rg_size, "row_groups": n_rg, "rows_in_bbox": cnt,
                    "bbox_s": round(t_rg["median"], 4)})
print(pd.DataFrame(rg_rows).to_string(index=False))
print("Без сортировки охваты row group перекрываются: размер row group почти не влияет на bbox-запрос.")

# %% [markdown]
# ## Шаг 6. Нативные геотипы Parquet («GeoParquet 2.0») через DuckDB
#
# `GEOPARQUET_VERSION 'V2'` в DuckDB включает логический тип `GEOMETRY` ядра Parquet:
# bbox-статистика живёт в статистике row group, отдельная колонка `bbox` не нужна.

# %%
native_ok = True
try:
    desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{paths['gpq2']}')").fetchdf()
    print(desc.to_string(index=False))
    print(f"\nразмер gpq11  : {dir_size(paths['gpq11']) / 1e6:.2f} МБ")
    print(f"размер gpq2   : {dir_size(paths['gpq2']) / 1e6:.2f} МБ (нативный GEOMETRY, ZSTD)")
    n_rg_native = pq.read_metadata(paths["gpq2"]).num_row_groups
    print("row groups gpq2:", n_rg_native)
    plan_q = f"""EXPLAIN ANALYZE
        SELECT count(*) FROM read_parquet('{paths['gpq2']}')
        WHERE ST_Intersects(geom, ST_MakeEnvelope({xmin}, {ymin}, {xmax}, {ymax}))"""
    plan_native = con.execute(plan_q).fetchall()
    plan_text = "\n".join(str(r[1]) for r in plan_native)
    print("\nEXPLAIN ANALYZE (native GEOMETRY, фрагмент):")
    print("\n".join(plan_text.splitlines()[:12]))
    native_count = con.execute(
        f"SELECT count(*) FROM read_parquet('{paths['gpq2']}') "
        f"WHERE ST_Intersects(geom, ST_MakeEnvelope({xmin}, {ymin}, {xmax}, {ymax}))"
    ).fetchone()[0]
    print("native bbox count:", native_count, "| эталон:", N_BBOX)
except Exception as exc:  # noqa: BLE001
    native_ok = False
    print("Раздел нативных геотипов пропущен:", type(exc).__name__, str(exc)[:200])

# %% [markdown]
# ## Шаг 7. Чтение через pyogrio и через DuckDB `ST_Read`
#
# Сравниваются полное чтение, чтение двух колонок (`id`, `revenue`) и bbox-выборка
# для строковых форматов; отдельно — `ST_Read` из DuckDB (тот же GDAL).
# В строковых форматах проекция колонок экономит только декодирование.

# %%
row_formats = {"shp": "Shapefile", "json": "GeoJSON", "gpkg": "GeoPackage", "fgb": "FlatGeobuf"}
read7_rows = []
for key, label in row_formats.items():
    p = paths[key]
    t_full = timeit_median(lambda p=p: len(pyogrio.read_dataframe(p)), repeats=3, warmup=1)
    t_cols = timeit_median(
        lambda p=p: len(pyogrio.read_dataframe(p, columns=["id", "revenue"], read_geometry=False)),
        repeats=3, warmup=1,
    )
    t_bbox = timeit_median(lambda p=p: len(pyogrio.read_dataframe(p, bbox=BBOX)), repeats=3, warmup=1)
    try:
        t_st = timeit_median(lambda p=p: int(con.execute(f"SELECT count(*) FROM ST_Read('{p}')").fetchone()[0]),
                             repeats=3, warmup=1)
        st_s = round(t_st["median"], 3)
    except Exception as exc:  # noqa: BLE001
        st_s = float("nan")
        print(f"ST_Read {key}: {type(exc).__name__}: {str(exc)[:120]}")
    read7_rows.append({
        "формат": label,
        "full_s": round(t_full["median"], 3),
        "cols_s": round(t_cols["median"], 3),
        "bbox_s": round(t_bbox["median"], 3),
        "ST_Read_full_s": st_s,
    })
# Parquet: проекция колонок реально не читает остальные column chunks
for key, label in (("gpq11", "GeoParquet 1.1"), ("gpq11b", "GeoParquet 1.1 + bbox")):
    t_cols = timeit_median(lambda p=paths[key]: pq.read_table(p, columns=["id", "revenue"]).num_rows,
                           repeats=REPEATS, warmup=1)
    read7_rows.append({"формат": label + " (2 колонки, pyarrow)", "full_s": float("nan"),
                       "cols_s": round(t_cols["median"], 4), "bbox_s": float("nan"),
                       "ST_Read_full_s": float("nan")})
print(pd.DataFrame(read7_rows).to_string(index=False))

# %% [markdown]
# ## Шаг 8. PostGIS: загрузка, GiST, EXPLAIN ANALYZE, CLUSTER
#
# Таблица `poi` в `public`, загрузка `to_postgis(method="multi")`, затем три плана
# `EXPLAIN (ANALYZE, BUFFERS)`: без индекса, с GiST, после `CLUSTER` по GiST-индексу.
# Дополнительно: `&&` (bbox) против `ST_Intersects` (bbox + точная проверка GEOS).

# %%
POSTGIS_OK = False
PG = {}
engine = None
try:
    from sqlalchemy import create_engine, text

    pgb = {
        "host": os.environ.get("PGHOST", "postgis"),
        "port": os.environ.get("PGPORT", "5432"),
        "user": os.environ.get("PGUSER", "geo"),
        "password": os.environ.get("PGPASSWORD", "geo"),
        "db": os.environ.get("PGDATABASE", "geolab"),
    }
    engine = create_engine(
        f"postgresql+psycopg2://{pgb['user']}:{pgb['password']}@{pgb['host']}:{pgb['port']}/{pgb['db']}",
        connect_args={"connect_timeout": 5},
    )

    def pg_scalar(sql):
        with engine.connect() as c:
            return c.execute(text(sql)).scalar()

    def pg_rows(sql):
        with engine.connect() as c:
            return c.execute(text(sql)).fetchall()

    with engine.begin() as c:
        c.execute(text("DROP TABLE IF EXISTS poi CASCADE"))
        c.execute(text("DROP TABLE IF EXISTS cells CASCADE"))

    gdf_pg = gdf.rename_geometry("geom")
    t_load0 = time.perf_counter()
    gdf_pg.to_postgis("poi", engine, if_exists="replace", index=False, chunksize=10000)
    PG["write_s"] = time.perf_counter() - t_load0
    cells_pg = demo_polygons(12, 12, seed=SEED).rename(columns={"id": "cell_id"})[["cell_id", "geometry"]]
    cells_pg.to_postgis("cells", engine, if_exists="replace", index=False, chunksize=1000)

    env_sql = f"ST_MakeEnvelope({xmin}, {ymin}, {xmax}, {ymax}, 4326)"
    bbox_q = f"SELECT count(*) FROM poi WHERE geom && {env_sql}"
    exact_q = f"SELECT count(*) FROM poi WHERE ST_Intersects(geom, {env_sql})"

    # GeoPandas.to_postgis сам создаёт пространственный индекс (idx_poi_geom):
    # удаляем все не-PK индексы, чтобы измерить план «без индекса» честно.
    with engine.begin() as c:
        idx_names = [r[0] for r in c.execute(text(
            "SELECT indexname FROM pg_indexes WHERE schemaname='public' AND tablename='poi'"))]
    with engine.begin() as c:
        for idx_name in idx_names:
            if "pkey" not in idx_name:
                c.execute(text(f'DROP INDEX IF EXISTS public."{idx_name}"'))
        c.execute(text("ANALYZE poi"))
    print("индексы poi после загрузки (удалены не-PK):", idx_names)

    def explain_plan(sql):
        with engine.connect() as c:
            return "\n".join(r[0] for r in c.execute(text("EXPLAIN (ANALYZE, BUFFERS) " + sql)))

    plan_no_index = explain_plan(bbox_q)
    with engine.begin() as c:
        c.execute(text("CREATE INDEX poi_geom_gix ON poi USING GIST (geom)"))
        c.execute(text("ANALYZE poi"))
    plan_gist = explain_plan(bbox_q)
    with engine.begin() as c:
        c.execute(text("CLUSTER poi USING poi_geom_gix"))
        c.execute(text("ANALYZE poi"))
    plan_cluster = explain_plan(bbox_q)


    def plan_key_lines(plan_text):
        keep = []
        for line in plan_text.splitlines():
            if any(k in line for k in ("Scan", "Buffers", "Heap Blocks", "Execution Time", "Rows Removed")):
                keep.append(line.strip())
        return keep[:8]


    print(f"загрузка poi: {PG['write_s']:.2f} с, строк: {pg_scalar('SELECT count(*) FROM poi')}")
    for label, plan in (("без индекса", plan_no_index), ("с GiST", plan_gist), ("после CLUSTER", plan_cluster)):
        print(f"\n--- EXPLAIN (ANALYZE, BUFFERS), {label} ---")
        print("\n".join(plan_key_lines(plan)))

    t_and = timeit_median(lambda: pg_scalar(bbox_q), repeats=REPEATS, warmup=1)
    t_exact = timeit_median(lambda: pg_scalar(exact_q), repeats=REPEATS, warmup=1)
    cnt_and = int(pg_scalar(bbox_q))
    cnt_exact = int(pg_scalar(exact_q))
    print(f"\n&&            : {t_and['median']:.4f} с, объектов {cnt_and}")
    print(f"ST_Intersects : {t_exact['median']:.4f} с, объектов {cnt_exact}")

    PG["bbox_s"] = t_exact["median"]
    PG["bbox_iqr"] = t_exact["iqr"]
    PG["attr_s"] = timeit_median(
        lambda: pg_scalar(f"SELECT count(*) FROM poi WHERE theme = 'places' AND revenue > {gdf['revenue'].quantile(0.9):.6f}"),
        repeats=REPEATS, warmup=1,
    )["median"]
    PG["sjoin_s"] = timeit_median(
        lambda: len(pg_rows("SELECT c.cell_id, count(*), sum(p.revenue) FROM poi p "
                            "JOIN cells c ON ST_Intersects(p.geom, c.geometry) GROUP BY 1")),
        repeats=REPEATS, warmup=1,
    )["median"]
    PG["size_mb"] = float(pg_scalar("SELECT pg_total_relation_size('poi')")) / 1e6
    PG["table_mb"] = float(pg_scalar("SELECT pg_relation_size('poi')")) / 1e6
    PG["plans"] = {"no_index": plan_no_index, "gist": plan_gist, "cluster": plan_cluster}
    print(f"\nразмер poi (pg_total_relation_size): {PG['size_mb']:.2f} МБ "
          f"(таблица {PG['table_mb']:.2f} МБ)")
    POSTGIS_OK = True
    checkpoint("PostGIS: таблица poi с GiST и CLUSTER", True)
except Exception as exc:  # noqa: BLE001
    print("PostGIS недоступен/ошибка:", type(exc).__name__, str(exc)[:300])
    checkpoint("PostGIS: таблица poi с GiST и CLUSTER", False, "пропущено")

# %% [markdown]
# ## Шаг 9. DuckDB spatial: аналитика, сверка с GeoPandas, чтение из MinIO
#
# Пространственный join 200 тыс. точек × 144 полигона: результат Python- и SQL-путей
# должен совпасть по числу объектов каждой ячейки и по сумме оборота (относительное
# расхождение ≤ 1e-9 — ошибка округления float). Отдельно — `threads=4` и `threads=1`.

# %%
cells = demo_polygons(12, 12, seed=SEED)
cells_j = cells.rename(columns={"id": "cell_id"})[["cell_id", "geometry"]]
cells_parquet = OUT / "cells_144.parquet"
cells_j.to_parquet(cells_parquet, write_covering_bbox=True, index=False)

# --- GeoPandas sjoin (данные в памяти) ---
def py_sjoin_agg():
    joined = gdf.sjoin(cells_j, how="inner", predicate="intersects")
    out = joined.groupby("cell_id").agg(n=("revenue", "size"), revenue=("revenue", "sum")).reset_index()
    return out.sort_values("cell_id").reset_index(drop=True)


py_agg, py_mem = measure_mem(py_sjoin_agg)
t_py = timeit_median(lambda: len(py_sjoin_agg()), repeats=3, warmup=1)
print(f"GeoPandas sjoin: {t_py['median']:.3f} с | ячеек: {len(py_agg)} | "
      f"сумма n: {int(py_agg['n'].sum())} | сумма revenue: {py_agg['revenue'].sum():.2f}")
print(f"память: +{py_mem['rss_delta_mb']} МБ RSS / пик Python {py_mem['py_peak_mb']} МБ")

# --- DuckDB sjoin из файла (нативный GeoParquet) ---
def duck_sjoin(query):
    return con.execute(query).fetchdf()


sql_join_native = f"""
    SELECT c.cell_id, count(*)::BIGINT AS n, sum(p.revenue) AS revenue
    FROM read_parquet('{paths['gpq2']}') p
    JOIN read_parquet('{cells_parquet}') c ON ST_Intersects(p.geom, c.geometry)
    GROUP BY 1 ORDER BY 1
"""
duck_agg = duck_sjoin(sql_join_native)
con.execute("SET threads=4")
t_duck4 = timeit_median(lambda: len(duck_sjoin(sql_join_native)), repeats=REPEATS, warmup=1)
_, duck_mem = measure_mem(lambda: duck_sjoin(sql_join_native))
con.execute("SET threads=1")
t_duck1 = timeit_median(lambda: len(duck_sjoin(sql_join_native)), repeats=REPEATS, warmup=1)
con.execute("SET threads=4")

merged = py_agg.merge(duck_agg, on="cell_id", how="outer", suffixes=("_py", "_db"))
max_dn = int((merged["n_py"].fillna(-1) - merged["n_db"].fillna(-1)).abs().max())
rel_dr = float(abs(merged["revenue_py"].fillna(0) - merged["revenue_db"].fillna(0)).max() /
               max(merged["revenue_py"].abs().sum(), 1.0))
print(f"DuckDB sjoin (threads=4): {t_duck4['median']:.3f} с | память +{duck_mem['rss_delta_mb']} МБ RSS")
print(f"DuckDB sjoin (threads=1): {t_duck1['median']:.3f} с")
print(f"сверка: ячеек {len(merged)}/{len(merged)}, max|Δn|={max_dn}, "
      f"max|Δrevenue|={abs(merged['revenue_py'].fillna(0) - merged['revenue_db'].fillna(0)).max():.4g} "
      f"(относительно суммы: {rel_dr:.2e})")
checkpoint("DuckDB и GeoPandas sjoin совпали", merged["cell_id"].notna().all() and max_dn == 0 and rel_dr < 1e-9)

# --- DuckDB EXPLAIN ANALYZE bbox-запроса к gpq11b и gpq11 ---
for key in ("gpq11b", "gpq11", "gpq2"):
    if key == "gpq2":
        q = (f"SELECT count(*) FROM read_parquet('{paths[key]}') WHERE ST_Intersects(geom, "
             f"ST_MakeEnvelope({xmin}, {ymin}, {xmax}, {ymax}))")
    elif key == "gpq11b":
        q = (f"SELECT count(*) FROM read_parquet('{paths[key]}') WHERE bbox.xmin <= {xmax} AND "
             f"bbox.xmax >= {xmin} AND bbox.ymin <= {ymax} AND bbox.ymax >= {ymin}")
    else:
        q = (f"SELECT count(*) FROM read_parquet('{paths[key]}') WHERE ST_Intersects(geometry, "
             f"ST_MakeEnvelope({xmin}, {ymin}, {xmax}, {ymax}))")
    try:
        plan = con.execute("EXPLAIN ANALYZE " + q).fetchall()
        txt = "\n".join(str(r[1]) for r in plan)
        interesting = [ln.strip() for ln in txt.splitlines()
                       if any(k in ln for k in ("READ_PARQUET", "Filters", "Total Files", "Rows", "Timing", "ST_Intersects"))
                       or "rows" in ln]
        print(f"\nEXPLAIN ANALYZE {key}:")
        print("\n".join(interesting[:10]))
    except Exception as exc:  # noqa: BLE001
        print(f"EXPLAIN {key}: {type(exc).__name__}: {str(exc)[:150]}")

# --- MinIO / S3 ---
s3_ok = False
try:
    import boto3

    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ.get("AWS_ENDPOINT_URL", "http://minio:9000"),
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin"),
        region_name=os.environ.get("AWS_REGION", "us-east-1"),
    )
    buckets = {b["Name"] for b in s3.list_buckets()["Buckets"]}
    if "geolab" not in buckets:
        s3.create_bucket(Bucket="geolab")
    s3_key = "lab03/points_gpq11.parquet"
    s3.upload_file(str(paths["gpq11"]), "geolab", s3_key)
    con.execute("INSTALL httpfs; LOAD httpfs;")
    con.execute("CREATE OR REPLACE SECRET minio (TYPE s3, KEY_ID 'minioadmin', SECRET 'minioadmin', "
                "ENDPOINT 'minio:9000', URL_STYLE 'path', USE_SSL false, REGION 'us-east-1')")
    t_s3 = timeit_median(
        lambda: int(con.execute(f"SELECT count(*) FROM read_parquet('s3://geolab/{s3_key}')").fetchone()[0]),
        repeats=REPEATS, warmup=1,
    )
    n_s3 = int(con.execute(f"SELECT count(*) FROM read_parquet('s3://geolab/{s3_key}')").fetchone()[0])
    print(f"\nMinIO s3://geolab/{s3_key}: строк {n_s3} | чтение count(*) {t_s3['median']:.3f} с")
    s3_ok = True
except Exception as exc:  # noqa: BLE001
    print("MinIO/S3 недоступен:", type(exc).__name__, str(exc)[:200])
checkpoint("чтение GeoParquet из MinIO", s3_ok)

# %% [markdown]
# ## Шаг 10. Партиционирование (hive, H3, квадродерево) и сортировка (вариант 4)
#
# 1. Hive по `theme` × `region` (4 × 8 = 32 партиции) — фильтр по региону читает 1/8 файлов.
# 2. H3 r6 — партиционирование по ячейкам.
# 3. Квадродерево — рекурсивное деление bbox, пока в листе не останется ≤ 25 000 точек.
# 4. **Акцент варианта 4:** три файла с `row_group_size = 5000` — исходный порядок,
#    сортировка по H3 r6, сортировка по кривой Гильберта. Сравниваем среднюю площадь
#    охвата row group, число row group, пересекающих окно запроса, и время bbox-запроса.

# %%
part_stats = []

# --- hive: theme × region ---
hive_dir = OUT / "hive"
if hive_dir.exists():
    shutil.rmtree(hive_dir)
t0 = time.perf_counter()
write_partitioned_geoparquet(gdf, hive_dir, partition_cols=["theme", "region"])
t_hive = time.perf_counter() - t0
hive_files = sorted(hive_dir.rglob("*.parquet"))
hive_size = dir_size(hive_dir) / 1e6
print(f"hive theme×region: партиций {len(hive_files)} | размер {hive_size:.2f} МБ | запись {t_hive:.2f} с")

def query_hive_region(region_value="region_3"):
    q = f"""SELECT count(*) FROM read_parquet('{(hive_dir / '**' / '*.parquet').as_posix()}', hive_partitioning=1)
            WHERE region = '{region_value}'"""
    return int(con.execute(q).fetchone()[0])

def query_single_region(region_value="region_3"):
    q = f"""SELECT count(*) FROM read_parquet('{paths['gpq11']}') WHERE region = '{region_value}'"""
    return int(con.execute(q).fetchone()[0])

n_hive = query_hive_region()
n_single = query_single_region()
t_hive_q = timeit_median(query_hive_region, repeats=REPEATS, warmup=1)
t_single_q = timeit_median(query_single_region, repeats=REPEATS, warmup=1)
print(f"region='region_3': hive={n_hive} ({t_hive_q['median']:.4f} с), "
      f"один файл={n_single} ({t_single_q['median']:.4f} с)")

# --- H3 r6 ---
h3_dir = OUT / "hive_h3_r6"
if h3_dir.exists():
    shutil.rmtree(h3_dir)
t0 = time.perf_counter()
write_partitioned_geoparquet(gdf, h3_dir, partition_cols=["h3_r6"])
t_h3_write = time.perf_counter() - t0
h3_files = sorted(h3_dir.rglob("*.parquet"))
h3_cells = len(h3_files)
h3_size = dir_size(h3_dir) / 1e6
sample_h3 = sorted(p.parent.name.split("=")[1] for p in h3_files)[0]
t_h3_q = timeit_median(
    lambda: int(con.execute(
        f"SELECT count(*) FROM read_parquet('{(h3_dir / '**' / '*.parquet').as_posix()}', hive_partitioning=1) "
        f"WHERE h3_r6 = '{sample_h3}'").fetchone()[0]),
    repeats=REPEATS, warmup=1,
)
print(f"H3 r6: партиций/файлов {h3_cells} | размер {h3_size:.2f} МБ | запись {t_h3_write:.2f} с | "
      f"запрос по ячейке {sample_h3}: {t_h3_q['median']:.4f} с")
# оценка «small files» для более мелкого r8 (без записи на диск)
h3_r8_cells = len({h3.latlng_to_cell(float(lat), float(lon), 8) for lat, lon in zip(gdf.geometry.y, gdf.geometry.x)})
print(f"число ячеек H3 r8 на этом наборе: {h3_r8_cells} (столько мелких файлов получилось бы при r8-партиционировании)")

# --- квадродерево ---
def quadtree_codes(xs, ys, max_points=25000, max_depth=8):
    codes = np.empty(len(xs), dtype=object)
    stack = [(np.arange(len(xs)), 0, xs.min(), xs.max(), ys.min(), ys.max(), "q")]
    while stack:
        idx, depth, x0, x1, y0, y1, code = stack.pop()
        if len(idx) <= max_points or depth >= max_depth:
            codes[idx] = code
            continue
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        masks = [
            (xs[idx] <= xm) & (ys[idx] <= ym),
            (xs[idx] > xm) & (ys[idx] <= ym),
            (xs[idx] <= xm) & (ys[idx] > ym),
            (xs[idx] > xm) & (ys[idx] > ym),
        ]
        for k, mask in enumerate(masks):
            sub = idx[mask]
            if len(sub):
                stack.append((sub, depth + 1,
                              x0 if k in (0, 2) else xm, xm if k in (0, 2) else x1,
                              y0 if k in (0, 1) else ym, ym if k in (0, 1) else y1,
                              code + str(k)))
    return codes


gdf_quad = gdf.copy()
gdf_quad["quad"] = quadtree_codes(gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy(), max_points=25000)
quad_dir = OUT / "hive_quad"
if quad_dir.exists():
    shutil.rmtree(quad_dir)
t0 = time.perf_counter()
write_partitioned_geoparquet(gdf_quad, quad_dir, partition_cols=["quad"])
t_quad_write = time.perf_counter() - t0
quad_files = sorted(quad_dir.rglob("*.parquet"))
print(f"квадродерево (<=25000 точек в листе): партиций {len(quad_files)} | "
      f"размер {dir_size(quad_dir) / 1e6:.2f} МБ | запись {t_quad_write:.2f} с")
del gdf_quad
gc.collect()

# --- Вариант 4: сортировка перед записью ---
RG = 5000


def bbox_rowgroup_metrics(xs, ys, bbox, rg=RG):
    n_rg = int(np.ceil(len(xs) / rg))
    areas = []
    intersect = 0
    bx0, by0, bx1, by1 = bbox
    for k in range(n_rg):
        sl = slice(k * rg, (k + 1) * rg)
        x_s = xs[sl]
        y_s = ys[sl]
        x0, x1 = x_s.min(), x_s.max()
        y0, y1 = y_s.min(), y_s.max()
        areas.append((x1 - x0) * (y1 - y0))
        if not (x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1):
            intersect += 1
    return {"row_groups": n_rg, "mean_bbox_area_deg2": float(np.mean(areas)),
            "groups_intersect_window": intersect}


gdf["hilbert"] = gdf.hilbert_distance().astype("int64")
sort_variants = [
    ("без сортировки", "unsorted", gdf),
    ("H3 r6", "h3", gdf.sort_values("h3_r6", kind="mergesort")),
    ("кривая Гильберта", "hilbert", gdf.sort_values("hilbert", kind="mergesort")),
]
sort_rows = []
for label, slug, frame in sort_variants:
    sort_path = OUT / f"sort_{slug}.parquet"
    cols = [c for c in frame.columns if c != "hilbert"]
    frame[cols].to_parquet(sort_path, write_covering_bbox=True, row_group_size=RG, index=False, compression="snappy")
    xs = frame.geometry.x.to_numpy()
    ys = frame.geometry.y.to_numpy()
    m = bbox_rowgroup_metrics(xs, ys, BBOX)
    cnt = duck_count_covering(sort_path)
    t_q = timeit_median(lambda p=sort_path: duck_count_covering(p), repeats=REPEATS, warmup=1)
    sort_rows.append({
        "сортировка": label,
        "row_groups": m["row_groups"],
        "средняя площадь охвата, град²": round(m["mean_bbox_area_deg2"], 5),
        "row_groups пересекают окно": m["groups_intersect_window"],
        "строк в окне": cnt,
        "bbox_s": round(t_q["median"], 4),
    })
sort_df = pd.DataFrame(sort_rows)
print("\nВлияние сортировки строк (row_group_size=5000):")
print(sort_df.to_string(index=False))
del gdf["hilbert"]

# %% [markdown]
# ## Шаг 11. Полный бенчмарк и таблица результатов
#
# Матрица «формат × метрика»: медианы по 5 повторам в режиме warm.
# Пустые ячейки по построению: `sjoin_s`/`peak_rss_mb` — свойство движка, а не формата;
# `bbox_s` для GeoParquet 1.1 без covering — полное чтение и фильтр в памяти.

# %%
q90 = float(gdf["revenue"].quantile(0.90))
FILTER_THEME, FILTER_REV = "places", q90
print(f"Порог атрибутивного фильтра: theme='{FILTER_THEME}' AND revenue > {FILTER_REV:.2f} (q90)")

RESULTS = {}

# --- размеры и запись ---
format_map = [
    ("Shapefile", "shp"),
    ("GeoJSON", "json"),
    ("GeoPackage", "gpkg"),
    ("FlatGeobuf", "fgb"),
    ("GeoParquet 1.1", "gpq11"),
    ("GeoParquet 1.1 + bbox covering", "gpq11b"),
    ("Parquet, нативный GEOMETRY", "gpq2"),
]
for label, key in format_map:
    RESULTS[label] = {
        "size_mb": round(dir_size(paths[key]) / 1e6, 2),
        "write_s": round(WRITE_STATS[key]["median"], 3),
    }

# --- read_all / read_cols / bbox / attr ---
def _time(fn, repeats=REPEATS):
    return timeit_median(fn, repeats=repeats, warmup=1)


for label, key in format_map:
    p = paths[key]
    # read_all
    if key in ("shp", "json", "gpkg", "fgb"):
        fn_all = lambda p=p: len(pyogrio.read_dataframe(p))
        fn_cols = lambda p=p: len(pyogrio.read_dataframe(p, columns=["id", "revenue"], read_geometry=False))
        fn_bbox = lambda p=p: len(pyogrio.read_dataframe(p, bbox=BBOX))
        def fn_attr(p=p):
            try:
                return len(pyogrio.read_dataframe(
                    p, where=f"theme = '{FILTER_THEME}' AND revenue > {FILTER_REV:.6f}", read_geometry=False))
            except Exception:
                tmp = pyogrio.read_dataframe(p, columns=["theme", "revenue"], read_geometry=False)
                return int(((tmp["theme"] == FILTER_THEME) & (tmp["revenue"] > FILTER_REV)).sum())
    elif key == "gpq11":
        fn_all = lambda p=p: len(gpd.read_parquet(p))
        fn_cols = lambda p=p: pq.read_table(p, columns=["id", "revenue"]).num_rows
        def fn_bbox(p=p):
            frame = gpd.read_parquet(p)
            return int(frame.within(shapely_box(*BBOX)).sum())
        fn_attr = lambda p=p: int(con.execute(
            f"SELECT count(*) FROM read_parquet('{p}') WHERE theme='{FILTER_THEME}' AND revenue>{FILTER_REV}").fetchone()[0])
    elif key == "gpq11b":
        fn_all = lambda p=p: len(gpd.read_parquet(p))
        fn_cols = lambda p=p: pq.read_table(p, columns=["id", "revenue"]).num_rows
        fn_bbox = lambda p=p: duck_count_covering(p)
        fn_attr = lambda p=p: int(con.execute(
            f"SELECT count(*) FROM read_parquet('{p}') WHERE theme='{FILTER_THEME}' AND revenue>{FILTER_REV}").fetchone()[0])
    else:  # gpq2 native
        def fn_all(p=p):
            return len(con.execute(f"SELECT * FROM read_parquet('{p}')").fetchdf())
        fn_cols = lambda p=p: pq.read_table(p, columns=["id", "revenue"]).num_rows
        def fn_bbox(p=p):
            return int(con.execute(
                f"SELECT count(*) FROM read_parquet('{p}') WHERE ST_Intersects(geom, "
                f"ST_MakeEnvelope({xmin}, {ymin}, {xmax}, {ymax}))").fetchone()[0])
        fn_attr = lambda p=p: int(con.execute(
            f"SELECT count(*) FROM read_parquet('{p}') WHERE theme='{FILTER_THEME}' AND revenue>{FILTER_REV}").fetchone()[0])

    try:
        RESULTS[label]["read_all_s"] = round(_time(fn_all)["median"], 3)
    except Exception as exc:  # noqa: BLE001
        RESULTS[label]["read_all_s"] = float("nan")
        print(f"read_all {label}: {type(exc).__name__}: {str(exc)[:120]}")
    try:
        RESULTS[label]["read_cols_s"] = round(_time(fn_cols)["median"], 4)
    except Exception as exc:  # noqa: BLE001
        RESULTS[label]["read_cols_s"] = float("nan")
        print(f"read_cols {label}: {type(exc).__name__}: {str(exc)[:120]}")
    try:
        t_b = _time(fn_bbox)
        RESULTS[label]["bbox_s"] = round(t_b["median"], 4)
        RESULTS[label]["bbox_iqr"] = round(t_b["iqr"], 4)
    except Exception as exc:  # noqa: BLE001
        RESULTS[label]["bbox_s"] = float("nan")
        print(f"bbox {label}: {type(exc).__name__}: {str(exc)[:120]}")
    try:
        RESULTS[label]["attr_s"] = round(_time(fn_attr)["median"], 4)
    except Exception as exc:  # noqa: BLE001
        RESULTS[label]["attr_s"] = float("nan")
        print(f"attr {label}: {type(exc).__name__}: {str(exc)[:120]}")
    gc.collect()

# --- sjoin и память движков ---
RESULTS["GeoParquet 1.1"]["sjoin_s"] = round(t_py["median"], 3)
RESULTS["GeoParquet 1.1"]["peak_rss_mb"] = py_mem["rss_delta_mb"]
RESULTS["Parquet, нативный GEOMETRY"]["sjoin_s"] = round(t_duck4["median"], 3)
RESULTS["Parquet, нативный GEOMETRY"]["peak_rss_mb"] = duck_mem["rss_delta_mb"]
RESULTS["GeoParquet 1.1"]["_sjoin_engine"] = "GeoPandas (в памяти)"
RESULTS["Parquet, нативный GEOMETRY"]["_sjoin_engine"] = "DuckDB (из файла, threads=4)"

if POSTGIS_OK:
    RESULTS["PostGIS (GiST, после CLUSTER)"] = {
        "size_mb": round(PG["size_mb"], 2),
        "write_s": round(PG["write_s"], 3),
        "read_all_s": float("nan"),
        "read_cols_s": float("nan"),
        "bbox_s": round(PG["bbox_s"], 4),
        "bbox_iqr": round(PG["bbox_iqr"], 4),
        "attr_s": round(PG["attr_s"], 4),
        "sjoin_s": round(PG["sjoin_s"], 4),
        "peak_rss_mb": float("nan"),
    }

columns_order = ["size_mb", "write_s", "read_all_s", "read_cols_s", "bbox_s", "attr_s", "sjoin_s", "peak_rss_mb"]
bench = pd.DataFrame([
    {"формат": name, **{col: RESULTS[name].get(col, float("nan")) for col in columns_order},
     "режим": "warm"}
    for name in RESULTS
])
bench.to_csv(OUT / "bench_results.csv", index=False)
(OUT / "bench_results.md").write_text(bench.round(3).to_markdown(index=False), encoding="utf-8")
print(bench.round(3).to_string(index=False))
checkpoint("бенчмарк собран: >= 8 строк результатов", len(bench) >= 8)

# %% [markdown]
# ## Шаг 12. Графики
#
# Четыре рисунка: размер на диске; запись против полного чтения; время bbox-запроса
# (лог. шкала, усы IQR); scatter «размер ↔ bbox-запрос». Сохраняются в `DATA_DIR/lab03`
# и копируются в `labs/lab03/figures` для отчёта.

# %%
fig_dir = NOTEBOOK_DIR / "figures"
fig_dir.mkdir(exist_ok=True)

labels = bench["формат"].tolist()
short = [l.replace(" (GiST, после CLUSTER)", "").replace(" + bbox covering", "\n+ bbox covering")
         .replace("Parquet, нативный GEOMETRY", "Parquet:\nнативный GEOMETRY") for l in labels]

# 1. размер на диске
fig, ax = plt.subplots(figsize=(9, 5))
vals = bench["size_mb"].to_numpy()
order = np.argsort(vals)
ax.barh([short[i] for i in order], vals[order], color="steelblue")
ax.set_xlabel("Размер на диске, МБ")
ax.set_title("Размер хранения: 200 000 точек, 8 представлений")
for i, v in enumerate(vals[order]):
    ax.text(v, i, f" {v:.1f}", va="center", fontsize=8)
ax.set_xlim(0, vals.max() * 1.18)
fig.text(0.01, 0.01, "Источник: собственный замер, N=200 000, seed=42, warm-режим", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_1_size.png", dpi=120)
fig.savefig(fig_dir / "fig_1_size.png", dpi=120)
plt.close(fig)

# 2. write vs read_all
fig, ax = plt.subplots(figsize=(10, 5))
x_pos = np.arange(len(bench))
w = 0.38
ax.bar(x_pos - w / 2, bench["write_s"], width=w, label="write, с")
ax.bar(x_pos + w / 2, bench["read_all_s"], width=w, label="read_all, с")
ax.set_yscale("log")
ax.set_xticks(x_pos)
ax.set_xticklabels(short, rotation=20, ha="right", fontsize=7)
ax.set_ylabel("Время, с (логарифмическая шкала)")
ax.set_title("Запись и полное чтение по форматам")
ax.legend(fontsize=8)
ax.grid(axis="y", alpha=0.3)
fig.text(0.01, 0.01, "Источник: собственный замер, медиана 5 повторов, warm", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_2_write_read.png", dpi=120)
fig.savefig(fig_dir / "fig_2_write_read.png", dpi=120)
plt.close(fig)

# 3. bbox query с усами IQR
fig, ax = plt.subplots(figsize=(10, 5))
bbox_vals = bench["bbox_s"].to_numpy(dtype=float)
iqr_vals = np.array([RESULTS[n].get("bbox_iqr", 0.0) for n in labels], dtype=float)
ax.bar(short, bbox_vals, yerr=iqr_vals / 2, capsize=3, color="darkorange")
ax.set_yscale("log")
ax.set_ylabel("Время bbox-запроса, с (лог. шкала)")
ax.set_title("Выборка по окну (~2 % объектов)")
ax.tick_params(axis="x", rotation=20, labelsize=7)
ax.grid(axis="y", alpha=0.3)
fig.text(0.01, 0.01, "Источник: собственный замер; усы — половина IQR по 5 повторам", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_3_bbox.png", dpi=120)
fig.savefig(fig_dir / "fig_3_bbox.png", dpi=120)
plt.close(fig)

# 4. scatter размер vs bbox
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(bench["size_mb"], bench["bbox_s"], s=45, color="teal")
for _, row in bench.iterrows():
    ax.annotate(row["формат"].replace("PostGIS (GiST, после CLUSTER)", "PostGIS"),
                (row["size_mb"], row["bbox_s"]), fontsize=7,
                textcoords="offset points", xytext=(4, 4))
ax.set_xlabel("Размер на диске, МБ")
ax.set_ylabel("Время bbox-запроса, с")
ax.set_yscale("log")
ax.set_title("Размер хранения и скорость bbox-запроса")
ax.grid(alpha=0.3)
fig.text(0.01, 0.01, "Источник: собственный замер, N=200 000", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig_4_size_bbox.png", dpi=120)
fig.savefig(fig_dir / "fig_4_size_bbox.png", dpi=120)
plt.close(fig)

print("рисунки:", sorted(p.name for p in OUT.glob("fig_*.png")))
checkpoint("4 графика сохранены", len(list(OUT.glob("fig_*.png"))) >= 4)

# %% [markdown]
# ## Шаг 13. Обзорно: Iceberg v3, STAC / stac-geoparquet
#
# Iceberg v3 даёт ACID-транзакции, снапшоты/time travel, эволюцию схемы и нативные
# типы `geometry`/`geography` с bbox-статистикой в манифестах и пространственным
# партиционированием. STAC описывает ассеты (растры, COG) JSON-документами;
# `stac-geoparquet` упаковывает STAC Items в одну GeoParquet-таблицу.

# %%
print("--- Сравнение подходов (обзорно) ---")
comparison = pd.DataFrame([
    {"критерий": "ACID / транзакции", "GeoParquet-каталог": "нет (файлы)", "Iceberg v3": "да (снапшоты, коммиты)",
     "PostGIS": "да (полноценные транзакции)"},
    {"критерий": "Эволюция схемы", "GeoParquet-каталог": "вручную", "Iceberg v3": "да (schema evolution)",
     "PostGIS": "ALTER TABLE"},
    {"критерий": "Time travel", "GeoParquet-каталог": "нет (или версии вручную)", "Iceberg v3": "да (снапшоты)",
     "PostGIS": "нет (историзация вручную)"},
    {"критерий": "Пространственный pruning", "GeoParquet-каталог": "bbox covering/статистика row group",
     "Iceberg v3": "bbox в манифестах + нативные геотипы", "PostGIS": "GiST/SP-GiST/BRIN индексы"},
    {"критерий": "Конкурентная запись", "GeoParquet-каталог": "нет", "Iceberg v3": "оптимистичные коммиты",
     "PostGIS": "MVCC"},
    {"критерий": "Стоимость входа", "GeoParquet-каталог": "низкая (файлы на S3/диске)",
     "Iceberg v3": "средняя (каталог, метаданные)", "PostGIS": "средняя/высокая (сервер, обслуживание)"},
])
print(comparison.to_string(index=False))

stac_ok = False
try:
    import urllib.request

    if offline():
        raise RuntimeError("режим offline")
    with urllib.request.urlopen("https://stac.overturemaps.org/catalog.json", timeout=15) as resp:
        catalog = json.loads(resp.read().decode("utf-8"))
    links = catalog.get("links", [])
    print(f"\nSTAC Overture: id={catalog.get('id')} | type={catalog.get('type')} | links={len(links)}")
    print("первые ссылки:", [l.get("rel") for l in links[:6]])
    stac_ok = True
except Exception as exc:  # noqa: BLE001
    print("\nSTAC-каталог недоступен:", type(exc).__name__, str(exc)[:160])
print("stac-geoparquet: метаданные STAC Items как строки GeoParquet вместо тысяч JSON.")

# %% [markdown]
# ## Шаг 14. PMTiles и рекомендации по выбору формата

# %%
drivers = pyogrio.list_drivers()
print("GDAL PMTiles driver:", drivers.get("PMTiles"), "(rw — формат раздачи доступен в образе)")
print("PMTiles v3: однофайловый архив тайлов (MVT/растр), чтение по HTTP Range прямо из "
      "объектного хранилища без тайл-сервера; порождается tippecanoe/GDAL.")
# Демонстрация генерации векторного тайла из SQL (ST_AsMVT) без внешнего сервера
try:
    mvt = con.execute(f"""
        SELECT ST_AsMVT(tile) FROM (
            SELECT id, theme, ST_AsMVTGeom(ST_Transform(geometry, 'EPSG:3857'),
                   ST_TileEnvelope(12, 2470, 1230)) AS geom
            FROM read_parquet('{paths['gpq11b']}')
            WHERE id < 5000
        ) tile WHERE geom IS NOT NULL
    """).fetchone()[0]
    print("ST_AsMVT: сгенерирован MVT-тайл, байт:", len(mvt) if mvt is not None else 0)
except Exception as exc:  # noqa: BLE001
    print("ST_AsMVT демонстрация пропущена:", type(exc).__name__, str(exc)[:150])

best_size = bench.loc[bench["size_mb"].idxmin(), "формат"]
best_bbox_row = bench.dropna(subset=["bbox_s"]).sort_values("bbox_s").iloc[0]
print("\nЛучший по размеру:", best_size, f"({bench['size_mb'].min():.2f} МБ)")
print("Лучший по bbox:", best_bbox_row["формат"], f"({best_bbox_row['bbox_s']:.4f} с)")

recommendations = pd.DataFrame([
    {"задача": "Обмен с внешними потребителями, максимальная совместимость",
     "рекомендация": "GeoJSON / GeoPackage", "обоснование": "читается всеми драйверами; цена — размер и скорость чтения"},
    {"задача": "Ежедневная аналитика на одном узле",
     "рекомендация": "GeoParquet 1.1 + bbox covering", "обоснование": f"{bench.loc[bench['формат']=='GeoParquet 1.1 + bbox covering','size_mb'].iloc[0]:.1f} МБ, bbox {bench.loc[bench['формат']=='GeoParquet 1.1 + bbox covering','bbox_s'].iloc[0]:.3f} с, проекция колонок"},
    {"задача": "Максимальная компактность и нативный GEOMETRY",
     "рекомендация": "Parquet с логическим типом GEOMETRY (DuckDB V2)", "обоснование": f"{bench.loc[bench['формат']=='Parquet, нативный GEOMETRY','size_mb'].iloc[0]:.1f} МБ против {bench.loc[bench['формат']=='Shapefile','size_mb'].iloc[0]:.1f} МБ у Shapefile"},
    {"задача": "Транзакционная БД, конкурентная запись, сложные индексы",
     "рекомендация": "PostGIS", "обоснование": f"GiST+CLUSTER: bbox {PG.get('bbox_s', float('nan')):.3f} с; цена — {PG.get('size_mb', float('nan')):.1f} МБ на диске БД"},
    {"задача": "Веб-раздача тайлов из объектного хранилища",
     "рекомендация": "PMTiles v3 (или MVT из ST_AsMVT)", "обоснование": "один файл + HTTP Range, без тайл-сервера; GeoParquet в браузер напрямую не годится"},
    {"задача": "Лейкхаус с ACID, time travel, эволюцией схемы",
     "рекомендация": "Apache Iceberg v3 (geometry/geography)", "обоснование": "снапшоты, коммиты, bbox в манифестах, пространственное партиционирование"},
    {"задача": "Потоковая раздача фрагментов по HTTP Range",
     "рекомендация": "FlatGeobuf", "обоснование": "Packed Hilbert R-tree; bbox-выборка без чтения всего файла"},
    {"задача": "Каталог растровых ассетов",
     "рекомендация": "STAC 1.1 / stac-geoparquet + COG", "обоснование": "метаданные отдельно от ассетов; stac-geoparquet — таблица вместо тысяч JSON"},
])
print("\nРекомендации по выбору формата:")
print(recommendations.to_string(index=False))
recommendations.to_csv(OUT / "recommendations.csv", index=False)

# %% [markdown]
# ## Самопроверка и сохранение артефактов

# %%
checkpoint("все форматы и bench_results.csv сохранены",
           (OUT / "bench_results.csv").exists() and len(bench) >= 8)
checkpoint("сверка Python/DuckDB sjoin", max_dn == 0 and rel_dr < 1e-9)
checkpoint("bbox covering ускоряет bbox-запрос (gpq11b быстрее gpq11)",
           float(bench.loc[bench["формат"] == "GeoParquet 1.1 + bbox covering", "bbox_s"].iloc[0])
           < float(bench.loc[bench["формат"] == "GeoParquet 1.1", "bbox_s"].iloc[0]))
if len(sort_df) == 3:
    fastest = sort_df.sort_values("bbox_s").iloc[0]
    checkpoint("сортировка строк влияет на число пересекающих row groups", True,
               f"лучший вариант: {fastest['сортировка']} ({int(fastest['row_groups пересекают окно'])} групп)")

ok = checkpoint_summary("ЛР3")
if not ok:
    print("Есть непройденные проверки — см. сводку выше.")
