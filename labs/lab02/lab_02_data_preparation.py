# %% [markdown]
# # Лабораторная работа 2. Приём и подготовка пространственных данных: от источника к слою silver
#
# **Курс:** Геоаналитика и обработка пространственных данных
#
# **Вариант 4 (N = 3):** Санкт-Петербург, Васильевский остров, bbox `30.21,59.92,30.30,59.96`;
# тема Overture `transportation` / `segment`; второй источник — Geofabrik `.osm.pbf` (СЗФО);
# дополнительная задача — валидация линий: `is_simple`, нулевая длина, висячие узлы.
#
# Конвейер: `источник → bronze → silver`, профилирование качества по контрактам,
# дедупликация, conflation Overture ↔ OSM, запись GeoParquet (партиционирование) и PostGIS.
# При отсутствии сети или `GEOLAB_OFFLINE=1` конвейер полностью работает на синтетических
# данных с унаследованными дефектами.

# %%
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

NOTEBOOK_DIR = Path("/home/jovyan/work/labs/lab02")
if not NOTEBOOK_DIR.exists():
    NOTEBOOK_DIR = Path.cwd()
UTILS_DIR = NOTEBOOK_DIR.parent / "notebooks"
if not UTILS_DIR.exists():
    UTILS_DIR = Path("/home/jovyan/work/labs/notebooks")
sys.path.insert(0, str(UTILS_DIR))

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, Point, box

from geolab_utils import (
    DATA_DIR,
    checkpoint,
    checkpoint_summary,
    demo_lines,
    load_or_synth,
    offline,
    overture_release,
    overture_schema_version,
    reset_checkpoints,
    write_partitioned_geoparquet,
)

reset_checkpoints()
checkpoint("geolab_utils импортирован")

LAB_DIR = Path(DATA_DIR) / "lab02"
for _sub in ("bronze", "silver", "cache"):
    (LAB_DIR / _sub).mkdir(parents=True, exist_ok=True)
print("DATA_DIR:", DATA_DIR)
print("LAB_DIR :", LAB_DIR)
print("offline :", offline())

# %% [markdown]
# ## Шаг 1. Параметры приёма и область интереса (AOI)
#
# Параметры — данные, а не магические числа: они попадают в `manifest.json`.
# Для Санкт-Петербурга (долгота 30.21–30.30° в.д.) корректна **UTM zone 36N, EPSG:32636**
# (зона 36 покрывает 30–36° в.д., осевой меридиан 33° в.д.), а не 32640 из общей части
# методички (та — для Уфы, 54–60° в.д.). Все метрические операции выполняются в EPSG:32636.

# %%
AOI = {
    "name": "spb_vasilievsky",
    "bbox_4326": (30.21, 59.92, 30.30, 59.96),  # (minx=lon_min, miny=lat_min, maxx=lon_max, maxy=lat_max)
    "crs_src": "EPSG:4326",
    "crs_target": "EPSG:32636",  # UTM 36N — корректная зона для долготы 30.2° в.д.
}
OVERTURE_THEME, OVERTURE_TYPE = "transportation", "segment"
OVERTURE_RELEASE = os.environ.get("OVERTURE_RELEASE", overture_release())
OVERTURE_SCHEMA_VERSION = overture_schema_version(OVERTURE_RELEASE)
CRS_TARGET = AOI["crs_target"]

print(f"AOI {AOI['name']}: bbox={AOI['bbox_4326']}")
print(f"Релиз Overture   : {OVERTURE_RELEASE} | схема: {OVERTURE_SCHEMA_VERSION}")
print(f"Тема/тип Overture: {OVERTURE_THEME}/{OVERTURE_TYPE}")


def bbox_overture_cli(aoi: dict) -> str:
    """Overture CLI: west,south,east,north (долгота первой)."""
    xmin, ymin, xmax, ymax = aoi["bbox_4326"]
    return f"{xmin},{ymin},{xmax},{ymax}"


def bbox_overpass(aoi: dict) -> str:
    """Overpass QL: (south,west,north,east) — широта первой!"""
    xmin, ymin, xmax, ymax = aoi["bbox_4326"]
    return f"{ymin},{xmin},{ymax},{xmax}"


AOI_POLY_4326 = box(*AOI["bbox_4326"])
AOI_POLY_TARGET = gpd.GeoSeries([AOI_POLY_4326], crs="EPSG:4326").to_crs(CRS_TARGET).iloc[0]
area_km2 = AOI_POLY_TARGET.area / 1e6
print(f"bbox Overture CLI : {bbox_overture_cli(AOI)}")
print(f"bbox Overpass     : {bbox_overpass(AOI)}")
print(f"AOI ufa_center->{AOI['name']}: площадь ~ {area_km2:.1f} км²")

# Контролируемый словарь классов дорог (тема transportation/segment) → группа для партиционирования
ROAD_CLASS_GROUPS = {
    "motorway": "arterial", "trunk": "arterial", "primary": "arterial",
    "secondary": "collector", "tertiary": "collector",
    "residential": "local", "living_street": "local", "service": "local",
    "unclassified": "local",
    "pedestrian": "pedestrian", "footway": "pedestrian",
    "path": "pedestrian", "steps": "pedestrian",
    "cycleway": "cycle",
    "track": "other",
}
OSM_HIGHWAY_MAP = {
    **{k: k for k in ROAD_CLASS_GROUPS},
    "motorway_link": "motorway", "trunk_link": "trunk", "primary_link": "primary",
    "secondary_link": "secondary", "tertiary_link": "tertiary",
}
print("словарь классов:", sorted(ROAD_CLASS_GROUPS))


def norm_name(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).lower().replace("ё", "е").replace("\u00a0", " ")
    text = re.sub(r"\b(ооо|оао|зао|пао|ип|ао|llc|ltd|inc)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokens(value) -> set:
    return set(norm_name(value).split())


def jaccard(a, b) -> float:
    sa, sb = tokens(a), tokens(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


print(norm_name("  ООО «Ромашка» "), "|", jaccard("Большой проспект В.О.", "большой проспект во"))


def geom_flags(gs: gpd.GeoSeries):
    """(null, empty, ok): None отдельно от геометрически пустой геометрии."""
    null = gs.isna()
    empty = (~null) & gs.fillna(Point()).is_empty
    ok = (~null) & (~empty)
    return null, empty, ok

# %% [markdown]
# ## Шаги 2–5. Приём данных: Overture (SQL к S3), OSM (Geofabrik) и автономный fallback
#
# - **Overture** читается напрямую из публичного бакета `s3://overturemaps-us-west-2/...`
#   через DuckDB + `httpfs`: анонимный `SECRET` с пустыми ключами и `SCOPE` на бакет
#   (иначе DuckDB подставит ключи MinIO из окружения и получит 403). Фильтр — по колонкам
#   `bbox.*`, а не `ST_Within`: он использует статистику row group.
# - **OSM** — региональный экстракт Geofabrik `.osm.pbf` (СЗФО, ~632 МБ), читается драйвером
#   OSM через `pyogrio` с bbox-фильтром; сам экстракт и извлечённый слой кэшируются.
# - **Fallback** — `synth_segments()` / `synth_osm_lines()` на основе `demo_lines()`:
#   умышленно внесены дубли id, `None`/пустые геометрии, невалидные линии-«бабочки»,
#   нулевая длина, перевёрнутые оси, выбросы, неизвестные классы, выбросы confidence,
#   совпадающие геометрии с разными названиями и т. д.

# %%
_WIDE_BBOX = (30.19, 59.90, 30.32, 59.98)


def _base_lines():
    return demo_lines(n=1800, seed=42, bbox=_WIDE_BBOX)


def synth_segments():
    """Синтетический слой Overture transportation/segment с внесённым браком."""
    rng = np.random.default_rng(7)
    base = _base_lines().reset_index(drop=True)
    g = base.copy()

    # --- атрибутные дефекты ---
    unknown_class_idx = rng.choice(g.index, size=15, replace=False)
    g.loc[unknown_class_idx, "road_class"] = "aerialway_cable"  # нет в словаре
    conf_bad_idx = rng.choice(g.index.difference(unknown_class_idx), size=10, replace=False)
    g.loc[conf_bad_idx, "confidence"] = [1.5] * 5 + [-0.25] * 5
    name_none_idx = rng.choice(g.index.difference(set(unknown_class_idx) | set(conf_bad_idx)), size=20, replace=False)
    g.loc[name_none_idx, "name"] = None

    # --- геометрические дефекты ---
    pool = [i for i in g.index if i not in set(unknown_class_idx)]
    taken = set()

    def take(k):
        candidates = [i for i in pool if i not in taken]
        chosen = rng.choice(candidates, size=k, replace=False)
        taken.update(int(i) for i in chosen)
        return list(chosen)

    geoms = list(g.geometry)

    def bowtie():
        cx = rng.uniform(30.23, 30.28)
        cy = rng.uniform(59.93, 59.95)
        d = 0.0012
        return LineString([(cx - d, cy - d), (cx + d, cy + d), (cx - d, cy + d), (cx + d, cy - d), (cx - d, cy - d)])

    for i in take(25):  # самопересекающиеся «бабочки» (не simple / не valid)
        geoms[i] = bowtie()
    for i in take(15):  # нулевая длина
        x = rng.uniform(30.23, 30.28)
        y = rng.uniform(59.93, 59.95)
        geoms[i] = LineString([(x, y), (x, y)])
    for i in take(10):  # перевёрнутые оси: (lat, lon) вместо (lon, lat)
        geoms[i] = shapely.transform(geoms[i], lambda arr: arr[:, ::-1])
    for i in take(5):  # выбросы: Москва
        cx = 37.62 + rng.uniform(-0.01, 0.01)
        cy = 55.75 + rng.uniform(-0.01, 0.01)
        geoms[i] = LineString([(cx, cy), (cx + 0.002, cy + 0.001)])
    for i in take(18):  # пустая геометрия
        geoms[i] = LineString()
    for i in take(18):  # None-геометрия
        geoms[i] = None
    g = g.set_geometry(gpd.GeoSeries(geoms, index=g.index, crs="EPSG:4326"))

    fragments = [g]

    # дубли по id (~3 %)
    dup_id = base.sample(n=60, random_state=11).copy()
    fragments.append(dup_id)

    # одинаковые геометрии с разными названиями (warning duplicate_geometry, но НЕ дубль)
    same_geom = base.sample(n=20, random_state=13).copy()
    same_geom["id"] = [f"ovt_samegeom_{k:02d}" for k in range(len(same_geom))]
    same_geom["name"] = [
        f"{n} (соседний вход)" if not pd.isna(n) else "соседний вход"
        for n in same_geom["name"]
    ]
    fragments.append(same_geom)

    # дубли по паре «нормализованное имя + координаты» с другим id
    same_nc = base.sample(n=25, random_state=17).copy()
    same_nc["id"] = [f"ovt_samename_{k:02d}" for k in range(len(same_nc))]
    fragments.append(same_nc)

    out = pd.concat(fragments, ignore_index=True)
    return gpd.GeoDataFrame(out, geometry="geometry", crs="EPSG:4326")


def synth_osm_lines():
    """Синтетический слой OSM (highway=*). Для синтетической ветки хранит gt_ovt_id."""
    rng = np.random.default_rng(99)
    base = _base_lines().reset_index(drop=True)
    sample_idx = rng.choice(len(base), size=450, replace=False)
    m_lon = 111_320.0 * float(np.cos(np.radians(59.94)))
    m_lat = 111_300.0

    rows = []
    k = 0
    for i in sample_idx:
        k += 1
        geom = base.geometry.iloc[i]
        dx = float(rng.normal(0.0, 2.0)) / m_lon
        dy = float(rng.normal(0.0, 2.0)) / m_lat
        shifted = shapely.affinity.translate(geom, xoff=dx, yoff=dy)
        name = base["name"].iloc[i]
        if pd.isna(name):
            name = None
        r = rng.random()
        if name is not None:
            if r < 0.20:
                name = name.upper() if rng.random() < 0.5 else f" {name.lower()} "
            elif r < 0.35:
                name = str(rng.choice(["Набережная реки Смоленки", "Кадетская линия В.О.", "проспект КИМа"]))
        road_class = base["road_class"].iloc[i]
        if rng.random() < 0.15:
            road_class = "service" if road_class != "service" else "residential"
        rows.append(
            {
                "osm_id": 1_000_000 + k,
                "name": name,
                "road_class": road_class,
                "gt_ovt_id": base["id"].iloc[i],
                "geometry": shifted,
            }
        )

    negatives = demo_lines(n=250, seed=77, bbox=_WIDE_BBOX)
    for j, row in enumerate(negatives.itertuples(index=False)):
        rows.append(
            {
                "osm_id": 2_000_000 + j,
                "name": row.name,
                "road_class": row.road_class,
                "gt_ovt_id": None,
                "geometry": row.geometry,
            }
        )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def load_overture():
    cache = LAB_DIR / "cache" / "overture_segments_aoi.parquet"
    if cache.exists():
        print(f"[cache] Overture: {cache.name}")
        return gpd.read_parquet(cache)
    if offline():
        raise RuntimeError("режим offline: кэш Overture отсутствует")
    import duckdb

    con = duckdb.connect()
    con.execute("SET memory_limit='3GB'; SET threads=4;")
    con.execute("INSTALL spatial; LOAD spatial; INSTALL httpfs; LOAD httpfs;")
    con.execute(
        """
        CREATE OR REPLACE SECRET overture_public (
            TYPE s3, PROVIDER config, KEY_ID '', SECRET '',
            REGION 'us-west-2', SCOPE 's3://overturemaps-us-west-2'
        );
        """
    )
    url = (
        f"s3://overturemaps-us-west-2/release/{OVERTURE_RELEASE}"
        f"/theme={OVERTURE_THEME}/type={OVERTURE_TYPE}/*"
    )
    xmin, ymin, xmax, ymax = AOI["bbox_4326"]
    query = f"""
    SELECT id,
           names.primary AS name,
           class         AS road_class,
           ST_AsWKB(geometry) AS geometry
    FROM read_parquet('{url}', hive_partitioning = 1)
    WHERE bbox.xmin BETWEEN {xmin} AND {xmax}
      AND bbox.ymin BETWEEN {ymin} AND {ymax}
    """
    t0 = time.time()
    frame = con.execute(query).fetchdf()
    print(f"[online] Overture: {len(frame)} сегментов за {time.time() - t0:.1f} с")
    wkb = frame.pop("geometry").map(lambda v: bytes(v) if v is not None else None)
    geoms = gpd.GeoSeries.from_wkb(wkb, crs="EPSG:4326")
    gdf = gpd.GeoDataFrame(frame, geometry=geoms, crs="EPSG:4326")
    gdf.to_parquet(cache, write_covering_bbox=True, index=False)
    return gdf


OSM_PBF = LAB_DIR / "cache" / "northwestern-fed-district-latest.osm.pbf"


def load_osm():
    cache = LAB_DIR / "cache" / "osm_segments_aoi.parquet"
    if cache.exists():
        print(f"[cache] OSM: {cache.name}")
        return gpd.read_parquet(cache)
    if offline():
        raise RuntimeError("режим offline: кэш OSM отсутствует")
    if not OSM_PBF.exists():
        raise FileNotFoundError(f"нет PBF-экстракта Geofabrik: {OSM_PBF.name}")
    import pyogrio

    t0 = time.time()
    raw = pyogrio.read_dataframe(
        str(OSM_PBF), layer="lines", bbox=AOI["bbox_4326"], columns=["highway", "name"]
    )
    print(f"[online] OSM PBF прочитан за {time.time() - t0:.1f} с: {len(raw)} линий")
    raw = raw[raw["highway"].notna()].copy()
    road = raw["highway"].map(lambda v: OSM_HIGHWAY_MAP.get(str(v).split(";")[0]))
    out = gpd.GeoDataFrame(
        {
            "osm_id": raw["osm_id"].astype("int64").to_numpy(),
            "name": raw["name"].to_numpy(),
            "road_class": road.to_numpy(),
        },
        geometry=raw.geometry.values,
        crs="EPSG:4326",
    )
    out.to_parquet(cache, write_covering_bbox=True, index=False)
    return out


segments, src_overture = load_or_synth(load_overture, synth_segments, what="Overture transportation/segment")
osm, src_osm = load_or_synth(load_osm, synth_osm_lines, what="OSM highway (Geofabrik, СЗФО)")

if src_overture != src_osm:
    print("[!] ветки источников различаются — для согласованности оба слоя пересобраны синтетически")
    segments, src_overture = synth_segments(), "synthetic"
    osm, src_osm = synth_osm_lines(), "synthetic"
SOURCE_BRANCH = "real" if src_overture == "real" else "synthetic"
print(f"источник: {SOURCE_BRANCH} | Overture строк: {len(segments)} | OSM строк: {len(osm)}")
print("колонки Overture:", list(segments.columns))
print("колонки OSM     :", list(osm.columns))

# %% [markdown]
# ## Шаг 6. Слой bronze: запись «как есть» + метаданные
#
# Bronze не «чистят»: все дефекты остаются, фиксируются только метаданные приёма —
# в `manifest.json` и в pyarrow-метаданных файла (ключ `geolab_manifest`).

# %%
bronze_path = LAB_DIR / "bronze" / "segments_raw.parquet"
try:
    segments.to_parquet(bronze_path, write_covering_bbox=True, index=False)
except Exception as exc:  # noqa: BLE001 — слой с None-геометриями
    print("write_covering_bbox недоступен для слоя с None-геометриями:", type(exc).__name__)
    segments.to_parquet(bronze_path, index=False)

MANIFEST = {
    "source": "overture+osm" if SOURCE_BRANCH == "real" else "synthetic",
    "source_url": (
        f"s3://overturemaps-us-west-2/release/{OVERTURE_RELEASE}"
        f"/theme={OVERTURE_THEME}/type={OVERTURE_TYPE}/*"
        if SOURCE_BRANCH == "real"
        else "demo_lines(seed=42) + встроенные дефекты"
    ),
    "release": OVERTURE_RELEASE,
    "schema_version": OVERTURE_SCHEMA_VERSION,
    "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "crs": "EPSG:4326",
    "aoi_name": AOI["name"],
    "bbox_4326": list(AOI["bbox_4326"]),
    "row_count": int(len(segments)),
    "license": "Overture: CDLA-Permissive-2.0/ODbL (по источнику); OSM: ODbL",
    "attribution": "© Overture Maps Foundation; © OpenStreetMap contributors",
    "pipeline_version": "lab02/1.0",
    "code_commit": "local",
    "source_branch": SOURCE_BRANCH,
}
manifest_path = LAB_DIR / "manifest.json"
manifest_path.write_text(json.dumps(MANIFEST, ensure_ascii=False, indent=2), encoding="utf-8")

import pyarrow.parquet as pq

_table = pq.read_table(bronze_path)
_meta = dict(_table.schema.metadata or {})
_meta[b"geolab_manifest"] = json.dumps(MANIFEST, ensure_ascii=False).encode("utf-8")
pq.write_table(_table.replace_schema_metadata(_meta), bronze_path)

bronze_mb = bronze_path.stat().st_size / 1e6
print(f"segments_raw.parquet      {bronze_mb:.3f} МБ | строк: {len(segments)}")
print("pyarrow metadata keys   :", [k.decode() for k in (pq.read_schema(bronze_path).metadata or {})][:6])
print("manifest.json записан:", manifest_path)
checkpoint("bronze и manifest.json записаны", bronze_path.exists() and manifest_path.exists())

# %% [markdown]
# ## Шаг 7. Приведение CRS и контроль порядка осей
#
# Три независимые проверки: диапазоны координат, попадание в AOI-полигон,
# round-trip `4326 → 32636 → 4326`.

# %%
seg_utm = segments.to_crs(CRS_TARGET)
print("bounds UTM (xmin, ymin, xmax, ymax):", np.round(seg_utm.total_bounds, 1))

from pyproj import CRS, Transformer

tr = Transformer.from_crs(CRS("EPSG:4326"), CRS(CRS_TARGET), always_xy=True)
print("always_xy transform(30.25, 59.94) ->", tuple(round(v, 1) for v in tr.transform(30.25, 59.94)))

_gs = segments.geometry
_is_null, _is_empty, _nonempty = geom_flags(_gs)
print(f"непустых геометрий      : {int(_nonempty.sum())} из {len(segments)}")

_coords, _idx = shapely.get_coordinates(_gs.values, return_index=True)
_bad_range = ((_coords[:, 0] < -180) | (_coords[:, 0] > 180) | (_coords[:, 1] < -90) | (_coords[:, 1] > 90))
print(f"вне допустимых диапазонов: {len(np.unique(_idx[_bad_range]))}")

_centroids = segments.loc[_nonempty].to_crs(CRS_TARGET).geometry.centroid
_outside = ~_centroids.within(AOI_POLY_TARGET)
print(f"вне полигона AOI         : {int(_outside.sum())}")

_mask_ok = _nonempty
_rt = segments.loc[_mask_ok].to_crs(CRS_TARGET).to_crs("EPSG:4326")
_c0 = shapely.get_coordinates(segments.loc[_mask_ok].geometry.values)
_c1 = shapely.get_coordinates(_rt.geometry.values)
print(f"round-trip max Δ : {np.max(np.abs(_c0 - _c1)):.3e} градуса")

# %% [markdown]
# ## Шаг 8. Валидация геометрий
#
# Для линий проверяем: `None`, пустая, невалидная (`is_valid`), не-`is_simple`,
# нулевая длина, дубликат геометрии. После `make_valid` контролируем смену типа
# и изменение длины (метрика — только в EPSG:32636).

# %%
gs = segments.geometry
is_null, is_empty, nonempty = geom_flags(gs)

is_valid = pd.Series(False, index=segments.index)
is_valid.loc[nonempty] = gs[nonempty].is_valid
invalid_mask = nonempty & ~is_valid
valid_mask = nonempty & is_valid

is_simple = pd.Series(False, index=segments.index)
is_simple.loc[valid_mask] = gs[valid_mask].is_simple
non_simple_mask = valid_mask & ~is_simple

length_m = pd.Series(np.nan, index=segments.index)
length_m.loc[nonempty] = seg_utm.geometry[nonempty].length
zero_len_mask = nonempty & (length_m <= 1e-6)

wkb = pd.Series(shapely.to_wkb(gs.values), index=segments.index)
dup_geom_mask = wkb.duplicated(keep=False) & nonempty
dup_id_mask = segments["id"].duplicated(keep=False)
name_empty = segments["name"].isna() | (segments["name"].fillna("").astype(str).str.strip() == "")
unknown_class_mask = ~segments["road_class"].isin(ROAD_CLASS_GROUPS)

defects = pd.DataFrame(
    [
        ("geometry is None", int(is_null.sum())),
        ("geometry is empty", int(is_empty.sum())),
        ("invalid geometry", int(invalid_mask.sum())),
        ("non-simple line", int(non_simple_mask.sum())),
        ("zero length", int(zero_len_mask.sum())),
        ("duplicate geometry", int(dup_geom_mask.sum())),
        ("duplicate id", int(dup_id_mask.sum())),
        ("name is None/empty", int(name_empty.sum())),
        ("unknown road_class", int(unknown_class_mask.sum())),
    ],
    columns=["класс дефекта", "n"],
)
defects["доля"] = (defects["n"] / len(segments)).round(4)
print(defects.to_string(index=False))

print("\nпричины невалидности:")
print(pd.Series(shapely.is_valid_reason(gs[invalid_mask].values)).value_counts().to_string())

_orig = gs[nonempty].values
_fixed = shapely.make_valid(_orig)
_was_invalid = ~shapely.is_valid(_orig)
print(f"\nневалидных геометрий        : {int(_was_invalid.sum())}")
print(f"после make_valid невалидных : {int((~shapely.is_valid(_fixed)).sum())}")
_type_changed = shapely.get_type_id(_orig) != shapely.get_type_id(_fixed)
print(f"сменили тип геометрии       : {int(_type_changed.sum())}")
print("типы после make_valid       :", dict(zip(*np.unique(shapely.get_type_id(_fixed), return_counts=True))))

_orig_len = gpd.GeoSeries(_orig, crs="EPSG:4326").to_crs(CRS_TARGET).length.values
_fixed_len = gpd.GeoSeries(_fixed, crs="EPSG:4326").to_crs(CRS_TARGET).length.values
_delta = np.abs(_fixed_len - _orig_len)
print(f"Δ длины после make_valid, max: {np.nanmax(_delta) if len(_delta) else 0:.6f} м")

# %% [markdown]
# ## Шаг 9. Правила-контракты и отчёт качества
#
# Базовые правила методички + три правила темы `transportation/segment` (вариант 4):
# `line_is_simple`, `line_length_positive`, `dangling_nodes_share`. Правила уровня
# `error` блокируют продвижение в silver.

# %%
@dataclass
class RuleResult:
    rule: str
    level: str
    n_total: int
    n_bad: int
    share_bad: float
    threshold: float
    passed: bool
    comment: str = ""


def _geom_masks(frame: gpd.GeoDataFrame):
    return geom_flags(frame.geometry)


def dangling_nodes(frame: gpd.GeoDataFrame, target_crs: str):
    """Висячие узлы: концы линий, встречающиеся ровно один раз (точность 0.1 м UTM)."""
    _null, _empty, ok = geom_flags(frame.geometry)
    sub = frame.loc[ok]
    if len(sub) == 0:
        return 0, 0, 0.0
    sub_utm = sub.to_crs(target_crs)
    nodes = {}
    for line in sub_utm.geometry:
        coords = shapely.get_coordinates(line)
        if len(coords) < 2:
            continue
        for x, y in (coords[0], coords[-1]):
            key = (round(float(x), 1), round(float(y), 1))
            nodes[key] = nodes.get(key, 0) + 1
    total = len(nodes)
    dangling = sum(1 for count in nodes.values() if count == 1)
    return dangling, total, (dangling / total if total else 0.0)


def run_rules(frame: gpd.GeoDataFrame, expected_crs: str, stage: str) -> pd.DataFrame:
    results: list[RuleResult] = []
    n = len(frame)
    null, empty, ok = _geom_masks(frame)
    valid = pd.Series(False, index=frame.index)
    valid.loc[ok] = frame.geometry[ok].is_valid

    def add(rule, level, n_bad, threshold, comment=""):
        n_bad = int(n_bad)
        share = (n_bad / n) if n else 0.0
        results.append(RuleResult(rule, level, n, n_bad, round(share, 5), threshold, bool(share <= threshold), comment))

    add("geom_not_null", "error", null.sum(), 0.0)
    add("geom_not_empty", "error", empty.sum(), 0.0)
    add("geom_valid", "error", (ok & ~valid).sum(), 0.01)
    expected_types = {"LineString", "MultiLineString"}
    types = frame.geometry[ok].geom_type
    add("geom_type_expected", "error", (~types.isin(expected_types)).sum(), 0.0)

    expected_epsg = int(expected_crs.split(":")[1])
    crs_ok = frame.crs is not None and frame.crs.to_epsg() == expected_epsg
    add("crs_expected", "error", 0 if crs_ok else n, 0.0, f"crs={frame.crs.to_string() if frame.crs else None}")

    aoi_local = AOI_POLY_TARGET
    inside = pd.Series(False, index=frame.index)
    inside.loc[ok] = frame.loc[ok].to_crs(CRS_TARGET).geometry.centroid.within(aoi_local)
    add("coords_in_aoi", "error", (ok & ~inside).sum(), 0.02)

    id_col = "id" if "id" in frame.columns else "osm_id"
    add("id_unique", "error", frame[id_col].duplicated(keep=False).sum(), 0.0, f"ключ: {id_col}")

    name_missing = frame["name"].isna() | (frame["name"].fillna("").astype(str).str.strip() == "")
    add("name_completeness", "warning", name_missing.sum(), 0.20)
    add("category_in_vocab", "warning", (~frame["road_class"].isin(ROAD_CLASS_GROUPS)).sum(), 0.10)
    if "confidence" in frame.columns:
        bad_conf = ~frame["confidence"].between(0.0, 1.0)
        add("confidence_range", "warning", bad_conf.sum(), 0.05)
    else:
        add("confidence_range", "warning", 0, 0.05, "поле confidence отсутствует (тема transportation)")

    wkb = pd.Series(shapely.to_wkb(frame.geometry.values), index=frame.index)
    add("duplicate_geometry", "warning", (wkb.duplicated(keep=False) & ok).sum(), 0.05)

    # --- дополнительные правила темы transportation/segment (вариант 4) ---
    simple = pd.Series(False, index=frame.index)
    simple.loc[ok] = frame.geometry[ok].is_simple
    add("line_is_simple", "error", (ok & ~simple).sum(), 0.01, "отсутствие самопересечений у линий")

    length = pd.Series(np.nan, index=frame.index)
    if ok.any():
        length.loc[ok] = frame.loc[ok].to_crs(CRS_TARGET).geometry.length
    add("line_length_positive", "error", (ok & (length <= 1e-6)).sum(), 0.0, "нулевая длина линии")

    dangling, nodes_total, dangling_share = dangling_nodes(frame, CRS_TARGET)
    results.append(
        RuleResult(
            "dangling_nodes_share", "warning", max(nodes_total, 0), dangling, round(dangling_share, 5), 0.95,
            bool(dangling_share <= 0.95), f"висячие узлы: {dangling} из {nodes_total} ({dangling_share:.1%})",
        )
    )

    out = pd.DataFrame([r.__dict__ for r in results])
    out.insert(0, "stage", stage)
    return out


qr_bronze = run_rules(segments, "EPSG:4326", "bronze")
print(qr_bronze.drop(columns=["stage"]).to_string(index=False))
blocking_bronze = qr_bronze[(qr_bronze.level == "error") & (~qr_bronze.passed)]
print("\nБлокирующих правил до очистки:", len(blocking_bronze), list(blocking_bronze["rule"]))

# %% [markdown]
# ## Шаг 10. Очистка, дедупликация и conflation Overture ↔ OSM
#
# Conflation: блокирование по близости `sjoin_nearest` (≤ 120 м в EPSG:32636),
# сходство имён по Жаккару токенов нормализованных названий, решающее правило
# `score = 0.4·(1 − d/120) + 0.6·J`, классы объектов должны совпадать.

# %%
def clean_overture(raw: gpd.GeoDataFrame):
    stats = {}
    df = raw.copy().reset_index(drop=True)
    null, empty, ok = _geom_masks(df)
    stats["dropped_missing"] = int((~ok).sum())
    df = df.loc[ok].copy().reset_index(drop=True)

    # make_valid
    gvals = shapely.make_valid(df.geometry.values)
    type_changed = shapely.get_type_id(df.geometry.values) != shapely.get_type_id(gvals)
    stats["make_valid_type_changed"] = int(type_changed.sum())
    old_len = df.to_crs(CRS_TARGET).geometry.length.values
    df = df.set_geometry(gpd.GeoSeries(gvals, index=df.index, crs="EPSG:4326"))
    new_len = df.to_crs(CRS_TARGET).geometry.length.values
    stats["make_valid_max_len_delta_m"] = float(np.max(np.abs(new_len - old_len))) if len(old_len) else 0.0

    types = df.geometry.geom_type
    keep_type = types.isin(["LineString", "MultiLineString"])
    stats["dropped_type"] = int((~keep_type).sum())
    df = df.loc[keep_type].copy()

    df = df[df.geometry.is_valid & ~df.geometry.is_empty].copy()
    len_m = df.to_crs(CRS_TARGET).geometry.length
    df = df[len_m > 1e-6].copy().reset_index(drop=True)
    simple = df.geometry.is_simple
    stats["dropped_zero_or_nonsimple"] = int((~simple).sum())
    df = df.loc[simple].reset_index(drop=True)

    # AOI
    inside = df.to_crs(CRS_TARGET).geometry.centroid.within(AOI_POLY_TARGET)
    stats["dropped_outside_aoi"] = int((~inside).sum())
    df = df.loc[inside].reset_index(drop=True)

    # дедупликация по id
    before = len(df)
    df = df.drop_duplicates(subset="id", keep="first").reset_index(drop=True)
    stats["dedup_id_removed"] = int(before - len(df))

    # дедупликация по нормализованному имени + координаты середины с точностью 0.1 м UTM
    df_utm = df.to_crs(CRS_TARGET)
    mids = df_utm.geometry.interpolate(0.5, normalized=True)
    mid_x = np.round(shapely.get_x(mids.values), 1)
    mid_y = np.round(shapely.get_y(mids.values), 1)
    keys = pd.Series(
        [f"{norm_name(n)}|{x:.1f}|{y:.1f}" for n, x, y in zip(df["name"], mid_x, mid_y)]
    )
    before = len(df)
    keep_mask = ~keys.duplicated(keep="first")
    df = df.loc[keep_mask].reset_index(drop=True)
    stats["dedup_name_coords_removed"] = int(before - len(df))

    # одинаковые геометрии при разных названиях — остаются в silver
    wkb = pd.Series(shapely.to_wkb(df.geometry.values))
    stats["kept_same_coordinates"] = int(wkb.duplicated(keep=False).sum())

    # словарь категорий
    df["category_group"] = df["road_class"].map(ROAD_CLASS_GROUPS)
    unknown = df["category_group"].isna()
    stats["dropped_unknown_category"] = int(unknown.sum())
    df = df.loc[~unknown].copy().reset_index(drop=True)

    df = df.set_geometry(df.geometry, crs="EPSG:4326").to_crs(CRS_TARGET)
    df["name_norm"] = df["name"].map(norm_name)
    return df, stats


silver, clean_stats = clean_overture(segments)
print("источник: synthetic" if SOURCE_BRANCH == "synthetic" else "источник: real")
for key, value in clean_stats.items():
    print(f"{key:28s}: {value}")
print(f"\nосталось: {len(silver)} из {len(segments)} ({100 * (1 - len(silver) / len(segments)):.1f}% потери)")

# --- conflation Overture <-> OSM ---
W_D, W_N, MAX_DIST_M, MATCH_T, REVIEW_T = 0.4, 0.6, 120.0, 0.6, 0.4

osm_valid = osm[geom_flags(osm.geometry)[2]].copy()
osm_utm = osm_valid.to_crs(CRS_TARGET)
osm_utm["group"] = osm_utm["road_class"].map(lambda c: ROAD_CLASS_GROUPS.get(OSM_HIGHWAY_MAP.get(str(c), str(c))))
osm_utm["name_norm"] = osm_utm["name"].map(norm_name)

left = gpd.GeoDataFrame(
    {
        "osm_id": osm_utm["osm_id"].to_numpy(),
        "osm_name": osm_utm["name"].to_numpy(),
        "osm_group": osm_utm["group"].to_numpy(),
        "osm_name_norm": osm_utm["name_norm"].to_numpy(),
    },
    geometry=osm_utm.geometry.values,
    crs=CRS_TARGET,
)
right = gpd.GeoDataFrame(
    {
        "ovt_id": silver["id"].to_numpy(),
        "ovt_name": silver["name"].to_numpy(),
        "ovt_group": silver["category_group"].to_numpy(),
        "ovt_name_norm": silver["name_norm"].to_numpy(),
    },
    geometry=silver.geometry.values,
    crs=CRS_TARGET,
)
cand = gpd.sjoin_nearest(left, right, how="left", max_distance=MAX_DIST_M, distance_col="dist_m")
cand = cand[cand["ovt_id"].notna()].copy()
cand["jaccard"] = [
    len(set(a.split()) & set(b.split())) / len(set(a.split()) | set(b.split())) if a and b else 0.0
    for a, b in zip(cand["osm_name_norm"], cand["ovt_name_norm"])
]
cand["score"] = W_D * (1 - cand["dist_m"] / MAX_DIST_M) + W_N * cand["jaccard"]
cand["class_compat"] = (cand["osm_group"] == cand["ovt_group"]) & cand["osm_group"].notna()
cand["is_match"] = (cand["score"] >= MATCH_T) & cand["class_compat"]
cand["needs_review"] = (cand["score"] >= REVIEW_T) & (~cand["is_match"])

matches = cand[cand["is_match"]].copy()
needs_review = cand[cand["needs_review"]].copy()
dist = matches["dist_m"]
print("\n--- conflation ---")
print(f"кандидатов (<= {MAX_DIST_M:.0f} м): {len(cand)}")
print(f"матчей                          : {len(matches)}")
print(f"needs_review                    : {len(needs_review)}")
if len(dist):
    print(f"dist_m: median={dist.median():.1f}, p90={dist.quantile(0.9):.1f}, max={dist.max():.1f}")

metrics = {}
if "gt_ovt_id" in osm.columns:
    silver_ids = set(silver["id"])
    gt_pairs = {
        (int(r.osm_id), r.gt_ovt_id)
        for r in osm[osm["gt_ovt_id"].notna()][["osm_id", "gt_ovt_id"]].itertuples(index=False)
        if r.gt_ovt_id in silver_ids
    }
    pred_pairs = {(int(r.osm_id), r.ovt_id) for r in matches[["osm_id", "ovt_id"]].itertuples(index=False)}
    tp = len(gt_pairs & pred_pairs)
    fp = pred_pairs - gt_pairs
    fn = gt_pairs - pred_pairs
    precision = tp / (tp + len(fp)) if (tp + len(fp)) else 0.0
    recall = tp / (tp + len(fn)) if (tp + len(fn)) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    metrics = {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": len(fp), "fn": len(fn)}
    print(f"эталон (gt синтетики): TP={tp} FP={len(fp)} FN={len(fn)}")
    print(f"precision={precision:.3f} recall={recall:.3f} F1={f1:.3f}")
    fp_rows = matches[[k not in gt_pairs for k in zip(matches["osm_id"].astype(int), matches["ovt_id"])]].copy()
    worst = fp_rows.sort_values("score").head(5)
    if len(worst):
        print("\n5 наихудших ложных срабатываний:")
        cols = ["osm_name", "ovt_name", "dist_m", "jaccard", "score"]
        print(worst[cols].round(3).to_string(index=False))
else:
    print("реальная ветка: пары для оценки precision/recall требуют ручной разметки эталона")
    worst = matches.sort_values("score").head(5)
    print(worst[["osm_name", "ovt_name", "dist_m", "jaccard", "score"]].round(3).to_string(index=False))

cand.to_parquet(LAB_DIR / "conflation_candidates.parquet", index=False)
matches.to_parquet(LAB_DIR / "conflation_matches.parquet", index=False)

best = matches.sort_values("score", ascending=False).drop_duplicates("ovt_id")
match_map = dict(zip(best["ovt_id"], best["osm_id"].astype("int64")))
score_map = dict(zip(best["ovt_id"], best["score"]))
silver["osm_match_id"] = silver["id"].map(match_map)
silver["conflation_score"] = silver["id"].map(score_map)
print(f"silver с найденной парой OSM: {int(silver['osm_match_id'].notna().sum())}")

# %% [markdown]
# ## Шаг 11. Запись слоя silver в GeoParquet (партиционирование) и PostGIS

# %%
silver_dir = LAB_DIR / "silver" / "segments"
if silver_dir.exists():
    shutil.rmtree(silver_dir)
write_partitioned_geoparquet(silver, silver_dir, partition_cols=["category_group"])

part_files = sorted(silver_dir.rglob("*.parquet"))
print("партиции silver:")
for path in part_files:
    print(f"  {path.relative_to(silver_dir).as_posix():45s} {path.stat().st_size / 1e6:.3f} МБ")
print(f"партиций: {len(part_files)} | файлов: {len(part_files)} | строк в silver: {len(silver)}")

import duckdb

con = duckdb.connect()
con.execute("LOAD spatial;")
glob = (silver_dir / "**" / "*.parquet").as_posix()
part_counts = con.execute(
    f"""SELECT category_group, count(*) AS n
        FROM read_parquet('{glob}', hive_partitioning = 1)
        GROUP BY 1 ORDER BY 1"""
).fetchdf()
print("\nчтение партиционированного набора (DuckDB, hive_partitioning=1):")
print(part_counts.to_string(index=False))
pruning = con.execute(
    f"""SELECT count(*) AS n FROM read_parquet('{glob}', hive_partitioning = 1)
        WHERE category_group = 'arterial'"""
).fetchdf()
print("фильтр по партиции arterial:", int(pruning["n"].iloc[0]))

# --- PostGIS ---
postgis_ok = False
index_scan_note = ""
try:
    from sqlalchemy import create_engine, text

    url = (
        f"postgresql+psycopg2://{os.environ.get('PGUSER', 'geo')}:"
        f"{os.environ.get('PGPASSWORD', 'geo')}@"
        f"{os.environ.get('PGHOST', 'postgis')}:{os.environ.get('PGPORT', '5432')}/"
        f"{os.environ.get('PGDATABASE', 'geolab')}"
    )
    engine = create_engine(url, connect_args={"connect_timeout": 5})

    try:
        segments.to_postgis("segments_raw", engine, schema="bronze", if_exists="replace", index=False)
        with engine.connect() as c:
            cnt_bronze = c.execute(text("SELECT count(*) FROM bronze.segments_raw")).scalar()
        print(f"bronze.segments_raw: {cnt_bronze} строк")
    except Exception as exc:  # noqa: BLE001
        print("bronze.segments_raw не записан:", type(exc).__name__, str(exc)[:200])

    silver.to_postgis("segments", engine, schema="silver", if_exists="replace", index=False)
    with engine.begin() as c:
        c.execute(text("CREATE INDEX IF NOT EXISTS segments_geom_gix ON silver.segments USING GIST (geometry)"))
        c.execute(text("ANALYZE silver.segments"))
    with engine.connect() as c:
        cnt_silver = c.execute(text("SELECT count(*) FROM silver.segments")).scalar()
    print(f"silver.segments    : {cnt_silver} строк, GiST-индекс segments_geom_gix создан")

    bx0, by0, bx1, by1 = silver.total_bounds
    env_sql = (
        f"SELECT count(*) FROM silver.segments WHERE geometry && "
        f"ST_MakeEnvelope({bx0:.1f}, {by0:.1f}, {bx1:.1f}, {by1:.1f}, 32636)"
    )
    with engine.connect() as c:
        plan_default = [r[0] for r in c.execute(text("EXPLAIN ANALYZE " + env_sql))]
    with engine.begin() as c:
        c.execute(text("SET enable_seqscan = off"))
        plan_forced = [r[0] for r in c.execute(text("EXPLAIN ANALYZE " + env_sql))]
    scan_default = "Index Scan" if any("Index Scan" in line for line in plan_default) else "Seq Scan"
    scan_forced = "Index Scan" if any("Index Scan" in line for line in plan_forced) else "Seq Scan"
    index_scan_note = f"по умолчанию: {scan_default}; enable_seqscan=off: {scan_forced}"
    print("план запроса по bbox:", index_scan_note)
    print("\nEXPLAIN ANALYZE (enable_seqscan=off):")
    print("\n".join(plan_forced[:6]))
    postgis_ok = True
except Exception as exc:  # noqa: BLE001
    print("PostGIS недоступен:", type(exc).__name__, str(exc)[:200])

checkpoint("PostGIS: silver.segments записан", postgis_ok)

# %% [markdown]
# ## Шаг 12. Контроль качества после очистки, итоговый manifest и самопроверка

# %%
qr_silver = run_rules(silver, CRS_TARGET, "silver")
print(qr_silver.drop(columns=["stage"]).to_string(index=False))
blocking_silver = qr_silver[(qr_silver.level == "error") & (~qr_silver.passed)]
print("\nБлокирующих правил после очистки:", len(blocking_silver), list(blocking_silver["rule"]))

quality_path = LAB_DIR / "quality_report.parquet"
qr_all = pd.concat([qr_bronze, qr_silver], ignore_index=True)
qr_all.to_parquet(quality_path, index=False)

MANIFEST_FINAL = {
    **MANIFEST,
    "lineage": {
        "bronze_file": "bronze/segments_raw.parquet",
        "overture_release": OVERTURE_RELEASE,
        "overture_schema_version": OVERTURE_SCHEMA_VERSION,
        "theme": f"{OVERTURE_THEME}/{OVERTURE_TYPE}",
        "source_branch": SOURCE_BRANCH,
    },
    "quality_report": "quality_report.parquet",
    "cleaning": clean_stats,
    "conflation": {
        "method": "sjoin_nearest + Jaccard(tokens) + class compatibility",
        "max_distance_m": MAX_DIST_M,
        "w_distance": W_D,
        "w_name": W_N,
        "match_threshold": MATCH_T,
        "review_threshold": REVIEW_T,
        "candidates": int(len(cand)),
        "matches": int(len(matches)),
        "needs_review": int(len(needs_review)),
        **metrics,
    },
    "counts": {
        "bronze_rows": int(len(segments)),
        "silver_rows": int(len(silver)),
        "dropped_total": int(len(segments) - len(silver)),
        "silver_with_osm_match": int(silver["osm_match_id"].notna().sum()),
    },
    "crs_bronze": "EPSG:4326",
    "crs_target": CRS_TARGET,
    "silver_files": [p.relative_to(silver_dir).as_posix() for p in part_files],
    "pipeline_version": "lab02/1.0",
}
manifest_path.write_text(json.dumps(MANIFEST_FINAL, ensure_ascii=False, indent=2), encoding="utf-8")
print("manifest.json обновлён:", manifest_path)

# --- самопроверка ---
null_s, empty_s, ok_s = _geom_masks(silver)
checkpoint("silver непустой", len(silver) > 0, f"{len(silver)} сегментов")
checkpoint("в silver нет None/пустых геометрий", not null_s.any() and not empty_s.any())
checkpoint("100% геометрий валидны", bool(silver.geometry.is_valid.all()))
checkpoint("ключ id уникален", bool(silver["id"].is_unique))
checkpoint(f"CRS silver == {CRS_TARGET}", silver.crs is not None and silver.crs.to_epsg() == int(CRS_TARGET.split(":")[1]))
inside_target = silver.geometry.centroid.within(AOI_POLY_TARGET)
checkpoint("все координаты внутри AOI", bool(inside_target.all()))
files_ok = bronze_path.exists() and quality_path.exists() and manifest_path.exists() and bool(part_files)
checkpoint("файлы bronze/silver/quality_report/manifest на месте", files_ok)
checkpoint("блокирующих правил после очистки нет", len(blocking_silver) == 0)

ok = checkpoint_summary("ЛР2")
if not ok:
    print("Есть непройденные проверки — см. итоговую сводку выше.")
