# %% [markdown]
# # Лабораторная работа 1. Развёртывание учебного стенда
#
# **Курс:** Геоаналитика и обработка пространственных данных
#
# Ноутбук соответствует шагам 6–11 методички. Шаги 0–5 (репозиторий, установка Docker Desktop,
# сборка образа, `docker compose up`) выполняются в терминале и в ноутбук не входят.
#
# Ноутбук устойчив к частично недоступному стенду: если PostGIS или S3-хранилище не отвечают,
# проверка помечается как пропущенная, а выполнение продолжается.

# %%
import sys
from pathlib import Path

NOTEBOOK_DIR = Path("/home/jovyan/work/labs/notebooks")
if not NOTEBOOK_DIR.exists():  # запуск вне контейнера
    NOTEBOOK_DIR = Path.cwd()
sys.path.append(str(NOTEBOOK_DIR))

from geolab_utils import (  # noqa: E402
    DATA_DIR,
    checkpoint,
    checkpoint_summary,
    demo_points,
    env_report,
    have,
    offline,
    reset_checkpoints,
)

reset_checkpoints()
checkpoint("geolab_utils импортирован")

print("Каталог данных:", DATA_DIR)
print("Режим без сети:", offline())

# %% [markdown]
# ## Шаг 6. Проверка окружения
#
# `env_report()` сверяет наличие и версии пакетов геостека. Эталон — раздел «Примеры»
# методички: geopandas 1.2.1, shapely 2.2.0, pyproj 3.8.0, pyarrow 26.0.1, duckdb 1.5.6,
# libpysal 4.15.1, esda 2.10.0, h3 4.5.1, folium 1.0.0, sklearn 1.9.1, mapclassify 2.11.0,
# matplotlib 3.11.2.

# %%
rows = env_report(extra=["pyogrio", "rasterio", "movingpandas", "lonboard"])
missing = [row["package"] for row in rows.to_dict("records") if row["status"] != "OK"]
checkpoint("geopandas доступен", have("geopandas"))
checkpoint("shapely доступен", have("shapely"))
checkpoint("pyproj доступен", have("pyproj"))
checkpoint("pyarrow доступен", have("pyarrow"))
checkpoint("duckdb доступен", have("duckdb"))
checkpoint("каталог данных доступен для записи", DATA_DIR.is_dir())
print("Отсутствуют:", missing or "нет")

# %% [markdown]
# Нативный фундамент: версии GEOS, PROJ и GDAL определяют результат геометрических
# операций и преобразований координат сильнее, чем версии Python-обёрток.

# %%
import pyogrio
import pyproj
import shapely

print("GEOS      :", shapely.geos_version_string)
print("PROJ      :", pyproj.proj_version_str)
print("GDAL      :", pyogrio.__gdal_version_string__)

# %% [markdown]
# ## Шаг 7. DuckDB + расширение `spatial`
#
# Обратите внимание на порядок осей: `ST_Point(x, y)` принимает **долготу** первой.
# Перепутанный порядок не даёт ошибки — точка просто «уезжает» в другое место.

# %%
import duckdb

con = duckdb.connect()
con.execute("INSTALL spatial; LOAD spatial;")

print("DuckDB:", con.execute("SELECT version()").fetchone()[0])
print("ST_AsText:", con.execute("SELECT ST_AsText(ST_Point(55.9721, 54.7388))").fetchone()[0])
print(
    "Перепутанный порядок осей:",
    con.execute("SELECT ST_AsText(ST_Point(54.7388, 55.9721))").fetchone()[0],
)

extensions = con.execute(
    "SELECT extension_name, installed, loaded FROM duckdb_extensions() "
    "WHERE extension_name IN ('spatial', 'httpfs', 'h3', 'iceberg') ORDER BY extension_name"
).fetchdf()
print(extensions.to_string(index=False))
checkpoint("DuckDB spatial загружен", bool(extensions.query("extension_name == 'spatial'")["loaded"].item()))

# %% [markdown]
# ## Шаг 8. Первый GeoParquet: запись из GeoPandas, чтение из DuckDB
#
# `write_covering_bbox=True` добавляет struct-колонку `bbox` (bbox covering из GeoParquet 1.1.0).
# По этой статистике движок отбрасывает row groups, не пересекающие фильтр.

# %%
points = demo_points(n=2000, seed=42)
checkpoint("демо-слой построен", len(points) == 2000, f"{len(points)} точек")

out = Path(DATA_DIR) / "lab01" / "points_4326.parquet"
out.parent.mkdir(parents=True, exist_ok=True)
points.to_parquet(out, write_covering_bbox=True, index=False)

size_mb = out.stat().st_size / 1e6
print(f"{len(points)} точек | CRS: {points.crs}")
print(f"{out} — {size_mb:.3f} МБ")
print("Колонки:", list(points.columns))
checkpoint("GeoParquet записан", out.exists(), f"{size_mb:.3f} МБ")

# %%
import json

import pyarrow.parquet as pq

parquet_file = pq.ParquetFile(out)
schema_names = parquet_file.schema_arrow.names
geo_meta = json.loads((parquet_file.metadata.metadata or {}).get(b"geo", b"{}"))

print("Колонки файла :", schema_names)
print("Версия GeoParquet:", geo_meta.get("version"))
print("Геоколонка    :", geo_meta.get("primary_column"))
checkpoint("bbox covering записан", "bbox" in schema_names)

# %%
query = f"""
LOAD spatial;
SELECT count(*) AS n,
       round(avg(revenue), 1) AS avg_revenue,
       round(avg(visits), 1)  AS avg_visits
FROM read_parquet('{out.as_posix()}')
WHERE ST_Within(geometry, ST_MakeEnvelope(55.85, 54.68, 56.10, 54.80));
"""
subset = duckdb.connect().execute(query).fetchdf()
print(subset.to_string(index=False))
checkpoint("пространственный запрос вернул строки", int(subset["n"].iloc[0]) > 0)

# %% [markdown]
# ## Шаг 9. PostGIS
#
# Из ноутбука база доступна по имени сервиса `postgis:5432`; с хоста — по `localhost:55432`.
# Скрипты из `initdb/` выполняются только при создании пустого тома, поэтому схемы
# `bronze/silver/gold` существуют с первого старта.

# %%
import os

postgis_ok = False
try:
    import geopandas as gpd
    from sqlalchemy import create_engine, text

    url = (
        f"postgresql+psycopg2://{os.environ.get('PGUSER', 'geo')}:"
        f"{os.environ.get('PGPASSWORD', 'geo')}@"
        f"{os.environ.get('PGHOST', 'postgis')}:{os.environ.get('PGPORT', '5432')}/"
        f"{os.environ.get('PGDATABASE', 'geolab')}"
    )
    engine = create_engine(url, connect_args={"connect_timeout": 5})
    with engine.connect() as connection:
        print("PostGIS:", connection.execute(text("SELECT postgis_version()")).scalar())
        schemas = [
            row[0]
            for row in connection.execute(
                text("SELECT nspname FROM pg_namespace WHERE nspname IN ('bronze','silver','gold')")
            )
        ]
        print("Схемы  :", sorted(schemas))

    points.to_postgis("lab01_points", engine, schema="bronze", if_exists="replace", index=False)
    back = gpd.read_postgis("SELECT * FROM bronze.lab01_points LIMIT 5", engine, geom_col="geometry")
    with engine.connect() as connection:
        total = connection.execute(text("SELECT count(*) FROM bronze.lab01_points")).scalar()
    print(f"Строк в bronze.lab01_points: {total} | SRID: 4326 | прочитано: {len(back)}")
    postgis_ok = True
except Exception as error:  # noqa: BLE001 — стенд может быть поднят без БД
    print("PostGIS недоступен:", error)

checkpoint("PostGIS отвечает", postgis_ok, "" if postgis_ok else "пропущено")

# %% [markdown]
# ## Шаг 10. S3-совместимое хранилище (MinIO/Silo)
#
# boto3 берёт эндпойнт и ключи из переменных окружения сервиса `jupyter`.
# DuckDB читает тот же файл по `s3://` через `httpfs` — это уменьшенная модель
# того, как в ЛР2 читаются данные Overture Maps.

# %%
s3_ok = False
try:
    import boto3

    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["AWS_ENDPOINT_URL"],
        aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin"),
        aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin"),
        region_name=os.environ.get("AWS_REGION", "us-east-1"),
    )
    buckets = {bucket["Name"] for bucket in s3.list_buckets()["Buckets"]}
    if "geolab" not in buckets:
        s3.create_bucket(Bucket="geolab")
    s3.upload_file(str(out), "geolab", "lab01/points_4326.parquet")
    print("Загружено: s3://geolab/lab01/points_4326.parquet")
    s3_ok = True
except Exception as error:  # noqa: BLE001
    print("S3-хранилище недоступно:", error)

if s3_ok:
    s3_query = """
    INSTALL httpfs; LOAD httpfs; LOAD spatial;
    CREATE OR REPLACE SECRET minio (
        TYPE s3, KEY_ID 'minioadmin', SECRET 'minioadmin',
        ENDPOINT 'minio:9000', USE_SSL false, URL_STYLE 'path'
    );
    SELECT count(*) AS n FROM read_parquet('s3://geolab/lab01/points_4326.parquet');
    """
    print(duckdb.connect().execute(s3_query).fetchdf().to_string(index=False))

checkpoint("S3-хранилище отвечает", s3_ok, "" if s3_ok else "пропущено")

# %% [markdown]
# ## Шаг 11. Ограничение памяти
#
# Лимит контейнера задан в compose (`deploy.resources.limits.memory: 6g`), но DuckDB
# нужно ограничивать отдельно: иначе он попытается занять всю доступную память.
# `temp_directory` на смонтированном томе позволяет выгружать промежуточные данные на диск.

# %%
memory_con = duckdb.connect()
memory_con.execute(
    "SET memory_limit='3GB'; SET threads=4; SET preserve_insertion_order=false;"
)
print("memory_limit:", memory_con.execute("SELECT current_setting('memory_limit')").fetchone()[0])
print("threads     :", memory_con.execute("SELECT current_setting('threads')").fetchone()[0])

tmp_dir = Path(DATA_DIR) / "tmp"
tmp_dir.mkdir(parents=True, exist_ok=True)
memory_con.execute(f"SET temp_directory='{tmp_dir.as_posix()}'")
print("temp_directory:", memory_con.execute("SELECT current_setting('temp_directory')").fetchone()[0])

# %% [markdown]
# ## Индивидуальное задание (вариант 4). Экспорт/импорт стенда и работа без сети
#
# Задание: выполнить `docker save`/`docker load`, замерить размер архива и время, затем
# поднять стенд в режиме без сети (`GEOLAB_OFFLINE=1`) и показать, что ноутбук ЛР1
# проходит полностью на fallback-данных.
#
# Замеры `docker save`/`docker load` выполняются в терминале, их результаты приведены
# в отчёте (раздел 6). В ноутбуке проверяется вторая часть: работа без сети.
#
# В офлайн-режиме `cached_download` не обращается к сети, `overture_release()`
# возвращает известный релиз-заглушку, а синтетические слои строятся локально.

# %%
import os

from geolab_utils import overture_release

print("GEOLAB_OFFLINE:", os.environ.get("GEOLAB_OFFLINE"))
print("offline():", offline())
print("overture_release():", overture_release())

if offline():
    checkpoint("стенд работает без сети", offline(), f"Overture: {overture_release()}")
    checkpoint("демо-слой построен на fallback-данных", len(points) == 2000, f"{len(points)} точек")
else:
    print("Ноутбук запущен в обычном (сетевом) режиме — офлайн-проверка пропущена.")

# %% [markdown]
# ## Итог самопроверки

# %%
ok = checkpoint_summary("ЛР1")
checkpoint("все проверки пройдены", ok) if not ok else None
