"""Дымовой тест geolab_utils без Docker: ядро геостека на хосте.

Проверяет то, что не зависит от контейнеров: демо-слои, запись GeoParquet
с bbox covering, чтение DuckDB spatial, определение релиза Overture.

Запуск (из каталога geocourse):
    .venv\\Scripts\\python tools\\smoke_test_geolab.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "labs" / "notebooks"))

import geolab_utils as gu  # noqa: E402

print("DATA_DIR:", gu.DATA_DIR)
print()

gu.env_report(extra=["pyogrio"])
print()

points = gu.demo_points(n=2000, seed=42)
print("demo_points:", len(points), "|", points.crs)
print("колонки:", list(points.columns))
print("типы:", points.geom_type.value_counts().to_dict())
inside = points[points.within(__import__("shapely").box(55.85, 54.68, 56.10, 54.80))]
print(f"в bbox 55.85..56.10 x 54.68..54.80: {len(inside)} из {len(points)}")
print("revenue: avg", round(points.revenue.mean(), 1), "| visits avg", round(points.visits.mean(), 1))
print()

grid = gu.demo_polygons(12, 12, seed=42)
print("demo_polygons:", len(grid), "|", grid.crs, "| площадь, км2:",
      round(grid.to_crs(32640).area.sum() / 1e6, 1))
print("population: min/median/max", grid.population.min(), int(grid.population.median()), grid.population.max())
print()

out = ROOT / "data" / "lab01" / "points_partitioned"
gu.write_partitioned_geoparquet(points, out, partition_cols=["group"])
print("GeoParquet:", out, "| размер, МБ:", round(sum(p.stat().st_size for p in out.rglob('*.parquet')) / 1e6, 3))
print()

import duckdb  # noqa: E402

con = duckdb.connect()
query = f"""
INSTALL spatial; LOAD spatial;
SELECT count(*) AS n, round(avg(revenue), 1) AS avg_revenue, round(avg(visits), 1) AS avg_visits
FROM read_parquet('{(out / '**' / '*.parquet').as_posix()}', hive_partitioning = 1)
WHERE ST_Within(geometry, ST_MakeEnvelope(55.85, 54.68, 56.10, 54.80));
"""
print(con.execute(query).fetchdf().to_string(index=False))
print()
print("Overture release:", gu.overture_release())
