"""Общие утилиты учебного стенда курса «Геоаналитика и обработка пространственных данных».

ВНИМАНИЕ. Это реконструкция: оригинальный файл курса недоступен, поэтому модуль
написан заново по описанию интерфейса в ЛР1-ЛР8. Имена функций, аргументы и смысл
возвращаемых значений сохранены, а вот синтетические данные другие — числа в отчётах
(средние, размеры файлов, счётчики в bbox) не совпадут с эталонными.

Подключение в ноутбуке:

    import sys; sys.path.append("/home/jovyan/work/labs/notebooks")
    from geolab_utils import DATA_DIR, env_report, demo_points

Основные точки входа:
    DATA_DIR                        каталог данных (том, переживает пересоздание контейнера)
    env_report(extra=[...])         отчёт о версиях пакетов окружения
    have("spopt") -> bool           есть ли пакет в окружении
    offline() -> bool               режим без сети (GEOLAB_OFFLINE=1)
    cached_download(url, ...)       загрузка файла с кэшем на диске
    load_or_synth(path, fn, ...)    читает GeoParquet из кэша или строит его fn()
    demo_points(n, seed, ...)       синтетический точечный слой (EPSG:4326)
    demo_polygons(rows, cols, seed) синтетическая регулярная сетка (EPSG:4326)
    write_partitioned_geoparquet()  запись GeoParquet с партиционированием и bbox covering
    overture_release()              идентификатор актуального релиза Overture Maps
    checkpoint(name, ok)            отметка проверки в журнале самопроверки
    checkpoint_summary()            итоговая сводка проверок
"""

from __future__ import annotations

import importlib
import importlib.metadata as importlib_metadata
import math
import os
import platform as _platform
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

__all__ = [
    "DATA_DIR",
    "SEED",
    "UFA_BBOX",
    "CITY_CENTER",
    "CITY_CRS_GEO",
    "CITY_CRS_PROJ",
    "env_report",
    "version",
    "have",
    "offline",
    "checkpoint",
    "checkpoint_summary",
    "reset_checkpoints",
    "cached_download",
    "load_or_synth",
    "demo_points",
    "demo_polygons",
    "demo_lines",
    "demo_grid",
    "demo_trajectories",
    "write_partitioned_geoparquet",
    "overture_release",
    "overture_schema_version",
]

SEED = 42

# Область интереса курса — Уфа и окрестности: (xmin, ymin, xmax, ymax) в градусах.
UFA_BBOX = (55.85, 54.60, 56.20, 54.85)
CITY_CENTER = (54.74, 55.97)  # (lat, lon) центра учебного города
CITY_CRS_GEO = "EPSG:4326"
CITY_CRS_PROJ = "EPSG:32640"

# Пакеты, наличие которых проверяет env_report() по умолчанию.
CORE_PACKAGES = [
    "geopandas",
    "shapely",
    "pyproj",
    "pyarrow",
    "duckdb",
    "libpysal",
    "esda",
    "h3",
    "folium",
    "sklearn",
    "mapclassify",
    "matplotlib",
]

OVERTURE_BUCKET_URL = (
    "https://overturemaps-us-west-2.s3.amazonaws.com/?list-type=2&prefix=release/&delimiter=/"
)
OVERTURE_FALLBACK_RELEASE = "2026-11-18.0"


# ---------------------------------------------------------------------------
# Каталог данных и режим работы
# ---------------------------------------------------------------------------
def _detect_data_dir() -> Path:
    """Выбирает первый доступный для записи каталог данных.

    Приоритет: GEOLAB_DATA_DIR -> /home/jovyan/work/data (в контейнере) -> ./data.
    """
    candidates: list[Path] = []
    explicit = os.environ.get("GEOLAB_DATA_DIR")
    if explicit:
        candidates.append(Path(explicit))
    if os.name == "posix":
        candidates.append(Path("/home/jovyan/work/data"))
    candidates.append(Path.cwd() / "data")
    candidates.append(Path.home() / "geolab-data")

    for path in candidates:
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            return path
        except OSError:
            continue
    return Path.cwd()


DATA_DIR = _detect_data_dir()


def offline() -> bool:
    """True, если стенд работает без сети (переменная GEOLAB_OFFLINE = 1/true/yes)."""
    return os.environ.get("GEOLAB_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}


# ---------------------------------------------------------------------------
# Окружение: версии пакетов
# ---------------------------------------------------------------------------
def version(package: str) -> str | None:
    """Версия установленного пакета или None, если пакет не импортируется."""
    try:
        module = importlib.import_module(package)
    except Exception:
        return None
    reported = getattr(module, "__version__", None)
    if isinstance(reported, tuple):  # некоторые пакеты хранят версию кортежем
        reported = ".".join(str(part) for part in reported)
    if reported:
        return str(reported)
    try:
        return importlib_metadata.version(package)
    except Exception:
        return "?"


def have(package: str) -> bool:
    """Есть ли пакет в окружении (аналог `importlib.util.find_spec(...) is not None`)."""
    return version(package) is not None


def env_report(extra: list[str] | None = None, verbose: bool = True):
    """Печатает таблицу версий окружения и возвращает её как DataFrame.

    Параметры:
        extra   — дополнительные пакеты, которые нужно проверить;
        verbose — печатать ли отчёт (False — только вернуть таблицу).
    """
    names = list(CORE_PACKAGES) + [name for name in (extra or []) if name not in CORE_PACKAGES]
    rows = []
    for name in names:
        found = version(name)
        rows.append(
            {"package": name, "status": "OK" if found else "MISSING", "version": found or "-"}
        )

    missing = [row["package"] for row in rows if row["status"] != "OK"]

    if verbose:
        print(f"Python        : {_platform.python_version()}")
        print(f"Платформа     : {_platform.platform()}")
        print(f"Каталог данных: {DATA_DIR}")
        print("-" * 56)
        for row in rows:
            mark = "OK  " if row["status"] == "OK" else "MISS"
            print(f"{mark} {row['package']:<13} {row['version']}")
        print()
        print("Отсутствуют пакеты: " + (", ".join(missing) if missing else "нет — окружение полное"))

    try:
        import pandas as pd

        return pd.DataFrame(rows)
    except Exception:
        return rows


# ---------------------------------------------------------------------------
# Журнал самопроверки
# ---------------------------------------------------------------------------
_CHECKS: list[tuple[str, bool, str]] = []


def reset_checkpoints() -> None:
    """Очищает журнал проверок (перед повторным прогоном ноутбука)."""
    _CHECKS.clear()


def checkpoint(name: str, ok: bool = True, detail: str = "") -> bool:
    """Регистрирует проверку и печатает её результат: `[✓] проверка` / `[✗] проверка`."""
    ok = bool(ok)
    _CHECKS.append((name, ok, detail))
    line = f"[{'✓' if ok else '✗'}] {name}"
    if detail:
        line += f" — {detail}"
    print(line)
    return ok


def checkpoint_summary(label: str = "ЛР1", verbose: bool = True) -> bool:
    """Печатает сводку проверок. Возвращает True, если провалов нет."""
    failed = [item for item in _CHECKS if not item[1]]
    if verbose:
        print("-" * 56)
        print(f"Проверок: {len(_CHECKS)} | провалов: {len(failed)}")
        if failed:
            print("Не пройдены: " + "; ".join(item[0] for item in failed))
        else:
            print(f"{label}: обязательные проверки пройдены.")
    return not failed


# ---------------------------------------------------------------------------
# Загрузка и кэширование данных
# ---------------------------------------------------------------------------
def cached_download(
    url: str,
    filename: str | None = None,
    subdir: str = "cache",
    timeout: int = 60,
    force: bool = False,
) -> Path:
    """Скачивает файл в DATA_DIR/subdir и переиспользует его при следующих запусках.

    Если файл уже есть и force=False — сеть не используется (важно для аудитории
    без интернета). В режиме offline() и отсутствии файла поднимается FileNotFoundError.
    """
    target_dir = Path(DATA_DIR) / subdir
    target_dir.mkdir(parents=True, exist_ok=True)

    if filename is None:
        filename = Path(urllib.parse.urlparse(url).path).name or "download.bin"
    destination = target_dir / filename

    if destination.exists() and destination.stat().st_size > 0 and not force:
        return destination

    if offline():
        raise FileNotFoundError(
            f"режим GEOLAB_OFFLINE=1: файла нет в кэше ({destination}). "
            "Уберите offline-режим или положите файл вручную."
        )

    tmp = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as response, open(tmp, "wb") as handle:
        shutil.copyfileobj(response, handle)
    tmp.replace(destination)
    return destination


def load_or_synth(loader, synth=None, *, what: str = "слой", **synth_kwargs):
    """Загружает слой из сети/кэша или строит синтетический fallback.

    Два варианта вызова:

    1. Основной (как в методичках ЛР2+)::

           frame, src = load_or_synth(load_overture, synth_places, what="POI Overture")

       `loader` — вызываемый объект без обязательных аргументов, возвращающий
       GeoDataFrame; `synth` — такой же генератор синтетической замены.
       Возвращает кортеж `(GeoDataFrame, "real" | "synthetic")`. В режиме
       `GEOLAB_OFFLINE=1` загрузчик не вызывается вовсе; любая ошибка загрузчика
       приводит к синтетической ветке с печатью причины.

    2. Файловый: `load_or_synth(path, synth, url=None, force=False)` — читает
       GeoParquet из кэша, а при отсутствии файла строит слой `synth(...)` и
       сохраняет его в `path`. Возвращает GeoDataFrame.
    """
    import geopandas as gpd

    file_mode = isinstance(loader, (str, Path)) and not callable(loader)
    if file_mode:
        path = Path(loader)
        if path.exists() and not synth_kwargs.pop("force", False):
            return gpd.read_parquet(path)
        url = synth_kwargs.pop("url", None)
        if url is not None:
            try:
                downloaded = cached_download(url, filename=path.name)
                return gpd.read_parquet(downloaded)
            except Exception:
                if offline():
                    raise
        frame = synth(**synth_kwargs) if callable(synth) else synth
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, write_covering_bbox=True, index=False)
        return frame

    # Основной (callable) режим. Загрузчик сам отвечает за кэш и за то, чтобы в режиме
    # offline() не обращаться к сети; здесь любая его ошибка переводит ветку в синтетику.
    if offline():
        print(f"[offline] {what}: сеть отключена, проверяем кэш/fallback")
    try:
        frame = loader() if callable(loader) else loader
        if frame is not None and len(frame) > 0:
            return frame, "real"
        print(f"[fallback] {what}: источник вернул пустой слой")
    except Exception as exc:  # noqa: BLE001 — грузопадение источника ожидаемо
        reason = str(exc).splitlines()[0][:200] if str(exc) else ""
        print(f"[fallback] {what}: {type(exc).__name__}: {reason}")

    frame = synth(**synth_kwargs) if callable(synth) else synth
    print(
        f"[fallback] {what}: используются синтетические данные — "
        "результаты воспроизводимы, но модельные"
    )
    return frame, "synthetic"


# ---------------------------------------------------------------------------
# Синтетические демо-слои
# ---------------------------------------------------------------------------
def demo_points(n: int = 2000, seed: int = SEED, clusters: int = 6):
    """Синтетический точечный слой: точки обслуживания в районе Уфы (EPSG:4326).

    Модель: смесь кластеров (70 % точек — вокруг 6 центров деловой активности)
    и равномерного фона (30 %). Атрибуты: group, revenue, visits, category.
    """
    import geopandas as gpd
    import numpy as np
    from shapely.geometry import Point

    rng = np.random.default_rng(seed)
    xmin, ymin, xmax, ymax = UFA_BBOX

    n_clustered = int(n * 0.7)
    n_uniform = n - n_clustered

    centres = np.column_stack(
        [
            rng.normal(55.98, 0.080, clusters),
            rng.normal(54.72, 0.070, clusters),
        ]
    )
    cluster_id = rng.integers(0, clusters, n_clustered)
    xy_clustered = centres[cluster_id] + rng.normal(0.0, 0.020, (n_clustered, 2))
    xy_uniform = np.column_stack(
        [rng.uniform(xmin, xmax, n_uniform), rng.uniform(ymin, ymax, n_uniform)]
    )

    xy = np.vstack([xy_clustered, xy_uniform])
    xy[:, 0] = np.clip(xy[:, 0], xmin, xmax)
    xy[:, 1] = np.clip(xy[:, 1], ymin, ymax)

    group = np.array([f"cluster_{idx}" for idx in cluster_id] + ["background"] * n_uniform)

    # Выручка: логнормальное распределение, зависит от кластера (пространственный тренд).
    cluster_effect = np.concatenate(
        [rng.normal(0.0, 0.25, clusters)[cluster_id], np.zeros(n_uniform)]
    )
    revenue = rng.lognormal(mean=math.log(62_000), sigma=0.55, size=n) * np.exp(cluster_effect)
    visits = rng.poisson(np.clip(revenue / 420.0, 5, 400)).astype("int32")
    category = rng.choice(
        ["bank", "retail", "service", "office"], size=n, p=[0.25, 0.35, 0.25, 0.15]
    )

    return gpd.GeoDataFrame(
        {
            "group": group,
            "revenue": np.round(revenue, 1),
            "visits": visits,
            "category": category,
        },
        geometry=[Point(x, y) for x, y in xy],
        crs="EPSG:4326",
    )


def demo_polygons(rows: int = 12, cols: int = 12, seed: int = SEED):
    """Синтетическая регулярная сетка по области интереса (EPSG:4326).

    Атрибуты: id, row, col, population, value, density_km2. Значения имеют
    пространственный тренд (плотнее к центру города), чтобы на них имело смысл
    считать Moran's I и строить картограммы.
    """
    import geopandas as gpd
    import numpy as np
    from shapely.geometry import box

    rng = np.random.default_rng(seed)
    xmin, ymin, xmax, ymax = UFA_BBOX
    dx = (xmax - xmin) / cols
    dy = (ymax - ymin) / rows

    records = []
    x_edges = np.linspace(xmin, xmax, cols + 1)
    y_edges = np.linspace(ymin, ymax, rows + 1)
    for row in range(rows):
        for col in range(cols):
            records.append(
                {
                    "id": f"r{row:02d}c{col:02d}",
                    "row": row,
                    "col": col,
                    "geometry": box(
                        x_edges[col], y_edges[row], x_edges[col + 1], y_edges[row + 1]
                    ),
                }
            )

    grid = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")

    # Пространственный тренд: «центр города» в точке (55.97, 54.74).
    # Центры ячеек считаются аналитически: centroid в EPSG:4326 даёт предупреждение.
    cx, cy = 55.97, 54.74
    cell_x = xmin + (np.arange(cols) + 0.5) * dx
    cell_y = ymin + (np.arange(rows) + 0.5) * dy
    grid_x, grid_y = np.meshgrid(cell_x, cell_y)
    distance = np.hypot(
        (grid_x.ravel() - cx) * 111.32 * math.cos(math.radians(cy)),
        (grid_y.ravel() - cy) * 110.57,
    )
    intensity = np.exp(-((distance / 6.0) ** 2))

    population = np.round(
        (400 + 24_000 * intensity) * rng.lognormal(0.0, 0.25, size=len(grid))
    ).astype(int)
    value = np.round(
        (1.5 + 7.5 * intensity) * rng.lognormal(0.0, 0.35, size=len(grid)), 2
    )

    cell_area_km2 = (dx * 111.32 * math.cos(math.radians(cy))) * (dy * 110.57)
    grid["population"] = population
    grid["value"] = value
    grid["density_km2"] = np.round(population / cell_area_km2, 1)

    # Поля для ЛР5 (ESDA): гладкий латентный сигнал и производные с малым шумом.
    latent_field = (intensity - intensity.mean()) / (intensity.std() or 1.0)
    grid["latent_field"] = np.round(latent_field, 4)
    grid["income"] = np.round(
        (52_000 + 14_000 * latent_field) * rng.lognormal(0.0, 0.04, size=len(grid))
    )
    grid["card_penetration"] = np.round(
        np.clip(0.35 + 0.10 * latent_field + rng.normal(0.0, 0.015, size=len(grid)), 0.05, 0.95), 3
    )
    return grid


def demo_grid(res: int = 8, bbox: tuple[float, float, float, float] | None = None):
    """H3-сетка разрешения res, покрывающая область (bbox) — GeoDataFrame полигонов."""
    import geopandas as gpd
    import h3
    import numpy as np
    from shapely.geometry import Polygon

    xmin, ymin, xmax, ymax = bbox or UFA_BBOX
    step = 0.004
    cells = set()
    for lat in np.arange(ymin, ymax + step, step):
        for lon in np.arange(xmin, xmax + step, step):
            cells.add(h3.latlng_to_cell(float(lat), float(lon), res))
    rows = []
    for cell in sorted(cells):
        boundary = h3.cell_to_boundary(cell)
        poly = Polygon([(lon, lat) for lat, lon in boundary])
        rows.append({"h3": cell, "geometry": poly})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs=CITY_CRS_GEO)


def demo_trajectories(n_tracks: int = 30, n_points: int = 200, seed: int = SEED, step_s: int = 15):
    """Синтетические клиентские треки (GPS) со стоянками.

    Возвращает GeoDataFrame (EPSG:4326) с колонками track_id, point_id, timestamp,
    is_stop (эталонный флаг стоянки), geometry (Point). Шаг записи 15 с.
    """
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    from pyproj import Transformer
    from shapely.geometry import Point

    rng = np.random.default_rng(seed)
    back = Transformer.from_crs(CITY_CRS_PROJ, CITY_CRS_GEO, always_xy=True)
    cx, cy = 436_500.0, 6_062_000.0
    t0 = pd.Timestamp("2026-05-01", tz="UTC")
    records = []
    for track_id in range(n_tracks):
        x = cx + rng.uniform(-8000, 8000)
        y = cy + rng.uniform(-8000, 8000)
        heading = rng.uniform(0.0, 2.0 * math.pi)
        is_stop = np.zeros(n_points, dtype=bool)
        xs = np.empty(n_points)
        ys = np.empty(n_points)
        idx = 0
        while idx < n_points:
            if rng.random() < 0.25:
                dur = min(int(rng.integers(12, 17)), n_points - idx)
                sx = x + rng.normal(0.0, 3.0)
                sy = y + rng.normal(0.0, 3.0)
                for k in range(dur):
                    xs[idx + k] = sx + rng.normal(0.0, 4.0)
                    ys[idx + k] = sy + rng.normal(0.0, 4.0)
                    is_stop[idx + k] = True
                x, y = sx, sy
                idx += dur
                heading = rng.uniform(0.0, 2.0 * math.pi)
            else:
                seg = min(int(rng.integers(10, 36)), n_points - idx)
                speed = rng.uniform(5.0, 12.0)
                for k in range(seg):
                    heading += rng.normal(0.0, 0.08)
                    step_m = speed * step_s
                    x += step_m * math.cos(heading) + rng.normal(0.0, 0.5)
                    y += step_m * math.sin(heading) + rng.normal(0.0, 0.5)
                    xs[idx + k] = x
                    ys[idx + k] = y
                idx += seg
        lon, lat = back.transform(xs, ys)
        for k in range(n_points):
            records.append(
                {
                    "track_id": track_id,
                    "point_id": k,
                    "timestamp": t0 + pd.Timedelta(seconds=step_s * k),
                    "is_stop": bool(is_stop[k]),
                    "geometry": Point(float(lon[k]), float(lat[k])),
                }
            )
    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=CITY_CRS_GEO)
    gdf["timestamp"] = pd.to_datetime(gdf["timestamp"], utc=True)
    return gdf


def demo_lines(n: int = 1600, seed: int = SEED, bbox: tuple[float, float, float, float] | None = None):
    """Синтетическая уличная сеть (LineString) для темы transportation/segment.

    Модель: отрезки «квартальной сетки» со слегка повёрнутыми осями (как линии
    Васильевского острова) и небольшим изломом посередине. Атрибуты:
    id (GERS-подобный), name, road_class, confidence, geometry (EPSG:4326).
    """
    import geopandas as gpd
    import numpy as np
    from shapely.geometry import LineString

    rng = np.random.default_rng(seed)
    if bbox is None:
        bbox = (30.21, 59.92, 30.30, 59.96)
    xmin, ymin, xmax, ymax = bbox

    classes = [
        "primary", "secondary", "tertiary", "residential", "service",
        "footway", "pedestrian", "cycleway", "unclassified", "living_street",
    ]
    probs = [0.04, 0.06, 0.08, 0.26, 0.12, 0.12, 0.06, 0.05, 0.11, 0.10]

    names_pool = [
        "Большой проспект В.О.", "Средний проспект В.О.", "Малый проспект В.О.",
        "8-я линия В.О.", "9-я линия В.О.", "Университетская набережная",
        "набережная Лейтенанта Шмидта", "Биржевая линия", "Кожевенная линия",
        "22-я линия В.О.", "1-я линия В.О.", "Кадетская линия",
        "Тучков переулок", "Биржевой переулок", "Волховский переулок",
        "Детская улица", "Уральская улица", "Гаванская улица",
        "Опочинина улица", "Шкиперский проток",
    ]

    # Метрика: 1 градус широты ~ 111.3 км, долготы на 60° с.ш. ~ 55.8 км.
    m_per_lat = 111_300.0
    m_per_lon = 111_320.0 * math.cos(math.radians((ymin + ymax) / 2))

    grid_angle = math.radians(-28.0)  # ориентация сетки линий В.О.
    records = []
    for index in range(n):
        x0 = rng.uniform(xmin, xmax)
        y0 = rng.uniform(ymin, ymax)
        theta = grid_angle + (0.0 if index % 2 == 0 else math.pi / 2) + rng.normal(0.0, 0.05)
        length_m = rng.uniform(40.0, 180.0)

        dx_m = length_m * math.cos(theta)
        dy_m = length_m * math.sin(theta)
        # лёгкий излом посередине
        mx = x0 + 0.5 * dx_m / m_per_lon + rng.normal(0.0, 0.5) / m_per_lon
        my = y0 + 0.5 * dy_m / m_per_lat + rng.normal(0.0, 0.5) / m_per_lat
        x1 = x0 + dx_m / m_per_lon
        y1 = y0 + dy_m / m_per_lat

        road_class = str(rng.choice(classes, p=probs))
        name = str(rng.choice(names_pool))
        if rng.random() < 0.04:  # вариации написания
            name = rng.choice([name.upper(), f" {name}", f"{name} "])
        if rng.random() < 0.05:  # безымянные участки
            name = None

        records.append(
            {
                "id": f"ovt_{index:06d}",
                "name": name,
                "road_class": road_class,
                "confidence": round(float(rng.uniform(0.55, 1.0)), 3),
                "geometry": LineString([(x0, y0), (mx, my), (x1, y1)]),
            }
        )

    return gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")


# ---------------------------------------------------------------------------
# Запись GeoParquet
# ---------------------------------------------------------------------------
def write_partitioned_geoparquet(
    frame,
    path: str | Path,
    partition_cols: tuple[str, ...] | list[str] | None = ("group",),
    **to_parquet_kwargs,
) -> Path:
    """Пишет GeoDataFrame в GeoParquet с bbox covering и, при желании, партиционированием.

    bbox covering (GeoParquet 1.1) даёт движку статистику по row groups: DuckDB
    пропускает файлы и группы строк, не пересекающие фильтр, не распаковывая геометрию.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    options = {"write_covering_bbox": True, "index": False}
    options.update(to_parquet_kwargs)

    columns = [column for column in (partition_cols or []) if column in frame.columns]
    if not columns:
        # Один файл: bbox covering пишет сама GeoPandas.
        frame.to_parquet(path, **options)
        return path

    # Партиционирование вручную: GeoPandas не умеет партиционировать при записи,
    # а pyarrow.dataset теряет метаданные GeoParquet. Каждая партиция пишется
    # отдельным файлом в Hive-раскладке `col=value/`, поэтому DuckDB читает
    # набор как `read_parquet('dir/**/*.parquet', hive_partitioning = 1)`.
    for keys, subset in frame.groupby(columns, observed=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        subdir = path.joinpath(*[f"{column}={value}" for column, value in zip(columns, keys)])
        subdir.mkdir(parents=True, exist_ok=True)
        subset.drop(columns=columns).to_parquet(
            subdir / "part-0.parquet", **options
        )
    return path


# ---------------------------------------------------------------------------
# Overture Maps
# ---------------------------------------------------------------------------
def overture_schema_version(release: str) -> str:
    """Версия схемы Overture Maps для релиза: v2.0.0 действует с 2026-09-23.0."""
    return "v2.0.0" if str(release) >= "2026-09-23.0" else "v1.0.0"


def overture_release(timeout: int = 15) -> str:
    """Актуальный идентификатор релиза Overture Maps (например, "2026-11-18.0").

    Публичные релизы живут около 60 дней, поэтому идентификатор нельзя зашивать
    в код: он берётся из листинга публичного бакета. Без сети возвращается
    известный на момент написания курса релиз.
    """
    if offline():
        return OVERTURE_FALLBACK_RELEASE
    try:
        with urllib.request.urlopen(OVERTURE_BUCKET_URL, timeout=timeout) as response:
            listing = response.read().decode("utf-8", errors="replace")
        prefixes = [
            part.split("</Prefix>")[0]
            for part in listing.split("<Prefix>release/")[1:]
        ]
        releases = sorted({part.strip("/") for part in prefixes if part.endswith("/")})
        if releases:
            return releases[-1]
    except Exception:
        pass
    return OVERTURE_FALLBACK_RELEASE
