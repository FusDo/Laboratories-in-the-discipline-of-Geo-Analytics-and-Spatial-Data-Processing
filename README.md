# Учебный стенд «Геоаналитика и обработка пространственных данных»

Воспроизводимый локальный стенд по ЛР1 курса: JupyterLab + Python-геостек + PostGIS +
S3-совместимое хранилище, всё в `docker compose`.

> **Важно.** Оригинальный репозиторий курса недоступен (адрес в методичке заменён
> заглушкой `<адрес репозитория курса>`), поэтому файлы стенда восстановлены по
> описанию из ЛР1: Dockerfile, `environment.yml`, `requirements.txt`,
> `docker-compose.yml`, `initdb/` и модуль `geolab_utils.py`.
> Версии пакетов взяты из эталонного вывода `env_report()` в разделе «Примеры» ЛР1,
> существование всех версий проверено по conda-forge и PyPI. Синтетические данные
> (`demo_points`, `demo_polygons`) — собственная реализация, поэтому числа в отчётах
> не совпадают с эталонными. При получении оригинальных файлов достаточно заменить
> `labs/notebooks/` и `env/` — ноутбук и отчёт пересчитываются без изменений.

## Структура

```
geocourse/
├── env/                        # описание стенда
│   ├── Dockerfile              # образ geoanalytics-lab:2026
│   ├── environment.yml         # геостек из conda-forge, версии закреплены
│   ├── requirements.txt        # PyPI-добор
│   ├── docker-compose.yml      # сервисы jupyter / postgis / minio
│   └── initdb/
│       └── 01_extensions.sql   # PostGIS + схемы bronze/silver/gold
├── labs/
│   ├── notebooks/
│   │   └── geolab_utils.py             # общий модуль курса
│   ├── lab01/                          # лабораторные разделены по номерам
│   │   ├── REPORT_lab01.md                     # отчёт по ЛР1
│   │   ├── lab_01_environment_check.ipynb      # исполненный ноутбук (с выводами)
│   │   └── lab_01_environment_check.py         # исходник в percent-формате
│   ├── lab02/
│   │   ├── REPORT_lab02.md                     # отчёт по ЛР2
│   │   ├── lab_02_data_preparation.ipynb       # исполненный ноутбук (с выводами)
│   │   └── lab_02_data_preparation.py          # исходник в percent-формате
│   ├── lab03/
│   │   ├── REPORT_lab03.md                     # отчёт по ЛР3
│   │   ├── lab_03_storage_formats.ipynb        # исполненный ноутбук (с выводами)
│   │   ├── lab_03_storage_formats.py           # исходник в percent-формате
│   │   └── figures/                            # 4 графика бенчмарка
│   ├── lab04/
│   │   ├── REPORT_lab04.md                     # отчёт по ЛР4
│   │   ├── lab_04_descriptive_spatial.ipynb    # исполненный ноутбук (с выводами)
│   │   ├── lab_04_descriptive_spatial.py       # исходник в percent-формате
│   │   └── figures/                            # 5 карт и графиков
│   ├── lab05/
│   │   ├── REPORT_lab05.md                     # отчёт по ЛР5
│   │   ├── lab_05_esda_hypothesis.ipynb        # исполненный ноутбук (с выводами)
│   │   ├── lab_05_esda_hypothesis.py           # исходник в percent-формате
│   │   └── figures/                            # 5 графиков и карт ESDA
│   ├── lab06/
│   │   ├── REPORT_lab06.md                     # отчёт по ЛР6
│   │   ├── lab_06_modeling.ipynb               # исполненный ноутбук (с выводами)
│   │   ├── lab_06_modeling.py                  # исходник в percent-формате
│   │   └── figures/                            # вариограмма, кригинг, GWR
│   ├── lab07/
│   │   ├── REPORT_lab07.md                     # отчёт по ЛР7
│   │   ├── lab_07_typical_tasks.ipynb          # исполненный ноутбук (с выводами)
│   │   ├── lab_07_typical_tasks.py             # исходник в percent-формате
│   │   └── figures/                            # 6 карт и графиков кейса
│   ├── lab08/
│   │   ├── REPORT_lab08.md                     # отчёт по ЛР8
│   │   ├── lab_08_dashboard_prototyping.ipynb  # ноутбук-прототип запросов
│   │   ├── lab_08_dashboard_prototyping.py     # исходник в percent-формате
│   │   └── figures/                            # классификация, k-анонимность, производительность
│   └── dashboard/                              # приложение ЛР8 (Streamlit, порт 8501)
│       ├── app.py, data_prep.py, Dockerfile, requirements.txt, README.md
│       └── .streamlit/config.toml
├── data/                       # том данных (в git не попадает)
└── tools/
    ├── py2ipynb.py             # .py -> .ipynb без зависимостей
    └── smoke_test_geolab.py    # проверка ядра геостека без Docker
```

Новые лабораторные добавляются в отдельные каталоги: `labs/lab02/`, `labs/lab03/` и т. д.

## Требования

| Компонент | Значение |
|---|---|
| ОС | Windows 10/11 с WSL2, macOS, Linux |
| Docker Desktop | актуальная стабильная версия |
| Свободный диск | ≥ 20 ГБ |
| ОЗУ | ≥ 8 ГБ (рекомендуется 16 ГБ) |
| Виртуализация | **включена в BIOS/UEFI** (VT-x / AMD-V, SVM Mode) |

## Быстрый старт

```bash
cd geocourse/env
docker compose build          # первая сборка 10-30 мин
docker compose up -d
docker compose ps
```

JupyterLab: <http://localhost:8888/lab?token=geolab>
Консоль S3: <http://localhost:9001> (`minioadmin` / `minioadmin`)
PostGIS с хоста: `localhost:55432`, БД `geolab`, `geo` / `geo`

Ноутбук ЛР1: `labs/lab01/lab_01_environment_check.ipynb` (исполненный, с выводами).
Отчёт: `labs/lab01/REPORT_lab01.md`.

## Если сборка падает

Самые вероятные причины — избыточно точные пины в `environment.yml`. Порядок действий:

1. `python=3.13.15` → `python=3.13`;
2. `jupyterlab=4.4` → убрать пин;
3. `sqlalchemy`, `psycopg2` — оставить без пинов;
4. после правки повторить `docker compose build --progress=plain`, не передавая `--no-cache`.

Кэш слоёв не инвалидируется при изменении ноутбуков: `environment.yml` копируется
до кода лабораторных, поэтому пересборка после правок в `labs/` занимает секунды.

## Режим без сети

```bash
GEOLAB_OFFLINE=1 docker compose up -d     # Linux/macOS
$env:GEOLAB_OFFLINE=1; docker compose up -d  # Windows PowerShell
```

В этом режиме `cached_download` не ходит в сеть, `overture_release()` возвращает
известный релиз (`2026-11-18.0`), а данные берутся из `data/` или генерируются.

## Проверка без Docker

Ядро геостека (демо-слои, GeoParquet, DuckDB spatial) проверяется на хосте:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install numpy pandas geopandas==1.2.1 shapely==2.2.0 pyarrow==26.0.1 duckdb==1.5.6
$env:GEOLAB_DATA_DIR = "$PWD\data"
.\.venv\Scripts\python tools\smoke_test_geolab.py
```

PostGIS и S3-хранилище так не проверяются — для них нужен Docker.

## Учтено после первого запуска в контейнере

- `docker-compose.yml` пробрасывает `GEOLAB_OFFLINE: "${GEOLAB_OFFLINE:-}"` в контейнер
  (иначе `GEOLAB_OFFLINE=1 docker compose up` не действует).
- `Dockerfile` создаёт `/home/jovyan/.local/share/jupyter` с владельцем `jovyan`: иначе
  пустой именованный том `jupyter-home` монтируется от root и Jupyter падает с
  `PermissionError`.
- `environment.yml` дополнен `geoalchemy2=0.20.0` (нужен для `to_postgis()`) и
  `rasterio=1.5.2` (входит в список проверок `env_report`).
- `Dockerfile` задаёт `PROJ_DATA=/opt/conda/share/proj`: без этого GDAL 3.13 при импорте
  `pyogrio` пишет `ERROR 1: PROJ: proj_create_from_database: Open of ... failed`.
- `tools/py2ipynb.py` присваивает ячейкам `id` (требование nbformat 4.5).

Полный протокол прогона, замеры варианта 4 и каталог проблем — в `labs/lab01/REPORT_lab01.md`.

## Оффлайн- и учебные ограничения

- `JUPYTER_TOKEN=geolab` и `minioadmin/minioadmin` — учебное упрощение, а не секреты.
  Порты опубликованы на `localhost`; стенд нельзя выставлять в публичную сеть.
- Образ `pgsty/silo` — поддерживаемый форк MinIO (образ `minio/minio` удалён из Docker Hub
  в сентябре 2026). Имя сервиса `minio` и адрес `http://minio:9000` сохранены.
- `postgis/postgis:17-3.5` собран только под `linux/amd64`, поэтому в compose указан
  `platform: linux/amd64`. На Apple Silicon контейнер идёт через эмуляцию (медленнее);
  альтернатива — `imresamu/postgis:17-3.5`.
- Healthcheck сервиса `minio` использует `mc ready local`. Если конкретная сборка Silo
  не содержит `mc`, контейнер будет помечен `unhealthy`, но данные читаются:
  `jupyter` зависит только от `postgis`, поэтому запуск не блокируется.
