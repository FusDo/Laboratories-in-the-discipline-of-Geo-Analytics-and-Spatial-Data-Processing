# Отчёт по лабораторной работе № 1

**Дисциплина:** Геоаналитика и обработка пространственных данных
**Тема:** Развёртывание учебного стенда: Docker Desktop + JupyterLab + cloud-native геостек

**Студент:** Сахаутдинов Амир Айратович  **Группа:** ИСТ-ИСТ-203М  **Вариант:** `V = (3 mod 12) + 1 = 4`
**Дата:** 16.12.2026
**Преподаватель:** Абдуллин Айдар Хайдарович, к.т.н., доцент, кафедра ГИС

---

## 1. Цель работы

Развернуть воспроизводимый локальный стенд геоаналитики на базе Docker Desktop и
`docker compose` (сервисы `jupyter`, `postgis`, `minio`), убедиться в работоспособности
технологического стека курса (GeoPandas, shapely, pyproj, DuckDB + `spatial`, GeoParquet,
PostGIS, S3-совместимое хранилище) и освоить базовые операции жизненного цикла контейнеров
и гигиену работы с ноутбуками в системе контроля версий.

Ожидаемый результат: собранный образ `geoanalytics-lab:2026`, JupyterLab на
`http://localhost:8888`, БД `geolab` со схемами `bronze/silver/gold`, бакет в MinIO и
первый записанный/прочитанный файл GeoParquet.

### Статус выполнения

| Блок | Статус |
|---|---|
| Шаг 0. Репозиторий, структура стенда | ✔ выполнено |
| Шаг 1. Docker Desktop + WSL2 | ✔ выполнено |
| Шаги 2–4. Разбор `Dockerfile` и `docker-compose.yml`, понятия образа/тома/сети | ✔ выполнено |
| Шаг 5. Сборка образа и запуск | ✔ выполнено |
| Шаги 6–11. Проверки из ноутбука | ✔ выполнено (16/16 проверок, см. п. 4) |
| Шаг 12. Экспорт/импорт, гигиена git | ✔ выполнено (см. п. 6) |
| Индивидуальное задание (вариант 4) | ✔ выполнено (см. п. 6) |

---

## 2. Условия выполнения

### 2.1. Аппаратное и программное окружение хоста

| Параметр | Значение |
|---|---|
| ОС | Windows 10 Pro, сборка 19045 |
| Процессор | AMD Ryzen 5 5600, 6 ядер / 12 потоков |
| ОЗУ | 40 ГБ |
| Свободно на диске C: | 111,7 ГБ (на момент начала работ) |
| Виртуализация в прошивке | включена (`SVM Mode = Enabled`, hypervisor detected) |
| WSL | WSL2, дистрибутив Ubuntu |
| Docker Desktop | client 29.10.2, server 29.10.2, Docker Compose v5.8.1 |
| Ресурсы Docker VM | 12 CPU, 20,9 ГБ ОЗУ |

### 2.2. Подготовка окружения

На момент начала работ Docker Desktop и WSL не были установлены, а в прошивке была
отключена аппаратная виртуализация (`Virtualization Enabled In Firmware: No`), из-за чего
ни WSL2, ни Hyper-V, ни Docker Desktop запуститься не могли. Порядок устранения:

1. в BIOS/UEFI (ASUS: `Del`/`F2` → `F7` → `Advanced` → `CPU Configuration` →
   `SVM Mode` → `Enabled` → `F10`) включена аппаратная виртуализация;
2. установлены WSL2 (`wsl --install`) и Docker Desktop;
3. после установки «зависшие» процессы `wsl.exe` от прерванного первого запуска были
   завершены, после чего дистрибутив Ubuntu заработал штатно;
4. проверка: `docker version` — client/server 29.10.2, `docker compose version` — v5.8.1,
   `systeminfo` — «A hypervisor has been detected».

### 2.3. Происхождение файлов стенда

Адрес репозитория курса в методичке заменён заглушкой `<адрес репозитория курса>`.
Файлы восстановлены по описанию из ЛР1 (разделы «Состав стенда», шаги 3 и 4) и по
эталонному выводу `env_report()`:

| Файл | Как получен |
|---|---|
| `env/Dockerfile` | по построчной таблице шага 3 |
| `env/environment.yml` | версии из блока «Примеры» (geopandas 1.2.1, shapely 2.2.0, …) |
| `env/requirements.txt` | список PyPI-добора из таблицы состава стенда |
| `env/docker-compose.yml` | по таблицам шага 4 и выводу `docker compose ps` |
| `env/initdb/01_extensions.sql` | PostGIS + схемы `bronze/silver/gold` |
| `labs/notebooks/geolab_utils.py` | по вызовам функций в ЛР1–ЛР8 |

Существование всех закреплённых версий проверено по conda-forge и PyPI; тег базового
образа `quay.io/jupyter/minimal-notebook:2026-08-24` и образы `postgis/postgis:17-3.5`,
`pgsty/silo:RELEASE.2026-11-12T00-00-00Z` существуют. Синтетические слои (`demo_points`,
`demo_polygons`) в `geolab_utils.py` — собственная реализация по описанию интерфейса.

---

## 3. Ход выполнения

### Шаг 0. Репозиторий и структура стенда

Структура проекта:

```
geocourse/
├── env/
│   ├── Dockerfile
│   ├── environment.yml
│   ├── requirements.txt
│   ├── docker-compose.yml
│   └── initdb/01_extensions.sql
├── labs/notebooks/
│   ├── geolab_utils.py
│   ├── lab_01_environment_check.py
│   └── lab_01_environment_check.ipynb
├── data/
└── tools/
    ├── py2ipynb.py
    └── smoke_test_geolab.py
```

### Шаг 1. Установка Docker Desktop

```powershell
wsl --install
wsl --set-default-version 2
wsl --status
docker version          # client/server 29.10.2
docker compose version  # v5.8.1
```

Дополнительно на машине включён AMD SVM в BIOS (см. п. 2.2) и проверено:

```powershell
systeminfo | Select-String "Hyper-V"   # A hypervisor has been detected
```

### Шаг 2. Базовые понятия: образ, контейнер, том, сеть, порт

| Понятие | Англ. | Суть | Команда наблюдения |
|---|---|---|---|
| Образ | image | неизменяемый слоёный шаблон файловой системы + метаданные запуска | `docker images` |
| Контейнер | container | запущенный экземпляр образа со своим writable-слоем | `docker ps -a` |
| Том | volume | управляемое Docker хранилище, живущее независимо от контейнера | `docker volume ls` |
| Bind mount | bind mount | прямое монтирование каталога хоста в контейнер | `docker inspect geo-jupyter` |
| Сеть | network | виртуальная сеть; сервисы compose видят друг друга по имени сервиса | `docker network ls` |
| Порт | port | публикация `хост:контейнер`, например `8888:8888` | `docker compose ps` |

В стенде созданы тома `geocourse_postgis-data`, `geocourse_minio-data`,
`geocourse_jupyter-home` и сеть `geocourse_default`. Writable-слой контейнера эфемерен,
поэтому результаты студента пишутся только в `/home/jovyan/work/labs` и
`/home/jovyan/work/data` (bind mounts).

### Шаг 3. Разбор `Dockerfile` курса

| Инструкция | Назначение |
|---|---|
| `FROM quay.io/jupyter/minimal-notebook:2026-08-24` | базовый образ `jupyter/docker-stacks`: JupyterLab, пользователь `jovyan` (UID 1000), `start-notebook.py`; тег-дата фиксирует окружение |
| `LABEL org.opencontainers.image.*` | метаданные OCI: название, описание, авторы |
| `USER root` … `apt-get install build-essential curl unzip graphviz libpq-dev` … `USER ${NB_UID}` | системные пакеты от root, затем возврат прав; очистка `apt` в том же слое |
| `COPY` + `mamba env update -n base -f environment.yml` | геостек conda-forge одним решением зависимостей (согласованные GDAL/GEOS/PROJ); `mamba clean --all` и `fix-permissions` в том же слое |
| `COPY requirements.txt` + `pip install --no-cache-dir` | PyPI-добор после conda, чтобы pip не переустанавливал бинарные геопакеты |
| `RUN for ext in …; do python -c "… INSTALL ${ext}" …` | расширения DuckDB (`spatial`, `httpfs`, `iceberg`, `h3 FROM community`) «запекаются» в образ, лабораторные работают без сети; сбой одного не отменяет остальные |
| `RUN mkdir -p /home/jovyan/.local/share/jupyter && chown …` | подготовка точки монтирования тома `jupyter-home` (иначе том создаётся от root и Jupyter падает с `PermissionError`, см. п. 5) |
| `ENV … PROJ_NETWORK=OFF PROJ_DATA=/opt/conda/share/proj …` | запрет сетевых сеток PROJ (детерминизм преобразований СК) и явный путь к базе PROJ для GDAL |
| `WORKDIR /home/jovyan/work` | точка монтирования `labs/` и `data/` |

Порядок слоёв: `environment.yml` копируется до кода лабораторных, поэтому правка ноутбука
не инвалидирует дорогой слой с геостеком.

### Шаг 4. Разбор `docker-compose.yml` курса

Сервис `jupyter`:

| Ключ | Значение | Комментарий |
|---|---|---|
| `build.context` | `.` (`env/`) | в демон не отправляются гигабайты данных |
| `image` | `geoanalytics-lab:2026` | имя собранного образа |
| `ports` | `8888:8888` | при конфликте меняется **левое** число |
| `environment.JUPYTER_TOKEN` | `geolab` | учебное упрощение; в производстве — секрет |
| `PGHOST/PGPORT/…` | `postgis:5432` | внутри сети compose обращение по имени сервиса |
| `AWS_ENDPOINT_URL` | `http://minio:9000` | S3-совместимая точка входа для boto3 и DuckDB |
| `GEOLAB_OFFLINE` | `${GEOLAB_OFFLINE:-}` | проброс офлайн-режима с хоста в контейнер |
| `./../labs`, `./../data` | bind mounts | работы студента и кэш данных переживают пересоздание контейнера |
| `jupyter-home` | том `/home/jovyan/.local` | настройки Lab и `pip --user` не теряются |
| `depends_on: postgis (service_healthy)` | порядок старта | ноутбук стартует после готовности БД |
| `deploy.resources.limits.memory` | `6g` | защита хоста от OOM |
| `restart` | `unless-stopped` | автоперезапуск после перезагрузки хоста |

Сервис `postgis`: `postgis/postgis:17-3.5`, порт `55432:5432`, том `postgis-data`,
`./initdb` монтируется в `/docker-entrypoint-initdb.d` только для чтения, `healthcheck`
через `pg_isready`.

Сервис `minio`: `pgsty/silo:RELEASE.2026-11-12T00-00-00Z`, команда
`server /data --console-address ":9001"`, порт 9000 — S3 API, 9001 — веб-консоль, том
`minio-data`. Образ `minio/minio` удалён из Docker Hub в сентябре 2026, используется
поддерживаемый форк `pgsty/silo`; имя сервиса `minio` и адрес `http://minio:9000`
сохранены.

### Шаг 5. Сборка и первый запуск

```bash
cd geocourse/env
docker compose build
docker compose up -d
docker compose ps
```

**Фактический результат:**

```
Image geoanalytics-lab:2026 — 6.49 GB
DuckDB extension OK: spatial / httpfs / iceberg / h3 FROM community (на этапе сборки)

NAME          SERVICE   STATUS
geo-jupyter   jupyter   Up (healthy)    0.0.0.0:8888->8888/tcp
geo-minio     minio     Up (healthy)    0.0.0.0:9000-9001->9000-9001/tcp
geo-postgis   postgis   Up (healthy)    0.0.0.0:55432->5432/tcp
```

JupyterLab: `http://localhost:8888/lab?token=geolab`, консоль S3: `http://localhost:9001`
(`minioadmin` / `minioadmin`).

### Шаг 6. Проверка окружения из ноутбука

```python
import sys; sys.path.append("/home/jovyan/work/labs/notebooks")
from geolab_utils import env_report, DATA_DIR, offline

rows = env_report(extra=["pyogrio", "rasterio", "movingpandas", "lonboard"])
```

**Фактический вывод в контейнере:**

```
Python        : 3.13.15
Платформа     : Linux-6.18.40.1-microsoft-standard-WSL2-x86_64-with-glibc2.39
Каталог данных: /home/jovyan/work/data
--------------------------------------------------------
OK   geopandas     1.2.1
OK   shapely       2.2.0
OK   pyproj        3.8.0
OK   pyarrow       26.0.1
OK   duckdb        1.5.6
OK   libpysal      4.15.1
OK   esda          2.10.0
OK   h3            4.5.1
OK   folium        1.0.0
OK   sklearn       1.9.1
OK   mapclassify   2.11.0
OK   matplotlib    3.11.2
OK   pyogrio       0.13.0
OK   rasterio      1.5.2
OK   movingpandas  0.22.4
OK   lonboard      0.17.0

Отсутствуют пакеты: нет — окружение полное
```

Нативный фундамент:

```
GEOS      : 3.14.1
PROJ      : 9.9.0
GDAL      : 3.13.3
```

Версии точно совпадают с эталоном ЛР1: Python 3.13.15, GDAL 3.13.3, PROJ 9.9.0,
GEOS 3.14.1. Все 16 проверенных пакетов в статусе `OK`.

### Шаг 7. Проверка DuckDB + `spatial`

```
DuckDB: v1.5.6
ST_AsText: POINT (55.9721 54.7388)
Перепутанный порядок осей: POINT (54.7388 55.9721)

extension_name  installed  loaded
        h3          True   False
      httpfs        True   False
     iceberg        True   False
     spatial        True    True
```

> **Порядок осей.** `ST_Point(x, y)` принимает **долготу** первой. Если подставить широту
> в `x`, ошибки не будет — точка «уедет» в другое место, и это проявится только на карте.
> В DuckDB 2.x функции, чувствительные к порядку осей, требуют явного `geometry_always_xy`.

### Шаг 8. Первый GeoParquet: запись из GeoPandas, чтение из DuckDB

```python
gdf = demo_points(n=2000, seed=42)
out = Path(DATA_DIR) / "lab01" / "points_4326.parquet"
gdf.to_parquet(out, write_covering_bbox=True, index=False)
```

Пространственный предикат в DuckDB:

```sql
LOAD spatial;
SELECT count(*) AS n, round(avg(revenue), 1) AS avg_revenue, round(avg(visits), 1) AS avg_visits
FROM read_parquet('/home/jovyan/work/data/lab01/points_4326.parquet')
WHERE ST_Within(geometry, ST_MakeEnvelope(55.85, 54.68, 56.10, 54.80));
```

**Фактический результат:**

```
2000 точек | CRS: EPSG:4326
Колонки: ['group', 'revenue', 'visits', 'category', 'geometry']
Файл: .../data/lab01/points_4326.parquet — 0.135 МБ
Колонки файла : ['group', 'revenue', 'visits', 'category', 'geometry', 'bbox']
Версия GeoParquet: 1.1.0
Геоколонка    : geometry

   n  avg_revenue  avg_visits
1062      74006.5       171.8
```

`write_covering_bbox=True` добавил struct-колонку `bbox` (bbox covering из GeoParquet 1.1.0).
В партиционированном варианте (Hive-раскладка `group=cluster_0/part-0.parquet`, функция
`write_partitioned_geoparquet`) набор из 2000 точек занимает 0,195 МБ, а запрос по bbox
возвращает те же 1062 строки — движок отбрасывает row groups по статистике, не распаковывая
геометрию.

### Шаг 9. Подключение к PostGIS из ноутбука

```python
points.to_postgis("lab01_points", engine, schema="bronze", if_exists="replace", index=False)
```

**Фактический результат:**

```
PostGIS: 3.5 USE_GEOS=1 USE_PROJ=1 USE_STATS=1
Схемы  : ['bronze', 'gold', 'silver']
Строк в bronze.lab01_points: 2000 | SRID: 4326 | прочитано: 5
[✓] PostGIS отвечает
```

Схемы созданы скриптом `initdb/01_extensions.sql` при первом старте БД на пустом томе.

### Шаг 10. MinIO как S3: запись и чтение GeoParquet

```python
s3.upload_file(str(out), "geolab", "lab01/points_4326.parquet")
```

```sql
CREATE OR REPLACE SECRET minio (
    TYPE s3, KEY_ID 'minioadmin', SECRET 'minioadmin',
    ENDPOINT 'minio:9000', USE_SSL false, URL_STYLE 'path'
);
SELECT count(*) FROM read_parquet('s3://geolab/lab01/points_4326.parquet');
```

**Фактический результат:**

```
Загружено: s3://geolab/lab01/points_4326.parquet
   n
2000
[✓] S3-хранилище отвечает
```

### Шаг 11. Ограничение памяти

```python
con.execute("SET memory_limit='3GB'; SET threads=4; SET preserve_insertion_order=false;")
con.execute("SET temp_directory='/home/jovyan/work/data/tmp'")
```

**Фактический результат:** `memory_limit: 2.7 GiB`, `threads: 4`,
`temp_directory: /home/jovyan/work/data/tmp`.

Лимит контейнера (`6g`) и лимит движка DuckDB задаются раздельно: иначе DuckDB попытается
занять всю видимую память. `temp_directory` на смонтированном томе позволяет выгружать
промежуточные данные на диск вместо падения по OOM.

### Шаг 12. Гигиена git

- `.gitignore`: `data/`, `.env`, `__pycache__/`, `.ipynb_checkpoints/`, `*.duckdb`, `*.parquet`;
- ноутбук хранится парой `lab_01_environment_check.py` (percent-формат, источник истины) +
  `lab_01_environment_check.ipynb` (генерируется `tools/py2ipynb.py`);
- в репозиторий коммитятся ноутбуки **без выводов** (`nbstripout`), в отчёт
  выкладывается ноутбук **с выводами**.

---

## 4. Результаты

Финальный прогон ноутбука в контейнере (офлайн-режим, вариант 4):

```
--------------------------------------------------------
Проверок: 16 | провалов: 0
ЛР1: обязательные проверки пройдены.
```

| Проверка | Результат |
|---|---|
| `geolab_utils` импортирован | ✔ |
| каталог данных доступен для записи | ✔ `/home/jovyan/work/data` |
| geopandas / shapely / pyproj / pyarrow / duckdb | ✔ 1.2.1 / 2.2.0 / 3.8.0 / 26.0.1 / 1.5.6 |
| демо-слой построен | ✔ 2000 точек, EPSG:4326 |
| GeoParquet записан | ✔ 0,135 МБ (один файл), 0,195 МБ (партиционированный набор) |
| bbox covering записан | ✔ колонка `bbox`, GeoParquet 1.1.0 |
| DuckDB `spatial` загружен | ✔ `installed=True, loaded=True` |
| пространственный запрос вернул строки | ✔ 1062 из 2000, avg_revenue 74006,5 |
| PostGIS отвечает | ✔ PostGIS 3.5, схемы `bronze/gold/silver`, 2000 строк, SRID 4326 |
| S3-хранилище отвечает | ✔ бакет `geolab`, чтение по `s3://` — 2000 строк |
| окружение полное | ✔ 16 из 16 пакетов `OK` |
| офлайн-режим | ✔ `offline() == True`, 16/16 проверок |

---

## 5. Каталог встреченных проблем

| Симптом | Причина | Решение |
|---|---|---|
| `Virtualization Enabled In Firmware: No`, Docker не стартует | в BIOS отключена аппаратная виртуализация AMD SVM | включить `SVM Mode` в BIOS/UEFI, перезагрузиться |
| `wsl -d Ubuntu -- …` зависает | «зависшие» процессы `wsl.exe`/`wslhost` от прерванного первого запуска дистрибутива | завершить устаревшие процессы, перезапустить WSL |
| Jupyter падает: `PermissionError: [Errno 13] Permission denied: '/home/jovyan/.local/share'` | именованный том `jupyter-home` смонтирован в `/home/jovyan/.local` с владельцем root, а процесс идёт от `jovyan` (UID 1000) | в Dockerfile заранее создаётся каталог и выставляется владелец `jovyan`; том пересоздан |
| `to_postgis()` → `'to_postgis()' requires geoalchemy2 package` | в окружении нет `geoalchemy2` | добавлен `geoalchemy2=0.20.0` из conda-forge |
| `env_report`: отсутствует `rasterio` | пакет не входил в `environment.yml` | добавлен `rasterio=1.5.2` из conda-forge |
| `ERROR 1: PROJ: proj_create_from_database: Open of /opt/conda/share/proj failed` при `import pyogrio` | GDAL 3.13 не находит базу PROJ без переменной `PROJ_DATA` | `ENV PROJ_DATA=/opt/conda/share/proj` в Dockerfile |
| `GEOLAB_OFFLINE=1 docker compose up -d` не действует: в контейнере `GEOLAB_OFFLINE: None` | переменная не перечислена в `environment:` сервиса compose и не пробрасывается | добавлено `GEOLAB_OFFLINE: "${GEOLAB_OFFLINE:-}"` в `docker-compose.yml` |
| `MissingIDFieldWarning: Cell is missing an id field` при `nbconvert` | у ячеек сгенерированного `.ipynb` не было поля `id` (nbformat 4.5) | конвертер `py2ipynb.py` присваивает ячейкам детерминированные `id` |
| `TypeError: __cinit__() got an unexpected keyword argument 'partition_cols'` | `GeoDataFrame.to_parquet` не поддерживает партиционирование | партиционирование вручную: Hive-раскладка, отдельный файл на партицию (`write_partitioned_geoparquet`) |
| Предупреждение `Geometry is in a geographic CRS. Results from 'centroid'…` | `centroid` в EPSG:4326 | центры ячеек считаются аналитически по шагу сетки |
| `gzip` почти не сжимает архив образа (1,38 → 1,37 ГБ) | слои образа уже хранятся сжатыми (хранилище containerd) | ожидаемо; описано в п. 6 |

---

## 6. Индивидуальное задание (вариант 4)

**N = 3 → `V = (3 mod 12) + 1 = 4`.**

**Текст задания:** выполнить `docker save`/`docker load`, замерить размер архива и время,
затем поднять стенд в режиме без сети (`GEOLAB_OFFLINE=1`) и показать, что ноутбук ЛР1
проходит полностью на fallback-данных.

### 6.1. Экспорт и импорт образа

| Операция | Команда | Время | Размер |
|---|---|---|---|
| Сохранение образа | `docker save geoanalytics-lab:2026 -o geoanalytics-lab-2026.tar` | 33,8 с | 1,38 ГБ |
| Сжатие gzip | `tar.exe -czf geoanalytics-lab-2026.tar.gz geoanalytics-lab-2026.tar` | 34,8 с | 1,37 ГБ |
| Импорт из архива | `docker load -i geoanalytics-lab-2026.tar.gz` | 12,3 с | образ восстановлен, 6.49 ГБ |

Между удалением и импортом образ был удалён (`docker image rm geoanalytics-lab:2026`,
`docker images -q` пусто) и восстановлен из архива без обращения к исходному Dockerfile.
Архив сохранён вне репозитория: `C:\Users\enot2\geocourse-artifacts\geoanalytics-lab-2026.tar.gz`.

Замечание: `tar.gz` практически не меньше `tar` (1,37 против 1,38 ГБ), потому что слои
образа в хранилище containerd уже лежат в сжатом виде; повторное сжатие gzip результата
почти не даёт. Размер образа в `docker images` (6.49 ГБ) — это размер распакованных слоёв.

### 6.2. Работа без сети (`GEOLAB_OFFLINE=1`)

1. Данные предыдущих прогонов удалены: `data/lab01` и `data/tmp`.
2. Стенд пересоздан в офлайн-режиме:

```powershell
$env:GEOLAB_OFFLINE = "1"
docker compose up -d --force-recreate
```

3. На хосте переменная пробрасывается в контейнер (`docker compose exec jupyter bash -lc 'echo $GEOLAB_OFFLINE'` → `1`).
4. Ноутбук выполнен заново:

```
GEOLAB_OFFLINE: 1
offline(): True
overture_release(): 2026-11-18.0
[✓] стенд работает без сети — Overture: 2026-11-18.0
[✓] демо-слой построен на fallback-данных — 2000 точек
...
Проверок: 16 | провалов: 0
ЛР1: обязательные проверки пройдены.
```

В офлайн-режиме сеть не использовалась: `cached_download` не обращается к сети,
`overture_release()` вернул известный релиз-заглушку `2026-11-18.0` вместо запроса к
листингу бакета, синтетические слои `demo_points` построены локально, GeoParquet записан
и прочитан DuckDB, PostGIS и S3-хранилище (внутренняя сеть compose) отвечают.
После проверки стенд возвращён в обычный (сетевой) режим.

---

## 7. Выводы

1. Стенд курса развёрнут и полностью работоспособен: образ `geoanalytics-lab:2026`
   (6.49 ГБ) собран, три сервиса запущены и `healthy`, все 16 проверок ЛР1 пройдены.
2. Версии окружения совпали с эталоном методички (Python 3.13.15, GDAL 3.13.3,
   PROJ 9.9.0, GEOS 3.14.1, geopandas 1.2.1, duckdb 1.5.6 и др.), отсутствующих пакетов нет.
3. Разделение слоёв `Dockerfile` (базовый образ → conda-геостек → pip-добор → расширения
   DuckDB) обеспечивает воспроизводимость и быструю пересборку при правках ноутбуков
   (пересборка после правки `.py`/`.ipynb` не требуется — они в bind mount).
4. На практике подтверждены три подводных камня воспроизводимости: права на именованный
   том `jupyter-home`, отсутствие `geoalchemy2`/`rasterio` в окружении и путь к базе PROJ
   для GDAL (`PROJ_DATA`) при `PROJ_NETWORK=OFF`.
5. Cloud-native схема работает на учебных данных: GeoParquet 1.1.0 с bbox covering
   (0,135 МБ на 2000 точек) читается DuckDB с пространственным фильтром; PostGIS (3.5) и
   S3-хранилище (Silo) отвечают на запросы.
6. Вариант 4 выполнен: экспорт образа занял 33,8 с (1,38 ГБ), импорт — 12,3 с; в режиме
   `GEOLAB_OFFLINE=1` ноутбук проходит полностью на fallback-данных (16/16 проверок).

---

## Приложение А. Команды для воспроизведения

```powershell
cd geocourse\env
docker compose build                          # ~10-30 мин при первой сборке
docker compose up -d
docker compose ps                             # три сервиса healthy

# прогон ноутбука с сохранением выводов в .ipynb
docker compose exec -T jupyter bash -lc "cd /home/jovyan/work && jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 labs/notebooks/lab_01_environment_check.ipynb"

# вариант 4: офлайн-режим
$env:GEOLAB_OFFLINE = "1"
docker compose up -d --force-recreate
# ... прогон ноутбука ...
Remove-Item Env:GEOLAB_OFFLINE
docker compose up -d --force-recreate
```

JupyterLab: <http://localhost:8888/lab?token=geolab>.

## Приложение Б. Ноутбук

- `reports/lab01/lab_01_environment_check.ipynb` — **исполненный ноутбук с выводами**
  (артефакт для сдачи и проверки: 22 ячейки, 10 markdown + 12 code, у всех 12 code-ячеек
  сохранены выводы; 16 проверок самопроверки, провалов 0, прогон в офлайн-режиме);
- `labs/notebooks/lab_01_environment_check.ipynb` — тот же ноутбук **без выводов**
  (правило курса для рабочего репозитория);
- `labs/notebooks/lab_01_environment_check.py` — исходник в percent-формате
  (источник истины, из него генерируется `.ipynb` командой `python tools/py2ipynb.py`).
