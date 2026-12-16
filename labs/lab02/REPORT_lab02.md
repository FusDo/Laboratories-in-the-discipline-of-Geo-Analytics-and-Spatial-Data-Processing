# Отчёт по лабораторной работе № 2

**Дисциплина:** Геоаналитика и обработка пространственных данных
**Тема:** Приём и подготовка пространственных данных: от источника к слою silver

**Студент:** Сахаутдинов Амир Айратович  **Группа:** ИСТ-ИСТ-203М  **Вариант:** `V = (3 mod 12) + 1 = 4`
**Дата:** 16.12.2026
**Преподаватель:** Абдуллин Айдар Хайдарович, к.т.н., доцент, кафедра ГИС

---

## 1. Цель работы

Построить воспроизводимый конвейер приёма пространственных данных «источник → bronze → silver»:
получить объекты из Overture Maps и OpenStreetMap (с кэшем и автономным fallback), привести
к единой системе координат, провалидировать геометрии, профилировать качество набором
формальных правил-контрактов, выполнить дедупликацию и conflation двух источников, записать
результат в GeoParquet с партиционированием и в PostGIS, зафиксировав метаданные приёма.

### Вариант 4 (`N = 3`)

| Параметр | Значение |
|---|---|
| Город / AOI | Санкт-Петербург, Васильевский остров |
| bbox (`west,south,east,north`) | `30.21,59.92,30.30,59.96` |
| Тема и тип Overture | `transportation` / `segment` |
| Второй источник | Geofabrik `.osm.pbf` (СЗФО) |
| Дополнительная задача | валидация линий: `is_simple`, нулевая длина, висячие узлы |

Дополнительно в работе: собственный словарь классов дорог (15 классов → 5 групп
партиционирования), три дополнительных правила качества (`line_is_simple`,
`line_length_positive`, `dangling_nodes_share`), целевая СК — **EPSG:32636 (UTM 36N)**:
зона 36 покрывает 30–36° в.д. (осевой меридиан 33° в.д.), что корректно для долготы
30.21–30.30° в.д.; зона 32640 из общей части методички предназначена для Уфы (54–60° в.д.).

### Статус выполнения

| Шаг | Статус |
|---|---|
| 1. Параметры приёма и AOI | ✔ выполнено |
| 2–5. Приём Overture/OSM + fallback | ✔ выполнено (ветка `synthetic`, см. п. 2.3) |
| 6. Слой bronze + manifest | ✔ выполнено |
| 7. Приведение CRS и контроль осей | ✔ выполнено |
| 8. Валидация геометрий | ✔ выполнено |
| 9. Правила-контракты и отчёт качества | ✔ выполнено (14 правил) |
| 10. Дедупликация и conflation | ✔ выполнено |
| 11. GeoParquet (партиционирование) и PostGIS | ✔ выполнено |
| 12. Итоговый manifest и самопроверка | ✔ выполнено (11/11 проверок) |

---

## 2. Условия выполнения

### 2.1. Стенд

Стенд из ЛР1 (`env/docker-compose.yml`): сервисы `geo-jupyter`, `geo-postgis`, `geo-minio`
в состоянии `healthy`; образ `geoanalytics-lab:2026` (Python 3.13.15, GDAL 3.13.3,
PROJ 9.9.0, GEOS 3.14.1, geopandas 1.2.1, duckdb 1.5.6, pyogrio 0.13.0, rasterio 1.5.2,
sqlalchemy 2.0.44, geoalchemy2 0.20.0). Рабочая область: `/home/jovyan/work/data/lab02/`.

### 2.2. Источники и реализация веток

| Источник | Реализация в ноутбуке |
|---|---|
| Overture Maps (S3) | DuckDB + `httpfs`/`spatial`, анонимный `SECRET` с пустыми ключами и `SCOPE 's3://overturemaps-us-west-2'`, фильтр по `bbox.xmin/ymin`, `ST_AsWKB(geometry)` |
| OpenStreetMap | Geofabrik `.osm.pbf` (СЗФО, ~632 МБ), драйвер OSM через `pyogrio` (слой `lines`, bbox-фильтр), кэш извлечённого слоя |
| Fallback | `synth_segments()` / `synth_osm_lines()` на основе `demo_lines()` с умышленными дефектами |

Все загрузки — через `load_or_synth()`: в режиме `GEOLAB_OFFLINE=1` или при ошибке
источника ноутбук переходит на синтетическую ветку и печатает причину.

### 2.3. Какая ветка использована в этом прогоне

**Ветка `synthetic` (автономный режим).** Прямой SQL к Overture работает (проверено:
запрос по bbox вернул 14 037 сегментов за ~114 с), однако загрузка экстракта Geofabrik
631 МБ шла со скоростью ~0.5–1 МБ/с (за ~4.5 мин скачано ~250 МБ) и была прервана;
для согласованности обоих источников конвейер выполнен на синтетических данных — это
обязательный fallback методички. Реальная ветка реализована в `load_overture()` и
`load_osm()` и включается автоматически при наличии сети/кэша `cache/`.

Синтетические данные (`seed=42`, город шире AOI) умышленно содержат брак: дубли по `id`
(60 строк), дубли по «имя + координаты» (25), одинаковые геометрии с разными названиями
(20 пар), `None`-геометрии (18), пустые геометрии (18), невалидные линии с малой длиной
(15), самопересекающиеся «бабочки» (25), перевёрнутые оси (10), выбросы в Москве (5),
неизвестные классы (15), выбросы `confidence` (10), пропуски имён.

Итог приёма: **Overture — 1905 строк, OSM — 700 строк** (450 «парных» + 250 негативных).

---

## 3. Ход выполнения

### Шаг 1. Параметры приёма и AOI

```
AOI spb_vasilievsky: bbox=(30.21, 59.92, 30.3, 59.96)
bbox Overture CLI : 30.21,59.92,30.3,59.96     (west,south,east,north)
bbox Overpass     : 59.92,30.21,59.96,30.3     (south,west,north,east)
площадь AOI ~ 22.4 км²
Релиз Overture  : 2026-11-18.0 | схема: v2.0.0
Тема/тип        : transportation/segment
```

Порядок осей bbox различается у Overture CLI, Overpass и `ST_MakeEnvelope`; AOI хранится
в одном словаре, строки запросов строятся двумя функциями-адаптерами `bbox_overture_cli()`
и `bbox_overpass()`.

### Шаг 2–5. Приём и fallback

```
[offline] Overture transportation/segment: сеть отключена, проверяем кэш/fallback
[fallback] Overture transportation/segment: RuntimeError: режим offline: кэш Overture отсутствует
[fallback] Overture transportation/segment: используются синтетические данные — результаты воспроизводимы, но модельные
[offline] OSM highway (Geofabrik, СЗФО): сеть отключена, проверяем кэш/fallback
[fallback] OSM highway (Geofabrik, СЗФО): RuntimeError: режим offline: кэш OSM отсутствует
источник: synthetic | Overture строк: 1905 | OSM строк: 700
```

### Шаг 6. Слой bronze и метаданные

```
segments_raw.parquet      0.189 МБ | строк: 1905
pyarrow metadata keys   : ['pandas', 'geo', 'geolab_manifest']
manifest.json записан
[✓] bronze и manifest.json записаны
```

`manifest.json` содержит `source`, `source_url`, `release` (`2026-11-18.0`),
`schema_version` (`v2.0.0`), `ingested_at` (UTC ISO-8601), `crs` (`EPSG:4326`),
`aoi_name`, `bbox_4326`, `row_count`, `license`, `attribution`, `pipeline_version`,
`source_branch`. Тот же манифест продублирован в pyarrow-метаданных файла (ключ
`geolab_manifest`). Bronze не очищается: все дефекты остаются в слое.

### Шаг 7. Приведение CRS и контроль порядка осей

```
bounds UTM (xmin, ymin, xmax, ymax): [ 342847.4 3668823.6 3140430.8 6652499.9]
always_xy transform(30.25, 59.94) -> (346363.1, 6647921.2)
непустых геометрий      : 1869 из 1905
вне допустимых диапазонов: 0
вне полигона AOI         : 1181
round-trip max Δ : 4.263e-14 градуса
```

Огромный разброс границ UTM (x до 3.14 млн) — следствие 10 точек с перевёрнутыми осями:
пара (lat=59.94, lon=30.25) после перестановки даёт «долготу» 59.94° (валидный диапазон
долготы, поэтому проверка диапазонов её не ловит) и выпадает из AOI-полигона. Round-trip
`4326 → 32636 → 4326` даёт расхождение ~4·10⁻¹⁴ градуса. Для pyproj использован
`always_xy=True`.

### Шаг 8. Валидация геометрий

```
     класс дефекта   n   доля
  geometry is None  18 0.0094
 geometry is empty  18 0.0094
  invalid geometry  15 0.0079
   non-simple line  25 0.0131
       zero length  15 0.0079
duplicate geometry 198 0.1039
      duplicate id 120 0.0630
name is None/empty 111 0.0583
unknown road_class  15 0.0079

причины невалидности:
Too few points in geometry component  — 15 (по 1)

невалидных геометрий        : 15
после make_valid невалидных : 0
сменили тип геометрии       : 15
Δ длины после make_valid, max: 0.000000 м
```

Для темы `transportation/segment` важны линии нулевой длины: `LineString` из двух
совпадающих точек GEOS считает невалидной (`Too few points in geometry component`), а
`make_valid` превращает её в `Point` — тип геометрии меняется у всех 15 линий. Поэтому
после исправления обязателен фильтр по ожидаемому типу: 15 «точек» отброшены. Самопересекающиеся
«бабочки» формально валидны, но не `is_simple` — их ловит правило `line_is_simple`
(после `make_valid` они остаются не-`is_simple` и отбрасываются). Площади/длины
считаются только в EPSG:32636.

### Шаг 9. Правила-контракты (bronze)

| Правило | Уровень | n_total | n_bad | Доля | Порог | Пройдено |
|---|---|---|---|---|---|---|
| `geom_not_null` | error | 1905 | 18 | 0.00945 | 0.00 | False |
| `geom_not_empty` | error | 1905 | 18 | 0.00945 | 0.00 | False |
| `geom_valid` | error | 1905 | 15 | 0.00787 | 0.01 | True |
| `geom_type_expected` | error | 1905 | 0 | 0.00000 | 0.00 | True |
| `crs_expected` | error | 1905 | 0 | 0.00000 | 0.00 | True |
| `coords_in_aoi` | error | 1905 | 1181 | 0.61995 | 0.02 | False |
| `id_unique` | error | 1905 | 120 | 0.06299 | 0.00 | False |
| `name_completeness` | warning | 1905 | 111 | 0.05827 | 0.20 | True |
| `category_in_vocab` | warning | 1905 | 15 | 0.00787 | 0.10 | True |
| `confidence_range` | warning | 1905 | 10 | 0.00525 | 0.05 | True |
| `duplicate_geometry` | warning | 1905 | 198 | 0.10394 | 0.05 | False |
| `line_is_simple` (вар. 4) | error | 1905 | 25 | 0.01312 | 0.01 | False |
| `line_length_positive` (вар. 4) | error | 1905 | 15 | 0.00787 | 0.00 | False |
| `dangling_nodes_share` (вар. 4) | warning | 3496 узлов | 3262 | 0.93307 | 0.95 | True |

```
Блокирующих правил до очистки: 6
['geom_not_null', 'geom_not_empty', 'coords_in_aoi', 'id_unique', 'line_is_simple', 'line_length_positive']
```

`confidence_range` неприменимо к реальной теме `transportation` (поля `confidence` нет);
в синтетике поле добавлено, правило проверяет диапазон [0, 1]. `dangling_nodes_share`:
узлы — концы линий, округлённые до 0.1 м в UTM; висячий узел встречается ровно один раз.

### Шаг 10. Очистка, дедупликация и conflation

```
dropped_missing             : 36    (None + пустые)
make_valid_type_changed     : 15    (линии нулевой длины -> Point)
make_valid_max_len_delta_m  : 0.0
dropped_type                : 15
dropped_zero_or_nonsimple   : 25
dropped_outside_aoi         : 1181
dedup_id_removed            : 24
dedup_name_coords_removed   : 11
kept_same_coordinates       : 14    (оставлены: разные организации в одной точке)
dropped_unknown_category    : 5
осталось: 608 из 1905 (68.1% потери)
```

Значительная потеря связана с синтетическим городом шире прямоугольника AOI (около
трети линий вне AOI), а также с внесёнными дефектами. Объекты с совпадающими
координатами, но разными названиями, не считаются дублями и остаются в silver
(`duplicate_geometry` — warning).

**Conflation Overture ↔ OSM** (EPSG:32636, `sjoin_nearest`, радиус 120 м,
`score = 0.4·(1 − d/120) + 0.6·J`, порог матча 0.6, требуется совпадение класса):

```
кандидатов (<= 120 м): 260
матчей                : 100
needs_review          : 64
dist_m: median=1.4, p90=3.0, max=4.1
эталон (gt синтетики): TP=97 FP=3 FN=57
precision=0.970 recall=0.630 F1=0.764
```

Эталон для оценки precision/recall/F1 в синтетической ветке — встроенные метки
`gt_ovt_id` (каждая «парная» OSM-линия порождена сдвигом конкретной линии Overture).
В реальной ветке эталон должен размечаться вручную (в ноутбуке предусмотрена ветка
вывода 5 наихудших пар без gt).

Три ложных срабатывания (все — на внесённых парах «одинаковая геометрия, соседнее
название»):

| osm_name | ovt_name | dist_m | Jaccard | score |
|---|---|---|---|---|
| гаванская улица | Гаванская улица (соседний вход) | 0.342 | 0.500 | 0.699 |
| Малый проспект В.О. | Малый проспект В.О. (соседний вход) | 0.081 | 0.667 | 0.800 |
| 1-Я ЛИНИЯ В.О. | 1-я линия В.О. (соседний вход) | 1.742 | 0.714 | 0.823 |

Пропуски (FN = 57) — линии с переименованным названием/несовпавшим классом и OSM-линии,
у которых исходная линия Overture отброшена очисткой (вне AOI/брак). Найденная пара OSM
проставлена в silver (`osm_match_id`, `conflation_score`): 100 строк.

### Шаг 11. GeoParquet с партиционированием и PostGIS

```
category_group=arterial/part-0.parquet        0.020 МБ
category_group=collector/part-0.parquet       0.029 МБ
category_group=cycle/part-0.parquet           0.020 МБ
category_group=local/part-0.parquet           0.054 МБ
category_group=pedestrian/part-0.parquet      0.031 МБ
партиций: 5 | файлов: 5 | строк в silver: 608
```

Чтение партиционированного набора DuckDB (`read_parquet(..., hive_partitioning=1)`):

| category_group | n |
|---|---|
| arterial | 21 |
| collector | 97 |
| cycle | 20 |
| local | 353 |
| pedestrian | 117 |

Фильтр по партиции `category_group = 'arterial'` → 21 строка.

PostGIS:

```
bronze.segments_raw: 1905 строк
silver.segments    : 608 строк, GiST-индекс segments_geom_gix создан
план запроса по bbox: по умолчанию: Seq Scan; enable_seqscan=off: Index Scan
```

На таблице из 608 строк планировщик по умолчанию выбирает `Seq Scan` (это дешевле для
малого объёма); при `SET enable_seqscan = off` план показывает
`Bitmap Index Scan on segments_geom_gix`, то есть GiST-индекс работоспособен. В реальной
ветке с десятками тысяч сегментов индекс включается и без принуждения.

### Шаг 12. Отчёт качества после очистки, manifest и самопроверка

| Правило | Уровень | n_bad (silver, 608) | Доля | Пройдено |
|---|---|---|---|---|
| `geom_not_null` | error | 0 | 0 | True |
| `geom_not_empty` | error | 0 | 0 | True |
| `geom_valid` | error | 0 | 0 | True |
| `geom_type_expected` | error | 0 | 0 | True |
| `crs_expected` | error | 0 | 0 | True |
| `coords_in_aoi` | error | 0 | 0 | True |
| `id_unique` | error | 0 | 0 | True |
| `name_completeness` | warning | 47 | 0.0773 | True |
| `category_in_vocab` | warning | 0 | 0 | True |
| `confidence_range` | warning | 6 | 0.0099 | True |
| `duplicate_geometry` | warning | 14 | 0.0230 | True |
| `line_is_simple` | error | 0 | 0 | True |
| `line_length_positive` | error | 0 | 0 | True |
| `dangling_nodes_share` | warning | 1188 из 1202 | 0.9884 | False |

```
Блокирующих правил после очистки: 0 []
Проверок: 11 | провалов: 0
ЛР2: обязательные проверки пройдены.
```

Единственное формально не пройденное правило — **warning** `dangling_nodes_share`
(98,8 % узлов висячие): синтетическая «уличная сеть» состоит из независимых отрезков,
которые почти не стыкуются концами, поэтому доля висячих узлов высока. Для реальных
данных OSM/Overture линии образуют связную сеть и доля висячих узлов существенно ниже;
правило имеет уровень `warning` и не блокирует silver, но сигнализирует о фрагментации.

`quality_report.parquet` содержит оба этапа (bronze + silver, колонка `stage`).
`manifest.json` дополнен: `lineage` (bronze-файл, релиз, схема, тема, ветка), ссылка на
`quality_report.parquet`, словарь `cleaning`, параметры и результаты `conflation`
(радиус, веса, пороги, число кандидатов/матчей/needs_review, метрики), `counts`
(1905 → 608, 100 строк с OSM-парой), `crs_bronze`, `crs_target`, список файлов silver.

---

## 4. Результаты

| Проверка | Результат |
|---|---|
| silver непустой | ✔ 608 сегментов |
| в silver нет None/пустых геометрий | ✔ |
| 100 % геометрий валидны | ✔ |
| ключ `id` уникален | ✔ |
| CRS silver == EPSG:32636 | ✔ |
| все координаты внутри AOI | ✔ |
| файлы bronze/silver/quality_report/manifest на месте | ✔ |
| блокирующих правил после очистки нет | ✔ |
| PostGIS: silver.segments записан | ✔ |
| bronze.segments_raw в PostGIS | ✔ 1905 строк |
| GeoParquet-партиции | ✔ 5 партиций, читаются с `hive_partitioning=1` |
| conflation | ✔ 100 матчей, 64 needs_review; P=0.970, R=0.630, F1=0.764 |

---

## 5. Каталог встреченных проблем

| Симптом | Причина | Решение |
|---|---|---|
| `AttributeError: 'float' object has no attribute 'lower'` при генерации OSM | в pandas `None` в строковой колонке превращается в `NaN` | явная проверка `pd.isna(name)` перед строковыми операциями |
| В отчёте `geometry is empty` = 36 вместо 18 | `GeoSeries.fillna(Point()).is_empty` считает `None` пустой геометрией | helper `geom_flags()`: `empty = (~null) & fillna(Point()).is_empty`, `None` и пустые различаются |
| Предупреждения `Geometry is in a geographic CRS…centroid` | `centroid` в EPSG:4326 | центроиды и `within` считаются в EPSG:32636 (AOI-полигон приведён к целевой СК) |
| `make_valid` превратил 15 линий в `Point` | линия нулевой длины невалидна (`Too few points in geometry component`), `make_valid` даёт точку | после `make_valid` фильтр по типам `LineString/MultiLineString`; 15 строк отброшены |
| «Бабочки» не попали в `geom_valid` | самопересекающийся `LineString` формально валиден в GEOS | отдельное правило темы `line_is_simple` (error) ловит их; после очистки отброшены |
| `sjoin_nearest(max_distance=120)` в градусах дал бы ошибку | градусы не метры | все расстояния/буферы — только в EPSG:32636 |
| Geofabrik `.osm.pbf` (632 МБ) качался ~0.5–1 МБ/с | медленный канал | загрузка прервана, использована обязательная синтетическая ветка; кэш/загрузчик готовы для сети |
| Планировщик PostGIS выбрал `Seq Scan` | таблица всего 608 строк | честно показаны оба плана; GiST проверен через `enable_seqscan = off` (`Bitmap Index Scan on segments_geom_gix`) |

---

## 6. Индивидуальное задание (вариант 4) — что специфично

- AOI и СК: Васильевский остров (Санкт-Петербург), UTM **36N (EPSG:32636)**; обоснование
  выбора зоны приведено в п. 1.
- Тема: `transportation` / `segment` — линии; валидация линий включает `is_simple`,
  нулевую длину и висячие узлы (дополнительное правило `dangling_nodes_share`).
- Контролируемый словарь: 15 классов дорог → 5 групп (`arterial`, `collector`, `local`,
  `pedestrian`, `cycle`), по ним партиционирован GeoParquet.
- Дополнительные правила (сверх базовых 11): `line_is_simple`, `line_length_positive`,
  `dangling_nodes_share`; итого 14 правил качества.

---

## 7. Выводы

1. Построен воспроизводимый конвейер `источник → bronze → silver`: bronze сохраняет
   данные «как есть» с метаданными приёма, silver содержит только записи, прошедшие
   правила качества (блокирующих правил 0).
2. Профилирование по 14 контрактам выявило 6 блокирующих нарушений в bronze; после
   `make_valid`, фильтрации по типам, AOI, дедупликации и словарю категорий все
   error-правила пройдены.
3. `make_valid` меняет тип геометрии (15 линий нулевой длины → точки) — контроль типов
   после исправления обязателен; самопересечения линий ловятся отдельным правилом
   `is_simple`.
4. Conflation по расстоянию + Жаккару даёт precision 0.970 при recall 0.630: высокая
   точность обеспечена классовой совместимостью и порогом 0.6, полнота ограничена
   переименованиями и строгим совпадением класса; пары 0.4–0.6 отправлены на
   `needs_review`.
5. Silver записан в партиционированный GeoParquet (5 партиций по `category_group`,
   чтение с `hive_partitioning=1`) и в PostGIS (`silver.segments` + GiST-индекс),
   metadata/lineage зафиксированы в `manifest.json` и `quality_report.parquet`.

---

## Приложение А. Файлы лабораторной

```
labs/lab02/
├── REPORT_lab02.md
├── lab_02_data_preparation.py     # исходник в percent-формате
└── lab_02_data_preparation.ipynb  # исполненный ноутбук с выводами
```

Артефакты конвейера (том `data/`, в git не входят): `data/lab02/bronze/segments_raw.parquet`,
`data/lab02/silver/segments/category_group=*/part-0.parquet`,
`data/lab02/quality_report.parquet`, `data/lab02/manifest.json`,
`data/lab02/conflation_candidates.parquet`, `data/lab02/conflation_matches.parquet`.

Запуск (из `geocourse/env`, стенд поднят): открыть в JupyterLab
`labs/lab02/lab_02_data_preparation.ipynb` или выполнить
`docker compose exec -T -e GEOLAB_OFFLINE=1 jupyter bash -lc "cd /home/jovyan/work && jupyter nbconvert --to notebook --execute --inplace labs/lab02/lab_02_data_preparation.ipynb"`.
