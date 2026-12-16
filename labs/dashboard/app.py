"""Геоаналитический дашборд ЛР8 (вариант 4: городская мобильность — треки).

Трёхслойная архитектура: витрина Parquet + DuckDB (storage) → параметризованный SQL
с кэшированием (query) → Streamlit + pydeck H3HexagonLayer/ArcLayer (view).
"""
from __future__ import annotations

import io
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import h3
import mapclassify as mc
import numpy as np
import pandas as pd
import pydeck as pdk
import pyarrow as pa
import pyarrow.parquet as pq
import streamlit as st

st.set_page_config(page_title="Городская мобильность — дашборд ЛР8", layout="wide")

DATA_DIR = Path(os.environ.get("GEOLAB_DATA", "/data"))
MART_DIR = DATA_DIR / "mart"
K_ANON = int(os.environ.get("DASH_K_ANON", "5"))
DEFAULT_RES = int(os.environ.get("DASH_H3_RES", "8"))
OFFLINE = os.environ.get("GEOLAB_OFFLINE", "1") == "1"

RES_COL = {7: "h3_r7", 8: "h3_r8", 9: "h3_r9"}
SCHEMES = ["Quantiles", "NaturalBreaks", "EqualInterval", "StdMean"]
METRICS = {
    "Число наблюдений (точек)": ("n_points", "seq", "точек"),
    "Средняя скорость, м/с": ("avg_speed", "seq", "м/с"),
    "Доля стоянок": ("stop_share", "seq", "доля 0–1"),
    "z-оценка средней скорости": ("z_speed", "div", "z-оценка"),
}
SEQ5 = ["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494"]
DIV5 = ["#2166ac", "#67a9cf", "#f7f7f7", "#ef8a62", "#b2182b"]


@st.cache_data(ttl=60)
def load_meta(mart_dir: str) -> dict:
    return json.loads((Path(mart_dir) / "meta.json").read_text(encoding="utf-8"))


@st.cache_resource
def get_con(mart_dir: str):
    path = str(Path(mart_dir) / "mart.duckdb")
    con = duckdb.connect(path, read_only=True)
    con.execute(f"SET GLOBAL file_search_path = '{mart_dir.replace(chr(39), chr(39) * 2)}'")
    try:
        con.execute("LOAD spatial")
    except Exception:
        pass
    return con


meta = load_meta(str(MART_DIR))
con = get_con(str(MART_DIR))
DATES = meta.get("dates", [])
CATS = meta.get("categories", [])


def log_query(label: str, ms: float, rows: int):
    st.session_state.setdefault("query_log", []).append(
        {"время": datetime.now().strftime("%H:%M:%S"), "запрос": label,
         "мс": round(ms, 2), "строк": int(rows)})


def run_df(_con, sql: str, params: list, label: str) -> pd.DataFrame:
    t0 = time.perf_counter()
    cur = _con.cursor()
    try:
        df = cur.execute(sql, params).df()
    finally:
        cur.close()
    log_query(label, (time.perf_counter() - t0) * 1000, len(df))
    return df


def _filters(date_from: str, date_to: str, hmin: int, hmax: int, cats: tuple):
    cat_ph = ",".join(["?"] * len(cats)) if cats else "NULL"
    sql = (f"date BETWEEN ? AND ? AND hour BETWEEN ? AND ? "
           f"AND category IN ({cat_ph})") if cats else "1=0"
    params = [date_from, date_to, hmin, hmax, *cats] if cats else []
    return sql, params


@st.cache_data(ttl=300, show_spinner=False)
def q_kpi(_con, date_from, date_to, hmin, hmax, cats):
    where, params = _filters(date_from, date_to, hmin, hmax, cats)
    sql = (f"SELECT count(DISTINCT track_id) AS trips, count(*) AS points, "
           f"avg(speed_mps) AS avg_speed, avg(CASE WHEN is_stop THEN 1.0 ELSE 0.0 END) AS stop_share "
           f"FROM facts WHERE {where}")
    cur = _con.cursor()
    try:
        return cur.execute(sql, params).df()
    finally:
        cur.close()


@st.cache_data(ttl=300, show_spinner=False)
def q_daily(_con, date_from, date_to, hmin, hmax, cats):
    where, params = _filters(date_from, date_to, hmin, hmax, cats)
    sql = (f"SELECT date, count(DISTINCT track_id) AS trips, avg(speed_mps) AS avg_speed, "
           f"avg(CASE WHEN is_stop THEN 1.0 ELSE 0.0 END) AS stop_share "
           f"FROM facts WHERE {where} GROUP BY date ORDER BY date")
    return run_df(_con, sql, params, "динамика по дням")


@st.cache_data(ttl=300, show_spinner=False)
def q_category(_con, date_from, date_to, hmin, hmax, cats):
    where, params = _filters(date_from, date_to, hmin, hmax, cats)
    sql = (f"SELECT category, count(*) AS points, avg(speed_mps) AS avg_speed "
           f"FROM facts WHERE {where} GROUP BY category ORDER BY category")
    return run_df(_con, sql, params, "разрез по категориям")


@st.cache_data(ttl=300, show_spinner=False)
def q_h3(_con, res, date_from, date_to, hmin, hmax, cats, k_anon):
    where, params = _filters(date_from, date_to, hmin, hmax, cats)
    sql = f"""
        SELECT h3, any_value(h3_lat) AS h3_lat, any_value(h3_lon) AS h3_lon,
               sum(n_points) AS n_points, sum(n_trips) AS n_trips,
               sum(avg_speed * n_points) / sum(n_points) AS avg_speed,
               sum(stop_share * n_points) / sum(n_points) AS stop_share
        FROM agg_h3
        WHERE res = ? AND {where}
        GROUP BY h3
        HAVING sum(n_points) >= ?
        ORDER BY n_points DESC
    """
    cur = _con.cursor()
    try:
        t0 = time.perf_counter()
        df = cur.execute(sql, [res, *params, k_anon]).df()
        log_query("карта: агрегат H3 (предагрегат, +k-анон)", (time.perf_counter() - t0) * 1000, len(df))
    finally:
        cur.close()
    if len(df):
        mu = df["avg_speed"].mean()
        sd = df["avg_speed"].std(ddof=0) or 1.0
        df["z_speed"] = (df["avg_speed"] - mu) / sd
    else:
        df["z_speed"] = []
    return df


@st.cache_data(ttl=300, show_spinner=False)
def q_cell_details(_con, res, cell, date_from, date_to, hmin, hmax, cats):
    col = RES_COL[res]
    where, params = _filters(date_from, date_to, hmin, hmax, cats)
    sql = (f"SELECT fact_id, track_id, point_id, timestamp, hour, category, speed_mps, "
           f"is_stop, lat, lon FROM facts WHERE {col} = ? AND {where} ORDER BY timestamp LIMIT 1000")
    return run_df(_con, sql, [cell, *params], f"детали ячейки {cell[:10]}…")


@st.cache_data(ttl=300, show_spinner=False)
def q_od(_con, hmin, hmax, cats, min_trips):
    cat_ph = ",".join(["?"] * len(cats)) if cats else "NULL"
    sql = (f"SELECT origin_h3, dest_h3, any_value(origin_lat) AS origin_lat, "
           f"any_value(origin_lon) AS origin_lon, any_value(dest_lat) AS dest_lat, "
           f"any_value(dest_lon) AS dest_lon, sum(trips) AS trips, "
           f"avg(avg_duration_min) AS avg_duration_min "
           f"FROM agg_od WHERE hour BETWEEN ? AND ? AND category IN ({cat_ph}) "
           f"GROUP BY origin_h3, dest_h3 HAVING sum(trips) >= ? ORDER BY trips DESC LIMIT 500")
    params = [hmin, hmax, *cats, min_trips] if cats else [hmin, hmax, None, min_trips]
    return run_df(_con, sql, params, "OD-потоки")


def hex_to_rgb(hx: str):
    hx = hx.lstrip("#")
    return [int(hx[i:i + 2], 16) for i in (0, 2, 4)]


def classify(df: pd.DataFrame, col: str, scheme: str, bins_fixed=None):
    vals = df[col].astype(float).fillna(0.0).to_numpy()
    if len(vals) == 0:
        return np.array([], dtype=int), []
    use_fixed = bins_fixed is not None and scheme != "StdMean"
    if use_fixed:
        bins = list(bins_fixed)
        yb = np.clip(np.digitize(vals, bins), 0, len(bins))
        return yb, bins
    try:
        if scheme == "StdMean":
            cl = mc.StdMean(vals)
            return np.asarray(cl.yb), [float(b) for b in cl.bins]
        k = min(5, max(1, len(np.unique(vals))))
        cl = getattr(mc, scheme)(vals, k=k)
        return np.asarray(cl.yb), [float(b) for b in cl.bins]
    except Exception:
        cl = mc.Quantiles(vals, k=min(5, max(1, len(np.unique(vals)))))
        return np.asarray(cl.yb), [float(b) for b in cl.bins]


# ---------------- Sidebar: единый источник истины состояния фильтров ----------------
st.sidebar.title("Фильтры")
date_from = st.sidebar.selectbox("Дата с", DATES, index=0)
date_to = st.sidebar.selectbox("Дата по", DATES, index=len(DATES) - 1)
if date_from > date_to:
    date_from, date_to = date_to, date_from
hmin, hmax = st.sidebar.slider("Часы суток", 0, 23, (0, 23))
cats_sel = st.sidebar.multiselect("Категории поездок", CATS, default=CATS)
res = st.sidebar.selectbox("Разрешение H3", [7, 8, 9], index=[7, 8, 9].index(DEFAULT_RES))
metric_label = st.sidebar.selectbox("Слой карты", list(METRICS.keys()))
metric_col, scale_type, metric_units = METRICS[metric_label]
scheme = st.sidebar.selectbox("Схема классификации", SCHEMES)
fixed_classes = st.sidebar.checkbox("Фиксированные классы (сравнение периодов)", value=False)
od_max_cfg = int(meta.get("od_max_trips", 1))
od_slider_max = max(2, od_max_cfg)
od_slider_default = 1 if od_max_cfg <= 1 else min(2, od_slider_max)
od_threshold = st.sidebar.slider("Порог OD-потока, поездок", 1, od_slider_max, od_slider_default)
st.sidebar.caption(f"Витрина: seed={meta['seed']}, k={K_ANON}, сгенерирована {meta['generated_at'][:10]} "
                   f"(синтетические данные, {meta['n_facts']} точек, {meta['n_tracks']} треков)")
st.sidebar.caption("Базовая подложка отключена (offline-режим): слои отображаются на нейтральном фоне.")

cats_tuple = tuple(cats_sel)
if not cats_tuple:
    st.warning("Выберите хотя бы одну категорию поездок.")
    st.stop()

# ---------------- KPI ----------------
st.title("Городская мобильность: треки, стоянки и OD-потоки")
st.caption(f"Роль: аналитик транспорта · период {date_from} … {date_to}, часы {hmin:02d}–{hmax:02d} · "
           f"CRS данных: EPSG:4326 (визуализация), расчёты времени — локальное время треков")

kpi = q_kpi(con, date_from, date_to, hmin, hmax, cats_tuple).iloc[0]
span_days = (datetime.fromisoformat(date_to) - datetime.fromisoformat(date_from)).days + 1
prev_to = (datetime.fromisoformat(date_from) - timedelta(days=1)).strftime("%Y-%m-%d")
prev_from = (datetime.fromisoformat(date_from) - timedelta(days=span_days)).strftime("%Y-%m-%d")
kpi_prev = q_kpi(con, prev_from, prev_to, hmin, hmax, cats_tuple).iloc[0]

c1, c2, c3, c4 = st.columns(4)


def _delta(cur_val, prev_val):
    try:
        if pd.isna(prev_val) or prev_val == 0:
            return None
        return f"{100 * (cur_val - prev_val) / prev_val:+.1f}% к пред. периоду"
    except Exception:
        return None


c1.metric("Число поездок (треков)", f"{int(kpi['trips']):,}", _delta(kpi["trips"], kpi_prev["trips"]))
c2.metric("Точек наблюдений", f"{int(kpi['points']):,}", _delta(kpi["points"], kpi_prev["points"]))
c3.metric("Средняя скорость, м/с", f"{kpi['avg_speed']:.2f}", _delta(kpi["avg_speed"], kpi_prev["avg_speed"]))
c4.metric("Доля времени в стоянках", f"{100 * kpi['stop_share']:.1f}%",
          _delta(kpi["stop_share"], kpi_prev["stop_share"]))

sup = meta["suppression"][str(res)]
st.info(
    f"Опубликованные ячейки H3 r{res}: порог k-анонимности k={K_ANON}; подавлено "
    f"{100 * sup['suppressed_group_share']:.1f}% групп (ячейка × месяц × категория), потеряно "
    f"{100 * sup['points_suppressed_share']:.1f}% точек, полностью подавлено ячеек: "
    f"{sup['cells_fully_suppressed']} из {sup['cells']}. KPI рассчитаны по полному набору фактов; "
    f"карта и экспорт — только по опубликованным ячейкам."
)

# ---------------- Tabs ----------------
tab_overview, tab_map, tab_details, tab_perf = st.tabs(["Обзор", "Карта", "Детали", "Производительность"])

with tab_overview:
    st.subheader("Динамика по дням")
    daily = q_daily(con, date_from, date_to, hmin, hmax, cats_tuple)
    if len(daily):
        daily_plot = daily.set_index("date")[["avg_speed", "stop_share"]]
        st.line_chart(daily_plot)
        st.caption("Средняя скорость (м/с) и доля стоянок по дням; фильтры часов и категорий применены.")
    st.subheader("Поездки по категориям")
    cat_df = q_category(con, date_from, date_to, hmin, hmax, cats_tuple)
    if len(cat_df):
        st.bar_chart(cat_df.set_index("category")[["points"]])
        st.dataframe(cat_df.round(2), width="stretch")

with tab_map:
    st.subheader(f"Карта: {metric_label} (H3 r{res}, {scheme})")
    h3_df = q_h3(con, res, date_from, date_to, hmin, hmax, cats_tuple, K_ANON)
    if fixed_classes:
        full_df = q_h3(con, res, DATES[0], DATES[-1], 0, 23, tuple(CATS), K_ANON)
        _, fixed_bins = classify(full_df, metric_col, scheme)
    else:
        fixed_bins = None
    if len(h3_df) == 0:
        st.warning("В выбранном срезе нет опубликованных ячеек (k-анонимность или пустой фильтр).")
    else:
        yb, bins = classify(h3_df, metric_col, scheme, fixed_bins)
        palette = DIV5 if scale_type == "div" else SEQ5
        colors = [hex_to_rgb(palette[min(int(b), len(palette) - 1)]) for b in yb]
        h3_df["fill_color"] = colors
        records = h3_df.assign(
            metric_val=h3_df[metric_col].round(3),
            n_points=h3_df["n_points"].astype(int),
            avg_speed=h3_df["avg_speed"].round(2),
            stop_share=h3_df["stop_share"].round(3),
        )[["h3", "metric_val", "n_points", "avg_speed", "stop_share", "fill_color"]].to_dict("records")
        layer_h3 = pdk.Layer(
            "H3HexagonLayer", data=records, get_hexagon="h3", get_fill_color="fill_color",
            get_line_color=[255, 255, 255, 90], line_width_min_pixels=0.5, pickable=True,
            auto_highlight=True, opacity=0.75,
        )
        layers = [layer_h3]

        od_df = q_od(con, hmin, hmax, cats_tuple, od_threshold)
        if len(od_df):
            od_records = od_df.assign(
                source_position=list(zip(od_df["origin_lon"], od_df["origin_lat"])),
                target_position=list(zip(od_df["dest_lon"], od_df["dest_lat"])),
            )[["source_position", "target_position", "trips", "avg_duration_min"]].to_dict("records")
            layers.append(pdk.Layer(
                "ArcLayer", data=od_records, get_source_position="source_position",
                get_target_position="target_position",
                get_source_color=[0, 114, 178, 180], get_target_color=[213, 94, 0, 180],
                get_width="trips", width_scale=2, width_min_pixels=1, pickable=True,
            ))
        view = pdk.ViewState(
            longitude=float(h3_df["h3_lon"].mean()), latitude=float(h3_df["h3_lat"].mean()),
            zoom=10.5, pitch=0,
        )
        deck = pdk.Deck(layers=layers, initial_view_state=view, map_style=None,
                        tooltip={"html": "<b>H3:</b> {h3}<br/><b>{metric_val}</b> {metric_units}"
                                         "<br/>точек: {n_points}<br/>скорость: {avg_speed} м/с"
                                         "<br/>стоянки: {stop_share}"})
        st.pydeck_chart(deck, width="stretch")

        # легенда классов
        legend_items = []
        lower = float(h3_df[metric_col].min())
        for i, b in enumerate(bins[:5]):
            col_hex = palette[min(i, len(palette) - 1)]
            legend_items.append(
                f"<span style='background:{col_hex};padding:2px 8px;border-radius:3px'></span> "
                f"{lower:.2f} – {b:.2f}")
            lower = b
        st.markdown(
            f"**Легенда ({metric_units}, {'расходящаяся' if scale_type == 'div' else 'последовательная'} шкала, "
            f"{scheme}, {len(bins)} классов{' — фиксированные классы' if fixed_classes else ''}):** "
            + " &nbsp; ".join(f"<span style='font-size:12px'>{x}</span>" for x in legend_items),
            unsafe_allow_html=True,
        )
        st.caption(f"Показано ячеек: {len(h3_df)} (k-анонимность применена повторно при фильтрации); "
                   f"OD-потоков с порогом ≥{od_threshold} поездок: {len(od_df)}. "
                   f"Источник: синтетические треки (seed={meta['seed']}), EPSG:4326.")

with tab_details:
    st.subheader("Детали по выбранной ячейке H3 (drill-down)")
    h3_df_d = q_h3(con, res, date_from, date_to, hmin, hmax, cats_tuple, K_ANON)
    if len(h3_df_d) == 0:
        st.info("Нет доступных ячеек для выбранного среза.")
    else:
        cell = st.selectbox("Ячейка H3", h3_df_d["h3"].tolist(), key="selected_cell")
        details = q_cell_details(con, res, cell, date_from, date_to, hmin, hmax, cats_tuple)
        st.write(f"Объектов в выборке: **{len(details)}** (порог k={K_ANON})")
        if len(details) < K_ANON:
            st.error(f"Выборка содержит менее k={K_ANON} объектов: детали и экспорт заблокированы "
                     "(риск деанонимизации).")
        else:
            st.dataframe(details, width="stretch")
            st.bar_chart(details.set_index("point_id")[["speed_mps"]])
            st.caption("Мини-профиль: скорость по точкам трека внутри выбранной ячейки.")
            meta_line = json.dumps({
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "source": "synthetic demo_trajectories", "seed": meta["seed"],
                "filters": {"date_from": date_from, "date_to": date_to, "hmin": hmin, "hmax": hmax,
                            "categories": list(cats_tuple), "res": res, "k_anon": K_ANON},
            }, ensure_ascii=False)

            csv_buf = "# " + meta_line + "\n" + h3_df_d.to_csv(index=False)
            st.download_button("Экспорт агрегата (CSV)", data=csv_buf.encode("utf-8"),
                               file_name="h3_aggregate.csv", mime="text/csv")

            feats = []
            for row in h3_df_d.itertuples(index=False):
                boundary = h3.cell_to_boundary(row.h3)
                ring = [[float(lon), float(lat)] for lat, lon in boundary]
                ring.append(ring[0])
                feats.append({
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                    "properties": {"h3": row.h3, "n_points": int(row.n_points),
                                   "avg_speed": float(row.avg_speed),
                                   "stop_share": float(row.stop_share),
                                   "meta": meta_line},
                })
            gj = {"type": "FeatureCollection", "metadata": json.loads(meta_line), "features": feats}
            st.download_button("Экспорт территории (GeoJSON, только опубликованные ячейки)",
                               data=json.dumps(gj, ensure_ascii=False).encode("utf-8"),
                               file_name="cells_published.geojson", mime="application/geo+json")

            table = pa.Table.from_pandas(details, preserve_index=False)
            existing_meta = dict(table.schema.metadata or {})
            existing_meta[b"meta"] = meta_line.encode("utf-8")
            sink = io.BytesIO()
            pq.write_table(table.replace_schema_metadata(existing_meta), sink)
            st.download_button("Экспорт деталей (Parquet с метаданными)",
                               data=sink.getvalue(), file_name="cell_details.parquet",
                               mime="application/octet-stream")

with tab_perf:
    st.subheader("Производительность: предагрегаты против «на лету»")
    st.write("Нажмите кнопку — выполняется по 5 повторов каждого запроса (медиана).")
    where_sql, where_params = _filters(date_from, date_to, hmin, hmax, cats_tuple)
    res_col = RES_COL[res]
    sql_pre = (f"SELECT h3, sum(n_points) AS n_points FROM agg_h3 WHERE res = ? AND {where_sql} "
               f"GROUP BY h3 HAVING sum(n_points) >= ?")
    params_pre = [res, *where_params, K_ANON]
    sql_live = (f"SELECT {res_col} AS h3, count(*) AS n_points FROM facts WHERE {where_sql} "
                f"GROUP BY {res_col} HAVING count(*) >= ?")
    params_live = [*where_params, K_ANON]

    def _measure(sql, params, repeats=5):
        times, rows = [], 0
        for _ in range(repeats):
            cur = con.cursor()
            t0 = time.perf_counter()
            df = cur.execute(sql, params).df()
            times.append((time.perf_counter() - t0) * 1000)
            cur.close()
            rows = len(df)
        return float(np.median(times)), rows

    if st.button("Замерить предагрегацию и запрос «на лету»"):
        t_pre, rows_pre = _measure(sql_pre, params_pre)
        t_live, rows_live = _measure(sql_live, params_live)
        speedup = t_live / max(t_pre, 1e-6)
        perf_df = pd.DataFrame([
            {"запрос": f"агрегат H3 r{res} по agg_h3 (предагрегат)", "медиана_мс": round(t_pre, 2), "строк": rows_pre},
            {"запрос": f"агрегат H3 r{res} «на лету» по facts", "медиана_мс": round(t_live, 2), "строк": rows_live},
        ])
        st.dataframe(perf_df, width="stretch")
        st.success(f"Ускорение предагрегата: ×{speedup:.2f} "
                   f"(фактов в витрине: {meta['n_facts']}, ячеек на карте: {rows_pre})")
    st.markdown("**Журнал запросов текущей сессии**")
    log_df = pd.DataFrame(st.session_state.get("query_log", []))
    if len(log_df):
        st.dataframe(log_df.tail(50), width="stretch")
    else:
        st.info("Запросов ещё не было.")
    st.caption("Соединение DuckDB кэшируется через @st.cache_resource, результаты запросов — "
               "через @st.cache_data(ttl=300); повторный фильтр берётся из кэша.")
