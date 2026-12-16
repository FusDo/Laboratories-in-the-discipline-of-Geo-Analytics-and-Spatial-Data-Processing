"""Генерация витрины данных для дашборда ЛР8 (вариант 4: городская мобильность, треки).

Запуск (в контейнере jupyter):
    python labs/dashboard/data_prep.py --h3-res 8 --k-anon 5 --seed 204

Создаёт в каталоге витрины (по умолчанию /home/jovyan/work/data/mart):
    facts.parquet        — факты (точки треков) с H3-ключами r7/r8/r9 и bbox covering
    agg_h3.parquet       — предагрегаты H3 (r7/r8/r9) × дата × час × категория (k-анонимность)
    agg_od.parquet       — OD-потоки (H3 r6 × час × категория) по стоянкам треков
    agg_district.parquet — агрегаты по районам
    mart.duckdb          — представления (VIEW) над Parquet
    meta.json            — метаданные, статистика подавления k-анонимности
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import geopandas as gpd
import h3
import numpy as np
import pandas as pd

UTILS = Path("/home/jovyan/work/labs/notebooks")
if not UTILS.exists():
    UTILS = Path(__file__).resolve().parents[1] / "notebooks"
sys.path.insert(0, str(UTILS))

from geolab_utils import demo_polygons, demo_trajectories  # noqa: E402


def build_facts(seed: int, n_tracks: int, n_points: int):
    traj = demo_trajectories(n_tracks=n_tracks, n_points=n_points, seed=seed)
    traj = traj.sort_values(["track_id", "point_id"]).reset_index(drop=True)
    rng = np.random.default_rng(seed + 1)
    tid = traj["track_id"].to_numpy()
    day_off = rng.integers(0, 7, size=n_tracks)[tid]
    hour_off = rng.integers(0, 24, size=n_tracks)[tid]
    cats = np.array(["commute", "delivery", "service"], dtype=object)
    track_cat = rng.choice(cats, size=n_tracks, p=[0.55, 0.25, 0.20])
    ts = traj["timestamp"] + pd.to_timedelta(day_off, unit="D") + pd.to_timedelta(hour_off, unit="h")
    traj["timestamp"] = ts
    traj["date"] = ts.dt.strftime("%Y-%m-%d")
    traj["month"] = ts.dt.strftime("%Y-%m")
    traj["hour"] = ts.dt.hour.astype(int)
    traj["category"] = track_cat[tid]

    traj_m = traj.to_crs(32640).sort_values(["track_id", "point_id"])
    x = traj_m.geometry.x.to_numpy()
    y = traj_m.geometry.y.to_numpy()
    d = np.hypot(np.diff(x, prepend=x[0]), np.diff(y, prepend=y[0]))
    d[traj_m["point_id"].to_numpy() == 0] = 0.0
    speed = d / 15.0
    traj = traj.sort_values(["track_id", "point_id"]).reset_index(drop=True)
    lat = traj.geometry.y.to_numpy()
    lon = traj.geometry.x.to_numpy()
    for res in (7, 8, 9):
        traj[f"h3_r{res}"] = [h3.latlng_to_cell(float(la), float(lo), res) for la, lo in zip(lat, lon)]
    traj["lon"] = lon
    traj["lat"] = lat
    traj["speed_mps"] = np.round(speed, 2)
    traj["fact_id"] = np.arange(len(traj), dtype="int64")
    cols = ["fact_id", "track_id", "point_id", "timestamp", "date", "month", "hour", "category",
            "h3_r7", "h3_r8", "h3_r9", "lon", "lat", "speed_mps", "is_stop", "geometry"]
    facts = gpd.GeoDataFrame(traj[cols], geometry="geometry", crs="EPSG:4326")
    return facts


def build_agg_h3(facts: pd.DataFrame, k_anon: int):
    frames = []
    suppression = {}
    for res in (7, 8, 9):
        col = f"h3_r{res}"
        grp = facts.groupby([col, "month", "category"], as_index=False).agg(
            n_points=("fact_id", "size"), n_trips=("track_id", "nunique"))
        grp["allowed"] = grp["n_points"] >= k_anon
        allowed_keys = grp.loc[grp["allowed"], [col, "month", "category"]]
        sub = facts.merge(allowed_keys, on=[col, "month", "category"], how="inner")
        agg = sub.groupby([col, "month", "category", "date", "hour"], as_index=False).agg(
            n_points=("fact_id", "size"), n_trips=("track_id", "nunique"),
            avg_speed=("speed_mps", "mean"), stop_share=("is_stop", "mean"),
            stop_points=("is_stop", "sum"))
        agg.insert(0, "res", res)
        agg = agg.rename(columns={col: "h3"})
        latlon = {c: h3.cell_to_latlng(c) for c in agg["h3"].unique()}
        agg["h3_lat"] = agg["h3"].map(lambda c: latlon[c][0])
        agg["h3_lon"] = agg["h3"].map(lambda c: latlon[c][1])
        frames.append(agg)
        n_groups = len(grp)
        sup = grp[~grp["allowed"]]
        total_cells = facts[col].nunique()
        sup_full_cells = sup[col].nunique()
        suppression[str(res)] = {
            "res": res, "cells": int(total_cells), "groups": int(n_groups),
            "suppressed_groups": int(len(sup)),
            "suppressed_group_share": round(float(len(sup) / max(n_groups, 1)), 4),
            "points_total": int(grp["n_points"].sum()),
            "points_suppressed": int(sup["n_points"].sum()),
            "points_suppressed_share": round(float(sup["n_points"].sum() / max(grp["n_points"].sum(), 1)), 4),
            "cells_fully_suppressed": int(sup_full_cells),
        }
    return pd.concat(frames, ignore_index=True), suppression


def build_od(facts: gpd.GeoDataFrame) -> pd.DataFrame:
    """OD-потоки по стоянкам треков: H3 r6 × час × категория."""
    rows = []
    f = facts.sort_values(["track_id", "point_id"])
    for tid, grp in f.groupby("track_id"):
        stops = grp[grp["is_stop"].astype(bool)]
        if len(stops) == 0:
            continue
        order = stops["point_id"].to_numpy()
        breaks = np.where(np.diff(order) > 1)[0] + 1
        blocks = np.split(stops, breaks)
        if len(blocks) < 2:
            continue
        meta = []
        for blk in blocks:
            lat0, lon0 = float(blk["lat"].mean()), float(blk["lon"].mean())
            cell = h3.latlng_to_cell(lat0, lon0, 5)
            meta.append({
                "cell": cell, "lat": lat0, "lon": lon0,
                "t_start": blk["timestamp"].min(), "t_end": blk["timestamp"].max(),
                "hour": int(blk["hour"].iloc[0]), "date": str(blk["date"].iloc[0]),
                "category": str(blk["category"].iloc[0]),
            })
        for a, b in zip(meta[:-1], meta[1:]):
            dur = max((b["t_start"] - a["t_end"]).total_seconds() / 60.0, 0.5)
            if a["cell"] == b["cell"]:
                continue
            rows.append({
                "track_id": int(tid), "origin_h3": a["cell"], "dest_h3": b["cell"],
                "origin_lat": a["lat"], "origin_lon": a["lon"],
                "dest_lat": b["lat"], "dest_lon": b["lon"],
                "hour": int(a["hour"]), "date": a["date"], "category": a["category"],
                "duration_min": round(float(dur), 2),
            })
    if not rows:
        return pd.DataFrame(columns=["origin_h3", "dest_h3", "hour", "category", "trips"])
    od = pd.DataFrame(rows)
    agg = od.groupby(["origin_h3", "dest_h3", "hour", "category"], as_index=False).agg(
        trips=("track_id", "size"),
        avg_duration_min=("duration_min", "mean"),
        origin_lat=("origin_lat", "mean"), origin_lon=("origin_lon", "mean"),
        dest_lat=("dest_lat", "mean"), dest_lon=("dest_lon", "mean"))
    agg["avg_duration_min"] = agg["avg_duration_min"].round(2)
    return agg


def build_district(facts: gpd.GeoDataFrame, seed: int) -> pd.DataFrame:
    districts = demo_polygons(12, 12, seed=seed).to_crs(32640)[["id", "population", "geometry"]]
    pts = facts.to_crs(32640)
    joined = gpd.sjoin(pts, districts, how="inner", predicate="within")
    agg = joined.groupby(["id", "month", "category"], as_index=False).agg(
        n_points=("fact_id", "size"), n_trips=("track_id", "nunique"),
        avg_speed=("speed_mps", "mean"), stop_share=("is_stop", "mean"),
        population=("population", "first"))
    return agg.rename(columns={"id": "district_id"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.environ.get("GEOLAB_MART", "/home/jovyan/work/data/mart"))
    ap.add_argument("--seed", type=int, default=204)
    ap.add_argument("--h3-res", type=int, default=8)
    ap.add_argument("--k-anon", type=int, default=5)
    ap.add_argument("--n-tracks", type=int, default=100)
    ap.add_argument("--n-points", type=int, default=150)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[data_prep] seed={args.seed} h3_res={args.h3_res} k_anon={args.k_anon} "
          f"tracks={args.n_tracks} points_per_track={args.n_points}")

    facts = build_facts(args.seed, args.n_tracks, args.n_points)
    facts_path = out / "facts.parquet"
    facts.to_parquet(facts_path, write_covering_bbox=True, index=False)
    facts_plain = facts.drop(columns="geometry")

    agg_h3, suppression = build_agg_h3(facts_plain, args.k_anon)
    agg_h3_path = out / "agg_h3.parquet"
    agg_h3.to_parquet(agg_h3_path, index=False)

    od = build_od(facts)
    od_path = out / "agg_od.parquet"
    od.to_parquet(od_path, index=False)

    district = build_district(facts, args.seed)
    district_path = out / "agg_district.parquet"
    district.to_parquet(district_path, index=False)

    # DuckDB-файл с представлениями над относительными именами Parquet
    db_path = out / "mart.duckdb"
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    con.execute(f"SET GLOBAL file_search_path = '{out.as_posix()}'")
    con.execute("CREATE VIEW facts AS SELECT * FROM read_parquet('facts.parquet')")
    con.execute("CREATE VIEW agg_h3 AS SELECT * FROM read_parquet('agg_h3.parquet')")
    con.execute("CREATE VIEW agg_od AS SELECT * FROM read_parquet('agg_od.parquet')")
    con.execute("CREATE VIEW agg_district AS SELECT * FROM read_parquet('agg_district.parquet')")
    con.close()

    res_key = str(args.h3_res)
    sup = suppression[res_key]
    published_points = int(agg_h3.loc[agg_h3["res"] == args.h3_res, "n_points"].sum())
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": args.seed,
        "h3_res_default": args.h3_res,
        "k_anon": args.k_anon,
        "n_facts": int(len(facts)),
        "n_tracks": int(facts["track_id"].nunique()),
        "n_od_flows": int(len(od)),
        "od_max_trips": int(od["trips"].max()) if len(od) else 1,
        "categories": sorted(facts["category"].unique().tolist()),
        "dates": sorted(facts["date"].unique().tolist()),
        "suppression": suppression,
        "files": {p.name: round(p.stat().st_size / 1e6, 3) for p in
                  (facts_path, agg_h3_path, od_path, district_path, db_path)},
        "convergence": {
            "res": args.h3_res,
            "facts_points": int(len(facts)),
            "published_points": published_points,
            "lost_share": round(1.0 - published_points / len(facts), 4),
            "matches_suppression_share": abs(
                (1.0 - published_points / len(facts)) - sup["points_suppressed_share"]) < 1e-3,
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[data_prep] facts={len(facts)} строк, {meta['files']['facts.parquet']} МБ")
    print(f"[data_prep] agg_h3={len(agg_h3)} строк, {meta['files']['agg_h3.parquet']} МБ")
    print(f"[data_prep] agg_od={len(od)} строк (max trips={meta['od_max_trips']}), "
          f"agg_district={len(district)} строк")
    for res, st in suppression.items():
        print(f"[data_prep] k-анон r{res}: групп {st['groups']}, подавлено "
              f"{100 * st['suppressed_group_share']:.1f}% групп, потеряно "
              f"{100 * st['points_suppressed_share']:.1f}% точек, ячеек подавлено полностью {st['cells_fully_suppressed']}")
    print(f"[data_prep] сходимость r{args.h3_res}: факты {len(facts)} → опубликовано "
          f"{published_points} (потеря {100 * meta['convergence']['lost_share']:.1f}%, "
          f"совпадает с подавлением: {meta['convergence']['matches_suppression_share']})")
    print(f"[data_prep] готово за {time.perf_counter() - t0:.1f} с; витрина: {out}")


if __name__ == "__main__":
    main()
