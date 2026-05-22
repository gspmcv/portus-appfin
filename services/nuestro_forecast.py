from __future__ import annotations

import os
import time
import logging
from pathlib import Path
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

PUNTO_LAT = float(os.getenv("FORECAST_LAT", "39.55"))
PUNTO_LON = float(os.getenv("FORECAST_LON", "2.63"))
HORIZONTE_H = int(os.getenv("FORECAST_HORIZONTE_H", "120"))
PASO_H = int(os.getenv("FORECAST_PASO_H", "3"))
CACHE_TTL_SECONDS = int(os.getenv("FORECAST_CACHE_TTL_SECONDS", "21600"))

K_IB = float(os.getenv("FORECAST_K_IB", "0.93"))
ALPHA = float(os.getenv("FORECAST_ALPHA", "0.90"))
A_U = float(os.getenv("FORECAST_A_U", "0"))
A_V = float(os.getenv("FORECAST_A_V", "3.5e-4"))

BASE_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = BASE_DIR / "data" / "cache"
RAW_DIR = BASE_DIR / "data" / "raw"
GRIB_DIR = CACHE_DIR / "grib"
FORECAST_CSV = CACHE_DIR / "nuestro_forecast.csv"
ASTRO_CSV = RAW_DIR / "astro_CAMINO_A_2026_2050_CeroREDMAR.csv"

for d in (CACHE_DIR, GRIB_DIR):
    d.mkdir(parents=True, exist_ok=True)


def _fresh(path: Path, ttl: int = CACHE_TTL_SECONDS) -> bool:
    return path.exists() and (time.time() - path.stat().st_mtime) < ttl and path.stat().st_size > 50


def _load_astro() -> pd.DataFrame:
    raw = pd.read_csv(ASTRO_CSV)
    col_time = raw.columns[0]
    col_val = raw.columns[1]
    return pd.DataFrame({
        "time": pd.to_datetime(raw[col_time], format="%d-%b-%Y %H:%M:%S", errors="coerce"),
        "astro_m": pd.to_numeric(raw[col_val], errors="coerce"),
    }).dropna().sort_values("time")


def _compute_meteo_from_forcing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values("time").reset_index(drop=True)
    p_ref = df["msl_hPa"].mean()
    df["eta_IB"] = -0.00995 * K_IB * (df["msl_hPa"] - p_ref)
    df["eta_wind"] = A_U * df["u10"].to_numpy() * np.abs(df["u10"].to_numpy()) + A_V * df["v10"].to_numpy() * np.abs(df["v10"].to_numpy())
    df["eta_inst"] = df["eta_IB"] + df["eta_wind"]
    eta = np.zeros(len(df))
    if len(df):
        eta[0] = df["eta_inst"].iloc[0]
        for i in range(1, len(df)):
            eta[i] = ALPHA * eta[i - 1] + (1 - ALPHA) * df["eta_inst"].iloc[i]
    df["meteo_m"] = eta
    return df


def _download_ecmwf_forcing() -> pd.DataFrame:
    from ecmwf.opendata import Client
    import xarray as xr

    mirrors = ["aws", "azure", "ecmwf"]
    latest_run = None
    for mirror in mirrors:
        try:
            client = Client(source=mirror)
            latest_run = client.latest(stream="oper", type="fc", param=["msl", "10u", "10v"], step=0)
            source = mirror
            break
        except Exception as e:
            log.warning("No latest ECMWF en %s: %s", mirror, e)
    if latest_run is None:
        raise RuntimeError("No se pudo detectar el último run ECMWF")

    fecha_run = latest_run.strftime("%Y%m%d")
    hora_run = latest_run.strftime("%H%M")
    run_dir = GRIB_DIR / f"run_{fecha_run}_{hora_run}"
    run_dir.mkdir(parents=True, exist_ok=True)

    def retrieve(step: int) -> Path | None:
        target = run_dir / f"fc_step{step:03d}.grib2"
        if target.exists() and target.stat().st_size > 100_000:
            return target
        for mirror in mirrors:
            try:
                Client(source=mirror).retrieve(
                    date=int(fecha_run), time=int(hora_run), step=step,
                    stream="oper", type="fc", param=["msl", "10u", "10v"], target=str(target)
                )
                if target.exists() and target.stat().st_size > 100_000:
                    return target
            except Exception as e:
                msg = str(e).lower()
                if "404" in msg or "not found" in msg or "nosuchkey" in msg:
                    continue
                log.warning("Fallo ECMWF step %s mirror %s: %s", step, mirror, e)
        return None

    archivos = []
    for step in range(0, HORIZONTE_H + 1, PASO_H):
        f = retrieve(step)
        if f is not None:
            archivos.append(f)

    if not archivos:
        raise RuntimeError("ECMWF no devolvió ningún GRIB válido")

    registros = []
    lon_ecmwf = PUNTO_LON % 360
    for f in archivos:
        try:
            ds = xr.open_dataset(f, engine="cfgrib", backend_kwargs={"indexpath": ""})
            p = ds.sel(latitude=PUNTO_LAT, longitude=lon_ecmwf, method="nearest")
            registros.append({
                "time": pd.Timestamp(p.valid_time.values).tz_localize(None),
                "msl_hPa": float(p.msl.values) / 100.0,
                "u10": float(p.u10.values),
                "v10": float(p.v10.values),
            })
            ds.close()
        except Exception as e:
            log.warning("No pude leer %s: %s", f.name, e)

    if not registros:
        raise RuntimeError("No se pudo extraer punto ECMWF")
    return pd.DataFrame(registros).drop_duplicates("time").sort_values("time")


def build_forecast(force: bool = False) -> pd.DataFrame:
    if not force and _fresh(FORECAST_CSV):
        return pd.read_csv(FORECAST_CSV, parse_dates=["time"])

    forcing = _download_ecmwf_forcing()
    meteo = _compute_meteo_from_forcing(forcing)
    astro = _load_astro()

    df = meteo[["time", "msl_hPa", "u10", "v10", "eta_IB", "eta_wind", "eta_inst", "meteo_m"]].copy()
    # Unimos por hora exacta. El CSV astronómico es horario; ECMWF va cada 3h.
    df["time"] = pd.to_datetime(df["time"]).dt.floor("h")
    astro["time"] = pd.to_datetime(astro["time"]).dt.floor("h")
    # Mantener SOLO los timestamps en los que coinciden ECMWF y la memoria astronómica.
    # Si no coincide ninguno, no lo tratamos como error: la web pintará huecos/nulls.
    df = df.merge(astro, on="time", how="inner")
    if df.empty:
        log.warning("No hay puntos coincidentes entre ECMWF y marea astronómica; se devuelve forecast vacío")
        empty_cols = list(df.columns) + ["nivel_total_m", "residuo_m"]
        empty = pd.DataFrame(columns=empty_cols)
                return empty

    df["nivel_total_m"] = df["meteo_m"] + df["astro_m"]
    df["residuo_m"] = df["meteo_m"]
    df.to_csv(FORECAST_CSV, index=False)
    return df


def forecast_records(force: bool = False) -> list[dict]:
    df = build_forecast(force=force)
    out = []
    for _, r in df.iterrows():
        t = pd.Timestamp(r["time"]).to_pydatetime()
        out.append({
            "datetime": t.isoformat(),
            "label": t.strftime("%d/%m/%Y %H:%M"),
            "nuestro_nivel_total": float(r["nivel_total_m"]),
            "nuestro_astro": float(r["astro_m"]),
            "nuestro_residual": float(r["residuo_m"]),
            "nuestro_meteo": float(r["meteo_m"]),
        })
    return out
