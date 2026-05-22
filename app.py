from __future__ import annotations

import os
import logging
from datetime import datetime, timedelta

import numpy as np
import requests
from flask import Flask, jsonify, render_template, request

from services.nuestro_forecast import forecast_records

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

app = Flask(__name__)
APP_TITLE = "MCVALNERA - Gálibo operativo Can Barbarà"

PORTUS_WIDGET_URL = (
    "https://portus.puertos.es/PortusData/nivmarChart"
    "?code=18130"
    "&var=SeaLevel,SeaSea,Residual"
    "&station=3851"
    "&verVar=sl"
    "&int=default"
    "&locale=es"
    "&scroll=true"
)
PORTUS_BASE = "https://poem.puertos.es/portus"
PORTUS_CODE = "3851"
PORTUS_SOURCE = "101"
PORTUS_FIELDS = "Datetime,Source,SeaLevel,SeaSea,Residual"
OFFSET_CERO_PUERTO_M = -0.107
LAT = 39.568
LON = 2.630


def fmt_portus(dt: datetime) -> str:
    return dt.strftime("%Y%m%d@%H%M")


def parse_portus_rows(rows):
    parsed = []
    for row in rows:
        if not row or len(row) < 5:
            continue
        try:
            t = datetime.fromtimestamp(float(row[0]))
            sea_level_m = float(row[2]) / 1000.0
            sea_sea_m = float(row[3]) / 1000.0
            residual_m = float(row[4]) / 1000.0
        except Exception:
            continue
        if np.isfinite(sea_level_m):
            parsed.append({
                "datetime_obj": t,
                "sea_level": sea_level_m,
                "sea_sea": sea_sea_m,
                "residual": residual_m,
            })
    return parsed


def portus_get_json(url, params):
    response = requests.get(url, params=params, timeout=25)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, list):
        raise RuntimeError(f"Respuesta PORTUS inesperada: {type(data).__name__}")
    return data


def cargar_datos_portus_real():
    ahora = datetime.now().replace(minute=0, second=0, microsecond=0)
    desde = ahora - timedelta(hours=72)
    common = {"fields": PORTUS_FIELDS, "code": PORTUS_CODE, "sources": PORTUS_SOURCE}
    hindcast_rows = portus_get_json(
        f"{PORTUS_BASE}/Ensemble/hindcast",
        {**common, "from": fmt_portus(desde), "to": fmt_portus(ahora)},
    )
    forecast_rows = portus_get_json(f"{PORTUS_BASE}/Ensemble/forecast", common)
    puntos = {}
    now = datetime.now()
    for item in parse_portus_rows(hindcast_rows):
        item["tipo_tramo"] = "hindcast"
        puntos[item["datetime_obj"]] = item
    for item in parse_portus_rows(forecast_rows):
        item["tipo_tramo"] = "forecast"
        puntos[item["datetime_obj"]] = item
    if not puntos:
        raise RuntimeError("PORTUS no devolvió puntos válidos de nivel del mar.")
    datos = []
    for t in sorted(puntos.keys()):
        p = puntos[t]
        if t <= now and p.get("tipo_tramo") != "forecast":
            tipo = "hindcast"
        elif p.get("tipo_tramo") == "forecast" or t > now:
            tipo = "forecast"
        else:
            tipo = p.get("tipo_tramo", "portus")
        datos.append({
            "datetime": t.isoformat(),
            "label": t.strftime("%d/%m/%Y %H:%M"),
            "short_label": t.strftime("%d/%m %Hh"),
            "sea_level": p["sea_level"],
            "sea_sea": p["sea_sea"],
            "residual": p["residual"],
            "tipo_tramo": tipo,
        })
    return datos


def aplicar_nuestro_forecast(datos, altura: float, referencia: str, force: bool = False):
    logs = []
    try:
        nuestro = forecast_records(force=force)
    except Exception as e:
        logs.append(f"Nuestro forecast no disponible: {e}")
        return logs

    by_hour = {}
    for p in nuestro:
        t = datetime.fromisoformat(p["datetime"]).replace(minute=0, second=0, microsecond=0)
        by_hour[t] = p

    n = 0
    for p in datos:
        t = datetime.fromisoformat(p["datetime"]).replace(minute=0, second=0, microsecond=0)
        nf = by_hour.get(t)
        if not nf:
            continue
        nivel = float(nf["nuestro_nivel_total"])
        if referencia == "cero_puerto":
            nivel += OFFSET_CERO_PUERTO_M
        p["nuestro_nivel_total"] = nivel
        p["nuestro_astro"] = float(nf["nuestro_astro"])
        p["nuestro_residual"] = float(nf["nuestro_residual"])
        p["nuestro_meteo"] = float(nf["nuestro_meteo"])
        p["nuestro_galibo"] = altura - nivel
        n += 1
    logs.append(f"Nuestro forecast calculado y unido a PORTUS: {n} puntos coincidentes.")
    return logs


def calcular_pleas_bajas(datos, horas=72):
    ahora = datetime.now()
    limite = ahora + timedelta(hours=horas)
    futuros = [p for p in datos if ahora <= datetime.fromisoformat(p["datetime"]) <= limite]
    if len(futuros) < 3:
        return []
    grupos = []
    for i, punto in enumerate(futuros):
        valor_visible = round(float(punto["nivel_referencia"]), 2)
        if grupos and grupos[-1]["valor"] == valor_visible:
            grupos[-1]["fin"] = i
            continue
        grupos.append({"valor": valor_visible, "inicio": i, "fin": i})
    eventos = []
    for gi in range(1, len(grupos) - 1):
        anterior = grupos[gi - 1]["valor"]
        actual = grupos[gi]["valor"]
        siguiente = grupos[gi + 1]["valor"]
        if actual > anterior and actual > siguiente:
            tipo = "Pleamar"
        elif actual < anterior and actual < siguiente:
            tipo = "Bajamar"
        else:
            continue
        if eventos and eventos[-1]["tipo"] == tipo:
            continue
        punto = futuros[grupos[gi]["inicio"]]
        t = datetime.fromisoformat(punto["datetime"])
        eventos.append({
            "tipo": tipo,
            "datetime": punto["datetime"],
            "hora": t.strftime("%d/%m %H:%M"),
            "nivel": round(float(punto["nivel_referencia"]), 2),
            "galibo": round(float(punto["galibo"]), 2),
        })
    return eventos[:12]


def cargar_meteo():
    temperatura_agua = None
    hora_agua = None
    try:
        marine_params = {
            "latitude": LAT,
            "longitude": LON,
            "hourly": "sea_surface_temperature",
            "timezone": "Europe/Madrid",
            "forecast_days": 1,
        }
        marine_response = requests.get("https://marine-api.open-meteo.com/v1/marine", params=marine_params, timeout=10)
        marine_response.raise_for_status()
        hourly = marine_response.json().get("hourly", {})
        tiempos = hourly.get("time") or []
        valores = hourly.get("sea_surface_temperature") or []
        if tiempos and valores:
            ahora = datetime.now()
            idx = min(range(len(tiempos)), key=lambda i: abs(datetime.fromisoformat(tiempos[i]) - ahora).total_seconds())
            temperatura_agua = valores[idx]
            hora_agua = tiempos[idx]
    except Exception:
        pass
    presion = None
    hora_presion = None
    weather_params = {"latitude": LAT, "longitude": LON, "current": "pressure_msl,surface_pressure", "timezone": "Europe/Madrid"}
    weather_response = requests.get("https://api.open-meteo.com/v1/forecast", params=weather_params, timeout=10)
    weather_response.raise_for_status()
    current = weather_response.json().get("current", {})
    presion = current.get("pressure_msl") or current.get("surface_pressure")
    hora_presion = current.get("time")
    return {"temperatura": temperatura_agua, "presion": presion, "hora": hora_agua or hora_presion, "fuente": "Open-Meteo Marine / Open-Meteo"}


@app.route("/")
def index():
    return render_template("index.html", title=APP_TITLE, portus_widget_url=PORTUS_WIDGET_URL)


@app.route("/health")
def health():
    return {"ok": True, "time": datetime.now().isoformat()}


@app.route("/api/nuestro_forecast")
def api_nuestro_forecast():
    force = request.args.get("force") == "1"
    records = forecast_records(force=force)
    return jsonify({"ok": True, "puntos": len(records), "datos": records})


@app.route("/api/galibo")
def api_galibo():
    try:
        altura = float(request.args.get("altura", "2.80").replace(",", "."))
        referencia = request.args.get("referencia", "nivel_medio")
        force_forecast = request.args.get("force_forecast") == "1"
        if referencia not in {"nivel_medio", "cero_puerto"}:
            raise ValueError("Referencia inválida")
        if altura <= 0:
            raise ValueError("La altura del puente debe ser mayor que 0.")

        datos = cargar_datos_portus_real()
        for p in datos:
            nivel = p["sea_level"]
            if referencia == "cero_puerto":
                nivel += OFFSET_CERO_PUERTO_M
            p["nivel_referencia"] = nivel
            p["galibo"] = altura - nivel

        logs_forecast = aplicar_nuestro_forecast(datos, altura, referencia, force=force_forecast)

        ahora = datetime.now()
        idx = min(range(len(datos)), key=lambda i: abs(datetime.fromisoformat(datos[i]["datetime"]) - ahora).total_seconds())
        actual = datos[idx]
        galibo_actual = float(actual["galibo"])
        nivel_actual = float(actual["nivel_referencia"])

        try:
            meteo = cargar_meteo()
        except Exception as e:
            meteo = {"temperatura": None, "presion": None, "hora": None, "fuente": "Open-Meteo", "error": str(e)}

        tabla_nivel = []
        for p in datos:
            if datetime.fromisoformat(p["datetime"]) < ahora - timedelta(hours=2):
                continue
            tabla_nivel.append({
                "hora": p["label"],
                "tramo": p.get("tipo_tramo", ""),
                "nivel_mar": round(p["nivel_referencia"], 2),
                "marea_astronomica": round(p["sea_sea"], 2),
                "residual": round(p["residual"], 2),
                "galibo": round(p["galibo"], 2),
                "nuestro_nivel": round(p["nuestro_nivel_total"], 2) if "nuestro_nivel_total" in p else None,
                "nuestro_galibo": round(p["nuestro_galibo"], 2) if "nuestro_galibo" in p else None,
            })
            if len(tabla_nivel) >= 100:
                break

        return jsonify({
            "ok": True,
            "fuente": "PORTUS real API - Palma 3851 + forecast propio ECMWF/astro/meteo",
            "referencia": "Cero del Puerto" if referencia == "cero_puerto" else "Nivel Medio Local",
            "altura": altura,
            "estado": "CÁLCULO ACTUALIZADO",
            "estado_clase": "",
            "mensaje": "Datos reales PORTUS cargados; forecast propio añadido si está disponible.",
            "galibo_actual": round(galibo_actual, 2),
            "nivel_actual": round(nivel_actual, 2),
            "hora_actual": ahora.strftime("%d/%m/%Y %H:%M:%S"),
            "puntos": len(datos),
            "ventana_inicio": datos[0]["label"],
            "ventana_fin": datos[-1]["label"],
            "pleas_bajas": calcular_pleas_bajas(datos),
            "tabla_nivel": tabla_nivel,
            "meteo": meteo,
            "datos": datos,
            "logs": [
                f"Datos reales PORTUS cargados: {len(datos)} puntos.",
                f"Rango temporal: {datos[0]['label']} -> {datos[-1]['label']}",
                f"Referencia={referencia}. Altura puente={altura:.2f} m.",
                *logs_forecast,
            ],
        })
    except Exception as e:
        log.exception("ERROR /api/galibo")
        return jsonify({"ok": False, "error": str(e), "logs": [f"ERROR cargando datos: {e}"]}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
