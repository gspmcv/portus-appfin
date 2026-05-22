# MC VALNERA - PORTUS + Nuestro Forecast

App Flask tipo `gspmcv/portus-app`, pero añade en la misma gráfica una predicción propia:

ECMWF IFS Open Data → presión/viento → marea meteorológica → marea astronómica → nivel total → gálibo propio.

## Render

Subir a GitHub y conectar en Render. Render usa:

- `requirements.txt`
- `runtime.txt`
- `apt.txt`
- `render.yaml`

## Endpoints

- `/` interfaz
- `/api/galibo` descarga PORTUS y añade nuestro forecast si puede calcularlo
- `/api/nuestro_forecast?force=1` fuerza recalcular forecast propio
- `/health`

## Nota

El forecast ECMWF necesita `cfgrib` + `eccodes`. Si Render no instala `apt.txt` en tu plan, la app seguirá funcionando con PORTUS y mostrará en logs que no pudo calcular el forecast propio.
