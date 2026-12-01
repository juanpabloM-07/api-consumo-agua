"""API de predicción de consumo de agua según el número de habitantes.

Usa el mismo modelo del taller (LinearRegression de scikit-learn),
expuesto como API REST con FastAPI.

Ejecutar:  uvicorn main:app --reload
Docs:      http://127.0.0.1:8000/docs
"""

from threading import Lock

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

app = FastAPI(
    title="API Consumo de Agua",
    description="Predice el consumo mensual de agua de una vivienda según sus habitantes.",
    version="1.0.0",
)

# ---------- Datos originales del taller ----------
DATOS_INICIALES = {
    "habitantes": [1, 2, 3, 4, 5, 6, 7, 8],
    "consumo": [5, 9, 13, 16, 21, 24, 29, 32],
}

# Estado del modelo (protegido con lock para reentrenar de forma segura)
_lock = Lock()
_estado: dict = {}


def entrenar(datos: dict) -> None:
    """Entrena el modelo y guarda modelo, datos y métricas en _estado."""
    df = pd.DataFrame(datos)
    x = df[["habitantes"]]
    y = df["consumo"]

    modelo = LinearRegression()
    modelo.fit(x, y)

    y_predicho = modelo.predict(x)
    _estado.update(
        modelo=modelo,
        datos=df,
        pendiente=float(modelo.coef_[0]),
        intercepto=float(modelo.intercept_),
        r2=float(modelo.score(x, y)),
        mae=float(mean_absolute_error(y, y_predicho)),
    )


entrenar(DATOS_INICIALES)


# ---------- Esquemas ----------
class EntradaPrediccion(BaseModel):
    habitantes: int = Field(..., ge=1, le=100, description="Número de habitantes (1 a 100)")


class SalidaPrediccion(BaseModel):
    habitantes: int
    consumo_predicho: float


class DatosEntrenamiento(BaseModel):
    habitantes: list[int] = Field(..., min_length=3)
    consumo: list[float] = Field(..., min_length=3)


# ---------- Endpoints ----------
@app.get("/", include_in_schema=False)
def inicio():
    """La raíz redirige a Swagger."""
    return RedirectResponse(url="/docs")


@app.get("/salud")
def salud():
    """Health check para Render."""
    return {"estado": "ok"}


@app.get("/modelo")
def info_modelo():
    """Pendiente, intercepto y métricas del modelo (igual que en el taller)."""
    return {
        "pendiente": _estado["pendiente"],
        "intercepto": _estado["intercepto"],
        "r2": _estado["r2"],
        "error_absoluto_medio": _estado["mae"],
        "n_datos": len(_estado["datos"]),
    }


@app.get("/datos")
def ver_datos():
    return _estado["datos"].to_dict(orient="list")


@app.post("/predecir", response_model=SalidaPrediccion)
def predecir(entrada: EntradaPrediccion):
    nuevo = pd.DataFrame({"habitantes": [entrada.habitantes]})
    with _lock:
        prediccion = float(_estado["modelo"].predict(nuevo)[0])
    return SalidaPrediccion(
        habitantes=entrada.habitantes,
        consumo_predicho=round(prediccion, 2),
    )


@app.get("/predecir/{habitantes}", response_model=SalidaPrediccion)
def predecir_get(habitantes: int):
    """Atajo por URL: /predecir/10"""
    if not 1 <= habitantes <= 100:
        raise HTTPException(status_code=422, detail="habitantes debe estar entre 1 y 100")
    return predecir(EntradaPrediccion(habitantes=habitantes))


@app.post("/entrenar")
def reentrenar(datos: DatosEntrenamiento):
    """Reentrena el modelo con datos nuevos (reemplaza los actuales)."""
    if len(datos.habitantes) != len(datos.consumo):
        raise HTTPException(status_code=422, detail="Las listas deben tener la misma longitud")
    if len(set(datos.habitantes)) < 2:
        raise HTTPException(status_code=422, detail="Se necesitan al menos 2 valores distintos de habitantes")
    with _lock:
        entrenar(datos.model_dump())
    return {"mensaje": "Modelo reentrenado", **info_modelo()}


@app.post("/reiniciar")
def reiniciar():
    """Vuelve a los datos originales del taller."""
    with _lock:
        entrenar(DATOS_INICIALES)
    return {"mensaje": "Modelo reiniciado a los datos del taller", **info_modelo()}
