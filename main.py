
"""API de predicción de consumo de agua según el número de habitantes.

Usamos el modelo de regresión lineal del taller y lo convertimos
en una API para poder hacer predicciones desde internet o desde Swagger.

Ejecutar: uvicorn main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

# Lock permite controlar el acceso al modelo cuando se está usando o actualizando.
from threading import Lock

# Pandas permite organizar los datos en tablas.
import pandas as pd

# FastAPI permite crear la API y HTTPException permite mostrar errores.
from fastapi import FastAPI, HTTPException

# Permite redirigir al usuario a otra dirección.
from fastapi.responses import RedirectResponse

# BaseModel y Field permiten definir y validar los datos que recibimos.
from pydantic import BaseModel, Field

# Importamos el modelo de regresión lineal.
from sklearn.linear_model import LinearRegression

# Permite calcular el error promedio de las predicciones.
from sklearn.metrics import mean_absolute_error


# Creamos la API y definimos su nombre, descripción y versión.
app = FastAPI(
    title="API Consumo de Agua",
    description="Predice el consumo mensual de agua de una vivienda según sus habitantes.",
    version="1.0.0",
)


# ---------- Datos originales del taller ----------

# Datos utilizados inicialmente para entrenar el modelo.
# habitantes representa la cantidad de personas y consumo el consumo de agua.
DATOS_INICIALES = {
    "habitantes": [1, 2, 3, 4, 5, 6, 7, 8],
    "consumo": [5, 9, 13, 16, 21, 24, 29, 32],
}


# ---------- Estado del modelo ----------

# Creamos un bloqueo para evitar problemas al usar o actualizar el modelo al mismo tiempo.
_lock = Lock()

# Diccionario donde guardaremos el modelo, los datos y sus resultados.
_estado: dict = {}


# ---------- Entrenamiento del modelo ----------

# Función que recibe los datos y entrena el modelo de regresión lineal.
def entrenar(datos: dict) -> None:
    """Entrena el modelo y guarda modelo, datos y métricas en _estado."""

    # Convertimos los datos recibidos en una tabla de Pandas.
    df = pd.DataFrame(datos)

    # X contiene la variable que usamos para hacer la predicción.
    x = df[["habitantes"]]

    # Y contiene el consumo de agua que queremos predecir.
    y = df["consumo"]

    # Creamos el modelo de regresión lineal.
    modelo = LinearRegression()

    # Entrenamos el modelo utilizando los datos de habitantes y consumo.
    modelo.fit(x, y)

    # Calculamos las predicciones usando los mismos datos de entrenamiento.
    y_predicho = modelo.predict(x)

    # Guardamos el modelo, los datos y sus métricas en el diccionario.
    _estado.update(
        modelo=modelo,  # Modelo entrenado.
        datos=df,  # Datos utilizados para entrenarlo.
        pendiente=float(modelo.coef_[0]),  # Pendiente de la recta.
        intercepto=float(modelo.intercept_),  # Punto donde la recta inicia en el eje Y.
        r2=float(modelo.score(x, y)),  # Qué tan bien se ajusta el modelo a los datos.
        mae=float(mean_absolute_error(y, y_predicho)),  # Error promedio de las predicciones.
    )


# Entrenamos el modelo automáticamente al iniciar la API con los datos originales.
entrenar(DATOS_INICIALES)


# ---------- Esquemas ----------

# Modelo que valida los datos que se reciben para hacer una predicción.
class EntradaPrediccion(BaseModel):
    # Habitantes debe ser un entero entre 1 y 100.
    habitantes: int = Field(..., ge=1, le=100, description="Número de habitantes (1 a 100)")


# Modelo que define la estructura de la respuesta de una predicción.
class SalidaPrediccion(BaseModel):
    # Cantidad de habitantes que se enviaron.
    habitantes: int

    # Resultado estimado del consumo de agua.
    consumo_predicho: float


# Modelo que valida los datos que se envían para volver a entrenar.
class DatosEntrenamiento(BaseModel):
    # Lista de habitantes, mínimo 3 datos.
    habitantes: list[int] = Field(..., min_length=3)

    # Lista de consumos, mínimo 3 datos.
    consumo: list[float] = Field(..., min_length=3)


# ---------- Endpoints ----------

# Ruta principal de la API.
@app.get("/", include_in_schema=False)
def inicio():
    """La raíz redirige a Swagger."""

    # Al entrar a la raíz, nos envía a la documentación de la API.
    return RedirectResponse(url="/docs")


# Ruta para comprobar que la API está funcionando.
@app.get("/salud")
def salud():

    # Devuelve un mensaje indicando que la API está activa.
    return {"estado": "ok"}


# Ruta para consultar información y resultados del modelo.
@app.get("/modelo")
def info_modelo():
    """Pendiente, intercepto y métricas del modelo (igual que en el taller)."""

    # Retornamos los valores guardados del modelo en formato JSON.
    return {
        "pendiente": _estado["pendiente"],
        "intercepto": _estado["intercepto"],
        "r2": _estado["r2"],
        "error_absoluto_medio": _estado["mae"],
        "n_datos": len(_estado["datos"]),  # Cantidad de registros usados.
    }


# Ruta para consultar los datos con los que se entrenó el modelo.
@app.get("/datos")
def ver_datos():

    # Convertimos la tabla de Pandas en listas para devolverlas como JSON.
    return _estado["datos"].to_dict(orient="list")


# Ruta para realizar una predicción enviando datos por el método POST.
@app.post("/predecir", response_model=SalidaPrediccion)
def predecir(entrada: EntradaPrediccion):

    # Creamos una tabla con el número de habitantes recibido.
    nuevo = pd.DataFrame({"habitantes": [entrada.habitantes]})

    # Bloqueamos temporalmente el acceso mientras usamos el modelo.
    with _lock:

        # El modelo calcula el consumo y convertimos el resultado a número decimal.
        prediccion = float(_estado["modelo"].predict(nuevo)[0])

    # Devolvemos los habitantes y la predicción redondeada a 2 decimales.
    return SalidaPrediccion(
        habitantes=entrada.habitantes,
        consumo_predicho=round(prediccion, 2),
    )


# Ruta alternativa para predecir escribiendo los habitantes directamente en la URL.
@app.get("/predecir/{habitantes}", response_model=SalidaPrediccion)
def predecir_get(habitantes: int):
    """Atajo por URL: /predecir/10"""

    # Verificamos que el número de habitantes esté entre 1 y 100.
    if not 1 <= habitantes <= 100:

        # Si no cumple, devolvemos un error 422.
        raise HTTPException(status_code=422, detail="habitantes debe estar entre 1 y 100")

    # Reutilizamos la función de predicción anterior enviando los habitantes.
    return predecir(EntradaPrediccion(habitantes=habitantes))


# Ruta para entrenar nuevamente el modelo con datos nuevos.
@app.post("/entrenar")
def reentrenar(datos: DatosEntrenamiento):
    """Reentrena el modelo con datos nuevos (reemplaza los actuales)."""

    # Comprobamos que ambas listas tengan la misma cantidad de elementos.
    if len(datos.habitantes) != len(datos.consumo):

        # Si tienen diferente cantidad, devolvemos un error.
        raise HTTPException(status_code=422, detail="Las listas deben tener la misma longitud")

    # Verificamos que haya al menos 2 valores diferentes de habitantes.
    if len(set(datos.habitantes)) < 2:

        # Si todos los habitantes son iguales, no se puede entrenar correctamente.
        raise HTTPException(status_code=422, detail="Se necesitan al menos 2 valores distintos de habitantes")

    # Bloqueamos el modelo mientras se realiza el nuevo entrenamiento.
    with _lock:

        # Entrenamos de nuevo con los datos recibidos.
        entrenar(datos.model_dump())

    # Devolvemos un mensaje y la información actualizada del modelo.
    return {"mensaje": "Modelo reentrenado", **info_modelo()}


# Ruta para volver a entrenar el modelo con los datos originales del taller.
@app.post("/reiniciar")
def reiniciar():

    # Bloqueamos el acceso mientras se restablece el modelo.
    with _lock:

        # Volvemos a entrenar usando los datos originales.
        entrenar(DATOS_INICIALES)

    # Devolvemos el mensaje de reinicio y los resultados del modelo.
    return {"mensaje": "Modelo reiniciado a los datos del taller", **info_modelo()}
