from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_modelo_coincide_con_taller():
    r = client.get("/modelo").json()
    assert round(r["pendiente"], 4) == 3.8929
    assert round(r["intercepto"], 4) == 1.1071
    assert r["r2"] > 0.99


def test_prediccion_10_habitantes():
    r = client.post("/predecir", json={"habitantes": 10})
    assert r.status_code == 200
    assert abs(r.json()["consumo_predicho"] - 40.04) < 0.01


def test_prediccion_get():
    assert client.get("/predecir/10").json()["consumo_predicho"] == 40.04


def test_validacion():
    assert client.post("/predecir", json={"habitantes": 0}).status_code == 422
    assert client.post("/predecir", json={"habitantes": "abc"}).status_code == 422


def test_reentrenar_y_reiniciar():
    r = client.post("/entrenar", json={"habitantes": [1, 2, 3], "consumo": [10, 20, 30]})
    assert r.status_code == 200
    assert client.post("/predecir", json={"habitantes": 4}).json()["consumo_predicho"] == 40.0
    assert client.post("/entrenar", json={"habitantes": [1, 1, 1], "consumo": [1, 2, 3]}).status_code == 422
    client.post("/reiniciar")
    assert client.get("/predecir/10").json()["consumo_predicho"] == 40.04
