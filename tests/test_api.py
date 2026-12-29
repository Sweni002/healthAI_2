"""Tests de l'API FastAPI."""
import pytest
from fastapi.testclient import TestClient

from src.app import app


@pytest.fixture(scope="module")
def client(artifacts):
    return TestClient(app)


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_liste_symptomes(client):
    body = client.get("/symptoms").json()
    assert body["count"] == 230 == len(body["symptoms"])


def test_predict_ok(client):
    r = client.post("/predict", json={"symptoms": ["cough", "fever", "Toto"], "top_k": 5})
    assert r.status_code == 200
    body = r.json()
    assert len(body["top_k"]) == 5
    assert body["recognized_symptoms"] == ["cough", "fever"]
    assert body["unknown_symptoms"] == ["Toto"]
    assert body["disclaimer"]


def test_avertissement_peu_de_symptomes(client):
    few = client.post("/predict", json={"symptoms": ["cough"]}).json()
    enough = client.post("/predict", json={
        "symptoms": ["cough", "fever", "headache", "sore throat"]}).json()
    assert few["warning"]
    assert enough["warning"] is None


@pytest.mark.parametrize("payload", [
    {"symptoms": []},
    {"symptoms": ["cough"], "top_k": 0},
    {"symptoms": ["cough"], "top_k": 11},
    {},
])
def test_entrees_invalides(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_aucun_symptome_reconnu(client):
    r = client.post("/predict", json={"symptoms": ["xyz"]})
    assert r.status_code == 422
    assert r.json()["detail"]["unknown_symptoms"] == ["xyz"]


def test_symptomes_vides(client):
    assert client.post("/predict", json={"symptoms": ["  ", ""]}).status_code == 400
