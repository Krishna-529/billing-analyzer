from fastapi.testclient import TestClient

from app.main import app


client = TestClient(app)


def test_process_text():
    payload = {"text": "Total: INR 1200 | Paid: 1000 | Due: 200"}
    response = client.post("/process", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["currency"] == "INR"
