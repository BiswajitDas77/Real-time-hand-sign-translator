def test_health_reports_class_count(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok"
    assert body["classes"] == 2


def test_buffer_round_trip(client):
    client.post("/buffer", json={"action": "append", "letter": "A"})
    assert client.get("/buffer").get_json()["current_word"] == "A"


def test_predict_rejects_missing_and_bad_images(client):
    assert client.post("/predict", json={}).status_code == 400
    assert client.post("/predict", json={"image": "abc"}).status_code == 400
