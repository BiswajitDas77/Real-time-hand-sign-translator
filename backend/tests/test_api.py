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


def test_non_object_body_is_handled(client):
    assert client.post("/buffer", json=[1, 2]).status_code == 200
    assert client.post("/predict", data="not json").status_code == 400


def test_speak_rejects_blank_text(client):
    assert client.post("/speak", json={"text": "   "}).status_code == 400
