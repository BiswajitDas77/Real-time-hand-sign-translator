def test_health_reports_class_count(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok"
    assert body["classes"] == 2


def test_buffer_round_trip(client):
    client.post("/buffer", json={"action": "append", "letter": "A"})
    assert client.get("/buffer").get_json()["current_word"] == "A"
