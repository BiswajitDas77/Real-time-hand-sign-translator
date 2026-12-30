def test_health_reports_class_count(client):
    body = client.get("/health").get_json()
    assert body["status"] == "ok"
    assert body["classes"] == 2
