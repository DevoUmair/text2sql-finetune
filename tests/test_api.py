import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from text2sql.api import create_api
from text2sql.backends import BackendError


class FakeBackend:
    models = ["base", "text2sql"]

    def __init__(self, reply="SELECT name FROM customers WHERE city = 'London'"):
        self.reply = reply

    def generate(self, model, schema, question):
        self.seen = (model, schema, question)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def post(backend, **body):
    return TestClient(create_api(backend)).post("/api/query", json={"question": "Who?", **body})


def test_query_returns_rows_from_the_fine_tuned_model():
    backend = FakeBackend()
    body = post(backend).json()
    assert body["model"] == "text2sql"
    assert body["columns"] == ["name"] and body["rows"] == [["Ben"], ["Dina"]]
    assert body["error"] is None and body["verdict"] is None
    assert "CREATE TABLE" in backend.seen[1] and "INSERT" not in backend.seen[1]


@pytest.mark.parametrize(
    "reply, verdict",
    [
        ("SELECT name FROM customers WHERE city = 'London'", "correct"),
        ("SELECT name FROM customers", "wrong_result"),
        ("DROP TABLE customers", "invalid_sql"),
    ],
)
def test_verdict(reply, verdict):
    expected = "SELECT name FROM customers WHERE city = 'London'"
    body = post(FakeBackend(reply), expected_sql=expected).json()
    assert body["verdict"] == verdict
    assert (body["error"] is not None) == (verdict == "invalid_sql")


def test_blob_values_can_be_returned():
    assert post(FakeBackend("SELECT x'ff00'")).json()["rows"] == [["ff00"]]


@pytest.mark.parametrize(
    "body",
    [
        {"question": ""},
        {"model": "missing"},
        {"database": "CREATE TABL oops"},
        {"database": "SELECT 1"},
        {"expected_sql": "SELECT nope FROM customers"},
    ],
)
def test_bad_requests(body):
    assert post(FakeBackend(), **body).status_code == 422


def test_model_failure_is_reported():
    assert post(FakeBackend(BackendError("server down"))).status_code == 502


def test_models_and_health():
    client = TestClient(create_api(FakeBackend()))
    assert client.get("/api/models").json() == ["base", "text2sql"]
    assert client.get("/api/health").json() == {"status": "ok"}
