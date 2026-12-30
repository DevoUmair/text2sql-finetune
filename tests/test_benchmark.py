import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from text2sql import benchmark


def test_percentile():
    assert benchmark.percentile([4, 1, 3, 2], 50) == 2
    assert benchmark.percentile(range(1, 101), 95) == 95
    assert benchmark.percentile([7], 95) == 7


def test_summary_counts_failures_but_leaves_them_out_of_the_timings():
    row = benchmark.summarize([(0.1, 0.5, 10), None, (0.3, 1.0, 30)], seconds=2, concurrency=2)
    assert (row["requests"], row["failed"]) == (3, 1)
    assert row["requests_per_second"] == 1.0 and row["tokens_per_second"] == 20.0
    assert row["first_token_ms"] == {50: 100, 95: 300}
    assert row["response_ms"] == {50: 500, 95: 1000}


class FakeServer(BaseHTTPRequestHandler):
    """Streams two tokens: one after 50 ms, one after 100 ms."""

    active = peak = 0
    lock = threading.Lock()

    def do_POST(self):
        self.rfile.read(int(self.headers["content-length"]))
        with self.lock:
            FakeServer.active += 1
            FakeServer.peak = max(FakeServer.peak, FakeServer.active)
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for text in ("SELECT", " 1"):
            time.sleep(0.05)
            self.send({"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]})
        with self.lock:
            FakeServer.active -= 1
        usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        self.send({"choices": [], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")

    def send(self, body):
        body |= {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "text2sql"}
        self.wfile.write(f"data: {json.dumps(body)}\n\n".encode())
        self.wfile.flush()

    def log_message(self, *args):
        pass


def test_benchmark_against_a_server(tmp_path, monkeypatch, capsys):
    pytest.importorskip("openai")
    row = {"schema": "CREATE TABLE t (id INT);", "question": "How many?"}
    for name in ("train", "validation", "test"):
        (tmp_path / f"{name}.jsonl").write_text((json.dumps(row) + "\n") * 8)
    monkeypatch.chdir(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        args = ["--name", "fake", "--url", url, "--data", str(tmp_path)]
        benchmark.main([*args, "--requests", "8", "--concurrency", "1", "8"])
    finally:
        server.shutdown()

    one, eight = json.loads((tmp_path / "evals/benchmarks/fake.json").read_text())["levels"]
    assert one["failed"] == eight["failed"] == 0
    assert FakeServer.peak == 8
    assert eight["requests_per_second"] > 2 * one["requests_per_second"]
    assert 40 <= one["first_token_ms"]["50"] < one["response_ms"]["50"]
    assert "fake" in capsys.readouterr().out
