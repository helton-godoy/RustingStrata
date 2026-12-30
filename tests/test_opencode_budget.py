"""Verificação HTTP do limite de saída. Requer STRATA_TEST_MODEL e binário compilado."""
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.getenv("STRATA_TEST_MODEL"), "Defina STRATA_TEST_MODEL para testar o servidor")
class BudgetTest(unittest.TestCase):
    def test_reserves_output_and_streams_short_requests(self):
        binary = os.getenv("STRATA_TEST_BINARY", str(ROOT / "target/debug/rustingstrata"))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        with tempfile.TemporaryFile(mode="w+") as log:
            proc = subprocess.Popen([binary, "serve", "--model", os.environ["STRATA_TEST_MODEL"],
                "--addr", f"127.0.0.1:{port}", "--ctx", "1024", "--max-tokens", "1024",
                "--min-output-tokens", "1024", "--threads", "2", "--alias", "budget-test"],
                env={**os.environ, "STRATA_WARMUP": "0"}, stdout=log, stderr=log)
            try:
                for _ in range(600):
                    if proc.poll() is not None:
                        log.seek(0)
                        self.fail(log.read()[-3000:])
                    try:
                        urllib.request.urlopen(url + "/health", timeout=1).close()
                        break
                    except (urllib.error.URLError, TimeoutError):
                        time.sleep(.2)
                else:
                    self.fail("Servidor não iniciou")
                def request(tokens, stream=False):
                    body = json.dumps({"model": "budget-test", "messages": [
                        {"role": "user", "content": "Olá"}], "max_tokens": tokens, "stream": stream}).encode()
                    return urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", body,
                        {"Content-Type": "application/json"}), timeout=180)
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    request(1024)
                self.assertEqual(caught.exception.code, 400)
                error = json.load(caught.exception)["error"]
                self.assertIn("output tokens available", error["message"])
                with request(1, stream=True) as response:
                    self.assertEqual(response.headers.get_content_type(), "text/event-stream")
                    events = [line[5:].strip() for line in response if line.startswith(b"data:")]
                log.seek(0)
                self.assertTrue(events, log.read()[-3000:])
                self.assertEqual(events[-1], b"[DONE]")
                self.assertTrue(any(json.loads(event)["choices"][0].get("finish_reason") in ("length", "stop")
                                    for event in events[:-1] if json.loads(event).get("choices")))
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    unittest.main()
