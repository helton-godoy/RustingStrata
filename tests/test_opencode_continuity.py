"""Testes da supervisão. OPENCODE_LIVE_TEST=1 habilita a integração com OpenCode instalado."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/opencode_continuity.py"
spec = importlib.util.spec_from_file_location("continuity", SCRIPT)
continuity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(continuity)


class ClassifierTests(unittest.TestCase):
    def test_compaction_failure_after_idle(self):
        messages = [
            {"type": "idle", "outcome": "failed"},
            {"type": "compaction", "status": "failed", "error": {"message": "erro"}},
            {"type": "user", "id": "msg_a"},
        ]
        self.assertEqual(continuity.classify(messages, "msg_a"), "recover")

    def test_successful_idle_after_failed_compaction(self):
        messages = [{"type": "idle", "outcome": "succeeded"},
                    {"type": "compaction", "status": "failed"},
                    {"type": "idle", "outcome": "succeeded"},
                    {"type": "assistant", "finish": "stop"},
                    {"type": "user", "id": "msg_a"}]
        self.assertEqual(continuity.classify(messages, "msg_a"), "recover")
        messages.insert(0, {"type": "assistant", "finish": "stop"})
        self.assertEqual(continuity.classify(messages, "msg_a"), "pending")

    def test_context_error_and_unrelated_error(self):
        self.assertTrue(continuity.context_error({"message": "prompt is too long: 17000 tokens"}))
        self.assertFalse(continuity.context_error({"message": "authentication failed"}))
        self.assertEqual(continuity.classify([
            {"type": "idle", "outcome": "failed", "error": {"message": "authentication failed"}},
            {"type": "user", "id": "msg_a"},
        ], "msg_a"), "failed")

    def test_truncated_answer_is_resumed(self):
        self.assertEqual(continuity.classify([
            {"type": "idle", "outcome": "succeeded"},
            {"type": "assistant", "finish": "length"},
            {"type": "user", "id": "msg_a"},
        ], "msg_a"), "recover")

    def test_ignores_old_failure_and_pending_prompt(self):
        messages = [{"type": "idle", "outcome": "succeeded"},
                    {"type": "user", "id": "msg_a"},
                    {"type": "compaction", "status": "failed"}]
        self.assertEqual(continuity.classify(messages, "msg_a"), "success")
        self.assertEqual(continuity.classify(messages, "msg_new"), "pending")

    def test_state_is_private_and_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "state.json"
            continuity.save_state(path, {"phase": "create"})
            continuity.save_state(path, {"phase": "monitor"})
            self.assertEqual(json.loads(path.read_text())["phase"], "monitor")
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_retry_after_prompt_delivery_uses_same_id(self):
        class Fake:
            def __init__(self):
                self.ids = []
            def request(self, method, route, body=None):
                if route.endswith("/prompt"):
                    self.ids.append(body["id"])
                    if len(self.ids) == 1:
                        raise RuntimeError("queda após entrega")
                return {}
            def messages(self, sid):
                return [{"type": "idle", "outcome": "succeeded"},
                        {"type": "user", "id": "msg_a"}]
            def active(self, sid):
                return False
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "state.json"
            state = {"phase": "prompt", "session": "ses_a", "prompt_id": "msg_a",
                     "prompt": "Teste", "recoveries": 0}
            continuity.save_state(path, state)
            api = Fake()
            with self.assertRaises(RuntimeError):
                continuity.run(api, path, state, .01, 2)
            state = json.loads(path.read_text())
            continuity.run(api, path, state, .01, 2)
            self.assertEqual(api.ids, ["msg_a", "msg_a"])
            self.assertEqual(json.loads(path.read_text())["phase"], "done")

    def test_transport_recovers_without_new_session(self):
        class Fake:
            attempts = 0
            def messages(self, sid):
                self.attempts += 1
                if self.attempts == 1:
                    raise continuity.Unavailable("offline")
                return [{"type": "idle", "outcome": "succeeded"}]
            def active(self, sid):
                return False
        with tempfile.TemporaryDirectory() as d, patch.object(continuity.time, "sleep"):
            state = {"phase": "monitor", "session": "ses_a", "recoveries": 0}
            continuity.run(Fake(), Path(d) / "state.json", state, .01, 2)
            self.assertEqual(state["phase"], "done")
            self.assertEqual(state["recoveries"], 0)

    def test_stalled_session_is_detected(self):
        class Fake:
            def messages(self, sid):
                return [{"type": "user", "id": "msg_a"}]
            def active(self, sid):
                return False
        with tempfile.TemporaryDirectory() as d:
            state = {"phase": "monitor", "session": "ses_a", "prompt_id": "msg_a", "recoveries": 0}
            with self.assertRaisesRegex(RuntimeError, "Limite de retomadas"):
                continuity.run(Fake(), Path(d) / "state.json", state, .01, 0, stall_seconds=.02)


class Provider(BaseHTTPRequestHandler):
    calls = []
    fail = False
    def log_message(self, *args):
        pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).calls.append(body)
        if type(self).fail:
            data = json.dumps({"error": {"message": "prompt is too long: 17000 tokens > 16384 maximum",
                                         "type": "invalid_request_error"}}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)
            return
        chunk = {"id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 1,
                 "model": "test", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Tarefa concluída."},
                                               "finish_reason": None}]}
        end = {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
        data = ("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\ndata: " + json.dumps(end) +
                "\n\ndata: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(data)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(os.getenv("OPENCODE_LIVE_TEST") == "1" and shutil.which("opencode"),
                     "Requer OPENCODE_LIVE_TEST=1 e OpenCode v2")
class LiveTests(unittest.TestCase):
    def test_real_compaction_failure_and_resume(self):
        Provider.calls = []
        Provider.fail = False
        provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
        thread = threading.Thread(target=provider.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(provider.server_close)
        self.addCleanup(provider.shutdown)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "project"
            project.mkdir()
            config = {
                "model": "local/test",
                "providers": {"local": {"name": "Teste", "package": "@opencode/ai/providers/openai-compatible",
                    "settings": {"baseURL": f"http://127.0.0.1:{provider.server_port}/v1"},
                    "models": {"test": {"name": "Teste", "limit": {"context": 16384, "output": 3072},
                                        "capabilities": {"tools": True}}}}},
                "compaction": {"auto": False, "background": False, "buffer": 6000, "keep": {"tokens": 1500}},
            }
            (project / "opencode.json").write_text(json.dumps(config))
            env = os.environ.copy()
            for key, sub in (("XDG_CONFIG_HOME", "config"), ("XDG_DATA_HOME", "data"),
                             ("XDG_STATE_HOME", "state"), ("XDG_CACHE_HOME", "cache")):
                env[key] = str(root / sub)
            env["OPENCODE_SERVER_PASSWORD"] = "test-local-only"
            env["OPENCODE_SERVER_USERNAME"] = "opencode"
            port = free_port()
            log = (root / "server.log").open("w+")
            proc = subprocess.Popen(["opencode", "serve", "--hostname", "127.0.0.1", "--port", str(port)],
                                    cwd=project, env=env, stdout=log, stderr=subprocess.STDOUT)
            api = continuity.Api(f"http://127.0.0.1:{port}", "opencode", "test-local-only")
            try:
                for _ in range(100):
                    try:
                        api.request("GET", "/api/session/active")
                        break
                    except RuntimeError:
                        if proc.poll() is not None:
                            self.fail("OpenCode encerrou antes de iniciar")
                        time.sleep(.1)
                else:
                    self.fail("OpenCode não ficou disponível")
                sid = continuity.new_id("ses")
                api.request("POST", "/api/session", {"id": sid, "location": {"directory": str(project)}})
                api.request("POST", f"/api/session/{sid}/prompt",
                            {"id": continuity.new_id("msg_"), "text": "Implemente um teste."})
                for _ in range(300):
                    messages = api.messages(sid)
                    if any(m.get("type") == "idle" for m in messages):
                        break
                    time.sleep(.1)
                else:
                    self.fail("A sessão inicial não terminou")
                self.assertEqual(messages[0].get("outcome"), "succeeded", repr(messages)[:2500])
                Provider.fail = True
                api.request("POST", f"/api/session/{sid}/compact", {})
                for _ in range(300):
                    messages = api.messages(sid)
                    if any(m.get("type") == "compaction" and m.get("status") == "failed" for m in messages):
                        break
                    time.sleep(.1)
                else:
                    self.fail(f"Compactação não falhou como esperado: {messages!r}")
                Provider.fail = False
                state = root / "continuity.json"
                result = subprocess.run([sys.executable, str(SCRIPT), "--url", api.url, "--directory", str(project),
                                         "--session", sid, "--state", str(state), "--poll", ".1", "--timeout", "35"],
                                        env=env, capture_output=True, text=True, timeout=45)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                saved = json.loads(state.read_text())
                self.assertEqual(saved["phase"], "done")
                self.assertEqual(saved["recoveries"], 1, repr(api.messages(sid))[:4500])
                self.assertNotEqual(saved["session"], sid)
                self.assertTrue(any("Sessão anterior" in json.dumps(c, ensure_ascii=False)
                                    for c in Provider.calls))
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                log.close()


if __name__ == "__main__":
    unittest.main()
