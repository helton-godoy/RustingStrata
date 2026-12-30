"""Opt-in HTTP and CLI tests for the OpenCode profile against a running RustingStrata."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from urllib.request import Request, urlopen
from uuid import uuid4

PROFILE = Path(__file__).resolve().parents[1] / "examples" / "opencode"
CONFIG = json.loads((PROFILE / "opencode.json").read_text(encoding="utf-8"))
BASE_URL = os.getenv("STRATA_E2E_URL", CONFIG["providers"]["rustingstrata"]["settings"]["baseURL"])
PROFILE_MODEL = CONFIG["model"].split("/", 1)[1]
MODEL = os.getenv("STRATA_E2E_MODEL", PROFILE_MODEL)
SYSTEM = {"role": "system", "content": (PROFILE / "opencode-ptbr.md").read_text(encoding="utf-8")}
TOOL = {
    "type": "function",
    "function": {
        "name": "consultar_ambiente",
        "description": "Retorna o estado de um ambiente pelo nome.",
        "parameters": {
            "type": "object",
            "properties": {"ambiente": {"type": "string"}},
            "required": ["ambiente"],
            "additionalProperties": False,
        },
    },
}


class OpenCodeContract(unittest.TestCase):
    def request(self, route, body=None):
        headers = {"Content-Type": "application/json"}
        if key := os.getenv("STRATA_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        return urlopen(Request(f"{BASE_URL.rstrip('/')}/{route}", data, headers), timeout=180)

    def stream(self, messages, *, finish="stop", **options):
        payload = {
            "model": MODEL,
            "stream": True,
            "messages": [SYSTEM, *messages],
            "temperature": 0,
            "reasoning_effort": "off",
            "max_tokens": 256,
            **options,
        }
        with self.request("chat/completions", payload) as response:
            self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            events = []
            done = False
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                self.assertFalse(done, "evento após [DONE]")
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                else:
                    event = json.loads(data)
                    self.assertNotIn("error", event)
                    events.append(event["choices"][0])
        self.assertTrue(done, "stream encerrado sem [DONE]")
        self.assertTrue(events)
        self.assertEqual(events[-1]["finish_reason"], finish)
        return [event["delta"] for event in events]

    def test_streaming_text_in_ptbr(self):
        with self.request("models") as response:
            self.assertIn(MODEL, [model["id"] for model in json.load(response)["data"]])
        expected = "A revisão está concluída."
        deltas = self.stream([{"role": "user", "content": f"Responda apenas com esta frase: {expected}"}])
        chunks = [delta["content"] for delta in deltas if delta.get("content")]
        self.assertGreater(len(chunks), 1)
        self.assertEqual("".join(chunks).strip(), expected)

    def test_tool_call_and_result_round_trip(self):
        user = {
            "role": "user",
            "content": "Consulte o ambiente 'homologação' com consultar_ambiente. "
                       "Depois responda apenas com o valor de código retornado pela ferramenta.",
        }
        deltas = self.stream(
            [user],
            finish="tool_calls",
            tools=[TOOL],
            tool_choice={"type": "function", "function": {"name": TOOL["function"]["name"]}},
        )
        call_id = ""
        name = ""
        arguments = ""
        for delta in deltas:
            self.assertNotIn("<tool_call>", delta.get("content") or "")
            for call in delta.get("tool_calls", []):
                self.assertEqual(call["index"], 0)
                if call.get("id"):
                    self.assertIn(call_id, ("", call["id"]))
                    call_id = call["id"]
                function = call.get("function", {})
                name += function.get("name", "")
                arguments += function.get("arguments", "")
        self.assertTrue(call_id)
        self.assertEqual(name, TOOL["function"]["name"])
        self.assertEqual(json.loads(arguments), {"ambiente": "homologação"})

        code = f"validação-{uuid4().hex[:8]}"
        assistant = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }],
        }
        tool_result = {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"código": code})}
        deltas = self.stream([user, assistant, tool_result], tools=[TOOL], tool_choice="none")
        self.assertFalse(any(delta.get("tool_calls") for delta in deltas))
        self.assertIn(code, "".join(delta.get("content") or "" for delta in deltas))

    @unittest.skipUnless(os.getenv("STRATA_E2E_OPENCODE") == "1", "execute com STRATA_E2E_OPENCODE=1")
    def test_opencode_cli_reads_file_and_reports_result(self):
        with self.request("models") as response:
            model = next(model for model in json.load(response)["data"] if model["id"] == MODEL)

        config = json.loads((PROFILE / "opencode.json").read_text(encoding="utf-8"))
        provider = config["providers"]["rustingstrata"]
        if MODEL != PROFILE_MODEL:
            provider["models"][MODEL] = provider["models"].pop(PROFILE_MODEL)
            config["model"] = f"rustingstrata/{MODEL}"
        provider["settings"]["baseURL"] = BASE_URL
        if os.getenv("STRATA_API_KEY"):
            provider["settings"]["apiKey"] = "{env:STRATA_API_KEY}"
        provider["models"][MODEL]["limit"]["context"] = model["meta"]["n_ctx"]

        line = f"Revisão concluída. Código: {uuid4().hex[:8]}."
        with TemporaryDirectory(prefix="strata-opencode-") as directory:
            project = Path(directory)
            (project / "opencode.json").write_text(json.dumps(config), encoding="utf-8")
            (project / "opencode-ptbr.md").write_text(SYSTEM["content"], encoding="utf-8")
            (project / "status.txt").write_text(line + "\n", encoding="utf-8")
            isolated = {
                f"XDG_{name}_HOME": str(project / f".{name.lower()}")
                for name in ("CONFIG", "DATA", "STATE", "CACHE")
            }
            run = subprocess.run(
                [
                    "opencode", "--standalone", "run", "--format", "json",
                    "Use obrigatoriamente a ferramenta read para ler status.txt. "
                    "Em seguida, devolva a linha lida na íntegra.",
                ],
                cwd=project,
                env={**os.environ, **isolated},
                encoding="utf-8",
                capture_output=True,
                timeout=240,
            )
        self.assertEqual(run.returncode, 0, run.stderr)
        events = [json.loads(event) for event in run.stdout.splitlines()]
        self.assertFalse([event for event in events if event["type"] == "error"], run.stdout)
        reads = [event["part"] for event in events if event["type"] == "tool_use"]
        self.assertTrue(
            any(part["tool"] == "read" and part["state"]["status"] == "completed" for part in reads),
            run.stdout,
        )
        reply = "".join(event["part"]["text"] for event in events if event["type"] == "text")
        self.assertIn(line, reply)


if __name__ == "__main__":
    unittest.main()
