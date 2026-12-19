import contextlib
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


HARNESS = Path(__file__).resolve().parents[1] / "bench/gtx1650/data/opt-qwen4-max/bench_harness.py"
spec = importlib.util.spec_from_file_location("decode_harness", HARNESS)
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


class DecodeGateTests(unittest.TestCase):
    def test_rejects_regression_in_one_prompt_length(self):
        args = SimpleNamespace(control="control", candidate="candidate", suites="default", tag="test",
                               n=2, warmup=False, shared_profile=False, max_decode_regression_pct=5)

        def run(config, *unused, **kwargs):
            return {"rate": 28 if config == "candidate" else 30}

        def metrics(record, suite):
            return {"pp512_dec": 32, "pp2048_dec": record["rate"]}

        with patch.object(harness, "load_config", side_effect=lambda path: {"name": str(path)}), \
             patch.object(harness, "run_one", side_effect=lambda cfg, *a, **kw: run(cfg["name"])), \
             patch.object(harness, "extract_metrics", side_effect=metrics), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(SystemExit, "pp2048_dec"):
                harness.cmd_ab(args)
            args.max_decode_regression_pct = 10
            harness.cmd_ab(args)

    def test_rejects_watchdog_stopped_run(self):
        record = {"result": {}, "exit_code": 0, "env_changed": False, "oom_guard": True, "tag": "test"}
        with self.assertRaises(RuntimeError):
            harness.extract_metrics(record, "default")


if __name__ == "__main__":
    unittest.main()
