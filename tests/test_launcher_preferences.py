import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

class LauncherPreferencesTests(unittest.TestCase):
    def test_modes_and_update_preserve_preferences(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            model = base / 'model.gguf'
            model.touch()
            prefs = base / 'preferences.json'
            prefs.write_text(json.dumps({'schema_version': 1, 'env': {'CTX': '8192', 'MODEL': str(model), 'BIN': '/bin/true'}}))
            original = prefs.read_bytes()
            for version in ('before', 'after'):
                checkout = base / version
                for relative in ('tools/run_qwen4.py', 'bench/gtx1650/scripts/run-qwen4-optimized.sh'):
                    target = checkout / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ROOT / relative, target)
                for mode in (['serve', '--agent-serve'], ['agent']):
                    env = dict(os.environ, STRATA_PREFERENCES=str(prefs), CTX='16384')
                    result = subprocess.run(['bash', str(checkout / 'bench/gtx1650/scripts/run-qwen4-optimized.sh'), *mode, '--dry-run'], env=env, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn('16384', result.stdout)
                    self.assertEqual(prefs.read_bytes(), original)
                    env.pop('CTX')
                    result = subprocess.run(['bash', str(checkout / 'bench/gtx1650/scripts/run-qwen4-optimized.sh'), *mode, '--dry-run'], env=env, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn('8192', result.stdout)
                    self.assertEqual(prefs.read_bytes(), original)
