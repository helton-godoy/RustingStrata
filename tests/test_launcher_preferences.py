import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import launcher_preferences as preferences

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
                for relative in ('tools/run_qwen4.py', 'tools/launcher_preferences.py', 'bench/gtx1650/scripts/run-qwen4-optimized.sh'):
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

    def test_precedence_and_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            user, project = base / 'user.json', base / 'project.json'
            user.write_text(json.dumps({'schema_version': 1, 'env': {'CTX': '8192', 'MTP': '0'}}))
            project.write_text(json.dumps({'schema_version': 1, 'env': {'CTX': '4096', 'CHUNK': '512'}}))
            env, sources = preferences.load_environment({
                'STRATA_PREFERENCES': str(user), 'STRATA_PROJECT_PREFERENCES': str(project), 'CTX': '16384'})
            self.assertEqual((env['CTX'], env['MTP'], env['CHUNK']), ('16384', '0', '512'))
            self.assertEqual([sources[k] for k in ('CTX', 'MTP', 'CHUNK')], ['session', 'user', 'project'])

    def test_migration_preserves_values_and_backup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'preferences.json'
            original = b'{"env":{"CTX":"8192","CUSTOM_VALUE":"yes"}}'
            path.write_bytes(original)
            backup = preferences.migrate(path)
            self.assertEqual(backup.read_bytes(), original)
            self.assertEqual(backup.stat().st_mode & 0o777, 0o600)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(json.loads(path.read_text()), {'schema_version': 1, 'env': {'CTX': '8192', 'CUSTOM_VALUE': 'yes'}})
            self.assertIsNone(preferences.migrate(path))

    def test_interrupted_migration_preserves_original(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'preferences.json'
            original = b'{"env":{"CTX":"8192"}}'
            path.write_bytes(original)
            with patch.object(preferences.os, 'replace', side_effect=OSError('interrupted')):
                with self.assertRaises(OSError):
                    preferences.migrate(path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(path.with_name(path.name + '.pre-v1.bak').read_bytes(), original)
            self.assertEqual(len(list(Path(folder).iterdir())), 2)
            with self.assertRaises(FileExistsError):
                preferences.migrate(path)

    def test_unknown_versions_fields_and_symlinks_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'preferences.json'
            for data in ({'schema_version': 2, 'env': {}}, {'env': {}, 'unknown': 3}):
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    preferences.migrate(path)
                self.assertEqual(json.loads(path.read_text()), data)
            link = path.with_name('link')
            link.symlink_to(path)
            with self.assertRaises(ValueError):
                preferences.migrate(link)
