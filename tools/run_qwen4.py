#!/usr/bin/env python3
"""Load persistent local preferences before the validated Qwen4 launcher."""
import json
import os
from pathlib import Path
import re
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    config = Path(os.environ.get('STRATA_PREFERENCES', str(Path(os.environ.get('XDG_CONFIG_HOME', str(Path.home() / '.config'))) / 'rustingstrata' / 'preferences.json')))
    env = os.environ.copy()
    if config.exists():
        data = json.loads(config.read_text())
        if set(data) - {'schema_version', 'env'} or data.get('schema_version') != 1:
            raise ValueError('Unsupported preferences schema. Preserve the file and migrate explicitly.')
        values = data.get('env', {})
        if not isinstance(values, dict):
            raise ValueError('env must be an object')
        for key, value in values.items():
            if not re.fullmatch(r'[A-Z][A-Z0-9_]*', key) or not isinstance(value, str) or '\x00' in value:
                raise ValueError('Preferences require uppercase environment names and string values')
            env.setdefault(key, value)
    elif 'STRATA_PREFERENCES' in env:
        raise FileNotFoundError(f'Explicit preferences file missing: {config}')
    env['STRATA_PREFERENCES_LOADED'] = '1'
    launcher = root / 'bench/gtx1650/scripts/run-qwen4-optimized.sh'
    os.execvpe('bash', ['bash', str(launcher), *sys.argv[1:]], env)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f'Preferences error: {exc}')
