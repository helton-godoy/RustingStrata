#!/usr/bin/env python3
"""Load persistent local preferences before the validated Qwen4 launcher."""
import os
from pathlib import Path
import sys
from launcher_preferences import load_environment


def main():
    root = Path(__file__).resolve().parents[1]
    env, _ = load_environment(os.environ)
    env['STRATA_PREFERENCES_LOADED'] = '1'
    launcher = root / 'bench/gtx1650/scripts/run-qwen4-optimized.sh'
    os.execvpe('bash', ['bash', str(launcher), *sys.argv[1:]], env)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as exc:
        sys.exit(f'Preferences error: {exc}')
