"""Read launcher preferences and explicitly migrate legacy files."""
import argparse
import json
import os
from pathlib import Path
import re
import tempfile


def default_path(env):
    base = Path(env.get('XDG_CONFIG_HOME', str(Path.home() / '.config')))
    return Path(env.get('STRATA_PREFERENCES', str(base / 'rustingstrata' / 'preferences.json')))


def validate(data):
    if not isinstance(data, dict) or set(data) - {'schema_version', 'env'}:
        raise ValueError('Preferences must contain only schema_version and env')
    if type(data.get('schema_version')) is not int or data['schema_version'] != 1:
        raise ValueError('Unsupported preferences schema; preserve the file and migrate explicitly')
    values = data.get('env', {})
    if not isinstance(values, dict):
        raise ValueError('env must be an object')
    for key, value in values.items():
        if not re.fullmatch(r'[A-Z][A-Z0-9_]*', key) or not isinstance(value, str) or '\x00' in value:
            raise ValueError('Preferences require uppercase environment names and string values')
    return values


def load_environment(env):
    """Apply explicit environment, user preferences, then project preferences."""
    result = env.copy()
    sources = {}
    paths = [(default_path(env), 'user', 'STRATA_PREFERENCES' in env)]
    if 'STRATA_PROJECT_PREFERENCES' in env:
        paths.append((Path(env['STRATA_PROJECT_PREFERENCES']), 'project', True))
    for path, source, required in paths:
        if not path.exists():
            if required:
                raise FileNotFoundError(f'Explicit preferences file missing: {path}')
            continue
        for key, value in validate(json.loads(path.read_text())).items():
            if key not in result:
                result[key] = value
                sources[key] = source
            else:
                sources.setdefault(key, 'session')
    return result, sources


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def migrate(path):
    """Convert an unversioned {env: ...} file, keeping a private backup."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Migration requires a regular, non-symlink file')
    original = path.read_bytes()
    data = json.loads(original)
    if isinstance(data, dict) and 'schema_version' in data:
        validate(data)
        return None
    if not isinstance(data, dict):
        raise ValueError('Legacy preferences must be an object')
    migrated = dict(data, schema_version=1)
    validate(migrated)  # Reject unknown fields instead of silently discarding them.
    backup = path.with_name(path.name + '.pre-v1.bak')
    with open(backup, 'xb') as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(original)
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(path.parent)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.preferences-', delete=False) as stream:
            temporary = Path(stream.name)
            os.fchmod(stream.fileno(), 0o600)
            stream.write((json.dumps(migrated, indent=2, ensure_ascii=False) + '\n').encode())
            stream.flush()
            os.fsync(stream.fileno())
        if path.read_bytes() != original:
            raise ValueError('Preferences changed during migration; original left untouched')
        os.replace(temporary, path)
        temporary = None
        sync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return backup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('migrate').add_argument('path', type=Path)
    commands.add_parser('sources')
    args = parser.parse_args()
    if args.command == 'migrate':
        backup = migrate(args.path)
        print(f'Backup: {backup}' if backup else 'Preferences already use schema 1.')
    else:
        _, sources = load_environment(os.environ)
        for key, source in sorted(sources.items()):
            print(f'{key} {source}')
        print('Remaining values: launcher defaults')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f'Preferences error: {exc}') from exc
