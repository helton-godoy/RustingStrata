#!/usr/bin/env python3
"""Qualify CUDA restart and compaction with an isolated Turbo Racer project.

Usage: MODEL=/path/to/first-shard.gguf python3 tools/test_turbo_continuity_live.py
The script starts two private server processes and kills only the first one.
Run it with the selected GPU free. Its artifacts remain in a temporary folder.
"""
import ast
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request


def main():
    repo = Path(__file__).resolve().parents[1]
    model = Path(os.environ['MODEL']).expanduser().resolve(strict=True)
    base = Path(tempfile.mkdtemp(prefix='strata-turbo-qualification-'))
    print('Test artifacts:', base, flush=True)
    for dirname in ('store', 'state', 'projects', 'cache'):
        (base / dirname).mkdir(exist_ok=True)
    root = base / 'projects' / 'turbo-racer'
    root.mkdir(exist_ok=True)
    (root / 'racer.py').write_text('def accelerate(speed, boost):\n    return speed - boost\n')
    for chapter in range(1, 9):
        notes = [
            f'# Turbo Racer quality notes {chapter}',
            'The racer must add boost to speed. Preserve the public function signature.',
        ]
        notes.extend(
            f'Case {chapter}-{i:03d}: track lane {i % 5}, checkpoint {(i * 19 + chapter) % 97}, '
            f'sample speed {i * 2 + chapter}, boost {i % 11}. '
            'Verify monotonic acceleration and report failures.'
            for i in range(72)
        )
        (root / f'notes{chapter}.md').write_text('\n'.join(notes) + '\n')
    # Use copies of the effective calibration and routing profile. The server may
    # update its own expert profile on a graceful shutdown.
    original_cache = Path(os.environ.get('XDG_CACHE_HOME', Path.home() / '.cache')) / 'rusting_strata'
    isolated_cache = base / 'cache' / 'rusting_strata'
    isolated_cache.mkdir()
    for pattern in (f'strata-{model.stem}*.json', 'profile-qwen4exp-*.f32'):
        for source in original_cache.glob(pattern):
            if source.is_file():
                shutil.copy2(source, isolated_cache / source.name)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    env = {
        **os.environ,
        'MODEL': str(model),
        'BIN': os.environ.get('BIN', str(repo / 'target/release/rustingstrata')),
        'XDG_STATE_HOME': str(base / 'state'),
        'STRATA_MCP': str(base / 'store/mcp.json'),
    }
    env.pop('ADDR', None)
    env['XDG_CACHE_HOME'] = str(base / 'cache')
    env['STRATA_CUBIN_CACHE_DIR'] = str(isolated_cache)
    env['HOST'] = '127.0.0.1'
    env['PORT'] = str(port)
    job_id = 'turboqual'

    def api(path, data=None):
        raw = None if data is None else json.dumps(data).encode()
        req = urllib.request.Request(url + path, raw, {'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=4) as response:
            return json.load(response)

    def boot(number):
        command = [str(repo / 'bench/gtx1650/scripts/run-qwen4-optimized.sh'), 'serve', '--agent-serve']
        with (base / f'server-{number}.log').open('wb') as log:
            return subprocess.Popen(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )

    def ready(p):
        until = time.monotonic()+180
        while time.monotonic()<until:
            if p.poll() is not None:
                raise RuntimeError('server exited')
            try:
                if api('/v1/models').get('data'):
                    gpu(p)
                    if api('/api/stats').get('vram'):
                        return
            except (OSError, RuntimeError):
                pass
            time.sleep(.25)
        raise TimeoutError('server did not load')
    def stop(p, sig):
        if p.poll() is None:
            os.killpg(p.pid,sig)
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()
    def checkpoint():
        files=list((base/'state').rglob(job_id+'.json'))
        return json.loads(files[0].read_text()) if files else {}
    def job():
        return next(x for x in api('/api/agent/jobs')['jobs'] if x['id']==job_id)
    def gpu(p):
        commands=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
        rows=[tuple(map(int,line.split(','))) for line in commands.splitlines() if re.fullmatch(r'\s*\d+\s*,\s*\d+\s*',line)]
        for pid, mib in rows:
            try:
                if os.getpgid(pid) == p.pid and mib > 0:
                    return {'pid': pid, 'mib': mib}
            except ProcessLookupError:
                pass
        raise RuntimeError('no active CUDA allocation for the test server')
    p=boot(1)
    try:
        ready(p)
        print('GPU inicial',gpu(p),flush=True)
        api('/api/project',{'id':'turboracer','name':'Turbo Racer','folder':str(root)})
        task=('Develop and verify Turbo Racer acceleration. Start with a dependency plan. '
              'Read notes1.md through notes8.md, one full file per tool round, in order, using read_file. '
              'Every note is a supplied requirement for this audit; record its terminal case identifier. '
              'Read racer.py, fix acceleration so boost is added, and add quality.md with the eight headings '
              'and terminal case identifiers. Review both files, mark the required plan steps done and finish. '
              'Do not execute shell commands or modify the supplied notes.')
        api('/api/agent/jobs',{'action':'start','id':job_id,'project':'turboracer','task':task})
        until=time.monotonic()+180
        while time.monotonic()<until:
            j=job()
            if j['status'] not in ('running', 'queued'):
                raise RuntimeError(j['status'] + ': ' + j['message'])
            state=checkpoint()
            if state.get('decisions',0)>=1 and state.get('conv',{}).get('history'):
                break
            time.sleep(.12)
        else:
            raise TimeoutError('no persisted progress')
        before={'decisions':state['decisions'],'job_generation':j['generation'],'gpu':gpu(p)}
        stop(p,signal.SIGKILL)
        print('Queda controlada',before,'exit',p.returncode,flush=True)
        assert p.returncode==-signal.SIGKILL
        p=boot(2)
        ready(p)
        print('GPU retomada',gpu(p),flush=True)
        until=time.monotonic()+900
        last=None
        while time.monotonic()<until:
            j=job()
            msg=(j['status'],j['generation'],j['message'])
            if msg != last:
                print(msg, flush=True)
                last = msg
            if j['status'] == 'completed':
                break
            if j['status'] in ('blocked', 'cancelled', 'paused'):
                raise RuntimeError(j['status'] + ': ' + j['message'])
            time.sleep(1)
        else:
            raise TimeoutError('job did not finish')
        assert j['id']==job_id and j['generation']==before['job_generation']+1
        state=checkpoint()
        # Check the whole module before executing any model-generated code.
        tree = ast.parse((root / 'racer.py').read_text())
        expected = ast.parse('def accelerate(speed, boost):\n    return speed + boost')
        assert ast.dump(tree) == ast.dump(expected), 'acceleration implementation differs'
        namespace = {'__builtins__': {}}
        exec(compile(tree, '<verified-racer>', 'exec'), namespace)
        assert namespace['accelerate'](12, 3) == 15
        assert namespace['accelerate'](0, 2) == 2
        report = (root / 'quality.md').read_text()
        for index in range(1, 9):
            assert f'{index}-071' in report, f'missing evidence for note {index}'
        compacted = []
        pressure = None
        for line in (base / 'server-2.log').read_text().splitlines():
            warning = re.search(r'context pressure at (\d+)/16384 tokens \(trigger (\d+)', line)
            if warning:
                used, threshold = map(int, warning.groups())
                pressure = used if used > threshold else None
            turn = re.search(r'agent: turn=(\d+).*ctx=(\d+)/16384', line)
            if turn and pressure is not None:
                number, used = map(int, turn.groups())
                if used < pressure:
                    compacted.append({'turn': number, 'before': pressure, 'after': used})
                pressure = None
        assert len(compacted) >= 2, f'Observed compacting turns: {compacted}'
        snapshot = api(f'/api/agent/jobs/{job_id}/snapshot')
        assert snapshot['status'] == 'completed'
        assert snapshot['generation'] == j['generation']
        assert snapshot['activity_enabled'] and snapshot['activity_available']
        cursor = 0
        events = []
        while True:
            batch = api(f'/api/agent/jobs/{job_id}/events?after={cursor}&limit=100')
            assert not batch['gap'], 'pilot exceeded the replay window'
            events.extend(batch['events'])
            if not batch['has_more']:
                break
            assert batch['next'] > cursor
            cursor = batch['next']
        assert [event['seq'] for event in events] == list(range(1, snapshot['latest'] + 1))
        assert {event['generation'] for event in events} == {before['job_generation'], j['generation']}
        reductions = {
            event['activity']['turn']
            for event in events
            if event['activity']['operation'] == 'compaction'
            and event['activity']['detail']['after'] < event['activity']['detail']['before']
        }
        assert len(reductions) >= 2, f'Reductions in the activity API: {sorted(reductions)}'
        assert any(event['activity']['operation'] == 'inference_metrics' for event in events)
        summary = {
            'before': before,
            'after': {
                'decisions': state['decisions'],
                'job_generation': j['generation'],
                'gpu': gpu(p),
                'omitted': state['conv']['omitted_turns'],
                'handoffs': state['handoffs'],
            },
            'checks': 10,
            'compaction_events': compacted,
            'activity_events': len(events),
            'activity_compaction_turns': sorted(reductions),
        }
        (base/'result.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary),flush=True)
    finally:
        stop(p,signal.SIGTERM)


if __name__ == '__main__':
    main()
