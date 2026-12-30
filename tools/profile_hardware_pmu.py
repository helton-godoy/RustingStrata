#!/usr/bin/env python3
"""Collect read-only Linux perf counters for one process and optional system PMUs."""
import argparse
import collections
import ctypes
import errno
import fcntl
import json
import os
import pathlib
import platform
import struct
import time

ROOT = pathlib.Path('/sys/bus/event_source/devices')
LIBC = ctypes.CDLL(None, use_errno=True)


def read(path, default=None):
    try:
        return path.read_text().strip()
    except OSError:
        return default


def encode_event(device, event):
    """Encode sysfs event fields in PERF_TYPE_* config."""
    spec = read(device / 'events' / event)
    if spec is None:
        raise ValueError('evento indisponível')
    config = 0
    for field in spec.split(','):
        key, value = field.split('=', 1)
        if key == 'config':
            config |= int(value, 0)
            continue
        layout = read(device / 'format' / key)
        if not layout or not layout.startswith('config:'):
            raise ValueError('formato PMU não suportado')
        bits = []
        for part in layout.split(':', 1)[1].split(','):
            bounds = [int(x) for x in part.split('-')]
            bits.extend(range(bounds[0], bounds[-1] + 1))
        number = int(value, 0)
        if number >= (1 << len(bits)):
            raise ValueError('valor fora do campo PMU')
        for i, bit in enumerate(bits):
            config |= ((number >> i) & 1) << bit
    return config


def open_counter(kind, config, pid, cpu, exclude_kernel, hardware):
    attr = ctypes.create_string_buffer(128)
    flags = 1  # disabled
    if hardware:
        flags |= 1 << 6  # exclude hypervisor
        if exclude_kernel:
            flags |= 1 << 5
    struct.pack_into('IIQQQQQ', attr, 0, kind, 128, config, 0, 0, 3, flags)
    fd = LIBC.syscall(298, ctypes.byref(attr), pid, cpu, -1, 0)
    if fd < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return fd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', required=True, type=int, help='PID do servidor RustingStrata')
    parser.add_argument('--seconds', type=float, default=10)
    parser.add_argument('--system', action='store_true', help='Inclui PMUs globais de Intel GPU, IMC e RAPL')
    parser.add_argument('--include-kernel', action='store_true', help='Inclui tempo de kernel nos contadores da CPU')
    args = parser.parse_args()
    if platform.machine() != 'x86_64' or platform.system() != 'Linux':
        parser.error('esta versão requer Linux x86_64')
    if not 1 <= args.seconds <= 120 or args.pid <= 0:
        parser.error('informe PID positivo e duração entre 1 e 120 segundos')
    task_dir = pathlib.Path(f'/proc/{args.pid}/task')
    try:
        tids = [int(p.name) for p in task_dir.iterdir()]
    except OSError as exc:
        parser.error(str(exc))
    counters = []
    errors = collections.Counter()

    def add(name, kind, config, pid, cpu, scale=1.0, unit='count', hardware=True):
        try:
            fd = open_counter(kind, config, pid, cpu, not args.include_kernel, hardware)
            counters.append((name, fd, scale, unit))
        except OSError as exc:
            errors[(name, errno.errorcode.get(exc.errno, str(exc.errno)))] += 1

    for tid in tids:
        for name, config in [('cycles', 0), ('instructions', 1), ('cache_misses', 3), ('branch_misses', 5)]:
            add('cpu.' + name, 0, config, tid, -1)

    if args.system:
        devices = [(ROOT / 'i915', ['rcs0-busy', 'bcs0-busy', 'rc6-residency']),
                   (ROOT / 'power', ['energy-pkg'])]
        devices += [(p, ['data_read', 'data_write']) for p in sorted(ROOT.glob('uncore_imc_free_running_*'))]
        for device, events in devices:
            kind = read(device / 'type')
            if kind is None:
                errors[(device.name, 'PMU unavailable')] += 1
                continue
            mask = read(device / 'cpumask', '0').split(',')[0].split('-')[0]
            cpu = int(mask)
            for event in events:
                name = device.name + '.' + event
                try:
                    config = encode_event(device, event)
                    scale = float(read(device / 'events' / (event + '.scale'), '1'))
                    unit = read(device / 'events' / (event + '.unit'), 'count')
                    add(name, int(kind), config, -1, cpu, scale, unit, False)
                except (ValueError, TypeError) as exc:
                    errors[(name, str(exc))] += 1

    active = []
    try:
        for item in counters:
            name, fd, _, _ = item
            try:
                fcntl.ioctl(fd, 0x2403, 0)
                fcntl.ioctl(fd, 0x2400, 0)
                active.append(item)
            except OSError as exc:
                errors[(name, str(exc))] += 1
        start = time.monotonic()
        time.sleep(args.seconds)
        elapsed = time.monotonic() - start
        totals = {}
        for name, fd, scale, unit in active:
            try:
                fcntl.ioctl(fd, 0x2401, 0)
                value, enabled, running = struct.unpack('QQQ', os.read(fd, 24))
                if not running:
                    errors[(name, 'never scheduled')] += 1
                    continue
                entry = totals.setdefault(name, {'value': 0.0, 'unit': unit, 'min_running_ratio': 1.0})
                entry['value'] += value * enabled / running * scale
                entry['min_running_ratio'] = min(entry['min_running_ratio'], running / enabled if enabled else 0)
            except OSError as exc:
                errors[(name, str(exc))] += 1
        for entry in totals.values():
            entry['per_second'] = entry['value'] / elapsed
        cycles = totals.get('cpu.cycles', {}).get('value', 0)
        if cycles:
            ipc = totals.get('cpu.instructions', {}).get('value', 0) / cycles
        else:
            ipc = None
        print(json.dumps({'pid': args.pid, 'threads_at_start': len(tids), 'seconds': elapsed,
                          'include_kernel': args.include_kernel, 'system_wide': args.system,
                          'ipc': ipc, 'counters': totals,
                          'errors': [{'counter': n, 'error': e, 'count': c} for (n, e), c in errors.items()]},
                         indent=2))
    finally:
        for _, fd, _, _ in counters:
            os.close(fd)


if __name__ == '__main__':
    main()
