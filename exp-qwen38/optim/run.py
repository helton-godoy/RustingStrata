#!/usr/bin/env python3
"""Run local GTX 1650 experiments against an isolated copy of the same expert profile."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MODEL = Path("/media/helton/arquivos/model/Qwen3.8-35B-A3B-Q4_K_M.gguf")
PROFILE = "profile-qwen35moe-40x256-753.f32"
DEVICE_FIELDS = "memory.used,temperature.gpu,clocks.sm,pcie.link.gen.current,pcie.link.width.current"
SPEED = re.compile(r"prompt (\d+) tok ([\d.]+) tok/s \| gen (\d+) tok ([\d.]+) tok/s")


def gpu_snapshot():
    return subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={DEVICE_FIELDS}", "--format=csv,noheader,nounits", "-i", "0"], text=True
    ).strip()


def ac_power():
    for supply in Path("/sys/class/power_supply").glob("*/online"):
        if supply.read_text().strip() == "1":
            return True
    return False


def available_mib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("MemAvailable unavailable")


def run_once(command, env, name, sample, record):
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        gpu_before = gpu_snapshot()
        if not ac_power() or available_mib() < 3072:
            raise SystemExit("Benchmark requires AC power and 3072 MiB available RAM.")
        started = time.monotonic()
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr, env=env)
        min_ram = available_mib()
        peak_vram = int(gpu_before.split(",")[0])
        gpu_samples = []
        next_gpu_sample = started + 2
        stopped = None
        try:
            try:
                while process.poll() is None:
                    time.sleep(0.25)
                    now = time.monotonic()
                    min_ram = min(min_ram, available_mib())
                    if now >= next_gpu_sample:
                        snapshot = gpu_snapshot()
                        peak_vram = max(peak_vram, int(snapshot.split(",")[0]))
                        gpu_samples.append(snapshot)
                        next_gpu_sample = now + 2
                    if min_ram < 1536 or not ac_power() or now - started > 300:
                        stopped = "low RAM, AC disconnected, or timeout"
                        process.send_signal(signal.SIGTERM)
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            pass
                        break
            except KeyboardInterrupt:
                process.terminate()
                process.wait(timeout=10)
                raise
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        wall_seconds = time.monotonic() - started
        gpu_after = gpu_snapshot()
        stdout.seek(0)
        stderr.seek(0)
        output = stdout.read()
        log = stderr.read().decode(errors="replace")
        result = {**record, "run": name, "sample": sample, "rc": process.returncode,
                  "wall_seconds": wall_seconds, "min_ram_mib": min_ram,
                  "gpu_before": gpu_before, "gpu_after": gpu_after, "gpu_samples": gpu_samples,
                  "peak_vram_mib": peak_vram, "stopped": stopped,
                  "output_sha256": hashlib.sha256(output).hexdigest(), "stderr": log}
        expected = record["config"].get("expected")
        if expected is not None:
            result["expected_found"] = expected.lower().replace("_", "").encode() in output.lower().replace(b"_", b"")
        speed = SPEED.search(log)
        if speed:
            pp, pp_rate, tg, tg_rate = speed.groups()
            result.update(prefill_tokens=int(pp), prefill=float(pp_rate), generated=int(tg), decode=float(tg_rate))
        with (HERE / "ledger.jsonl").open("a") as ledger:
            ledger.write(json.dumps(result) + "\n")
        if stopped or process.returncode or speed is None or not output or int(tg) == 0:
            raise SystemExit(log)
        if expected is not None and not result["expected_found"]:
            raise SystemExit(f"{name}: expected text missing from model output")
        print(name, sample, pp, pp_rate, tg, tg_rate, result["output_sha256"][:12], flush=True)
        return float(pp_rate), float(tg_rate)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    args = parser.parse_args()
    path = HERE / "configs" / (args.name + ".json")
    config = json.loads(path.read_text())
    executable = Path(config["binary"]).resolve()
    prompt = (HERE.parent / config["prompt"]).read_bytes()
    cache_source = Path.home() / ".cache" / "rusting_strata"
    bench_cubins = Path(tempfile.gettempdir()) / f"strata-bench-cubins-{os.getuid()}"
    profile_initial = (HERE / PROFILE).read_bytes()
    flags = config["flags"]
    variables = config["env"]
    record = {"config": config, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "binary_sha256": hashlib.file_digest(executable.open("rb"), "sha256").hexdigest(),
              "prompt_sha256": hashlib.sha256(prompt).hexdigest(),
              "profile_sha256": hashlib.sha256(profile_initial).hexdigest(),
              "governor": Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()}
    command = [executable, "generate", "--model", MODEL, "--gpu", "--backend", "cuda", "--device", "0",
               "--temp", "0", "--prompt", prompt.decode(), *flags]
    env = {key: value for key, value in os.environ.items() if not key.startswith("STRATA_")}
    env.update(variables)
    with (Path(tempfile.gettempdir()) / "strata-gtx1650.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        other = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
        if other.strip():
            raise SystemExit(f"GPU occupied by {other.strip()}")
        bench_cubins.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="strata-bench-") as cache:
            env["XDG_CACHE_HOME"] = cache
            isolated = Path(cache) / "rusting_strata"
            isolated.mkdir()
            for directory in (cache_source, bench_cubins):
                for cubin in directory.glob("*.cubin"):
                    shutil.copy(cubin, isolated)
            rates = []
            for sample in range(1, config["samples"] + 1):
                (isolated / PROFILE).write_bytes(profile_initial)
                rates.append(run_once(command, env, args.name, sample, record))
                for cubin in isolated.glob("*.cubin"):
                    if not (cache_source / cubin.name).exists() and not (bench_cubins / cubin.name).exists():
                        shutil.copy(cubin, bench_cubins)
            print(args.name, "medians", *(round(statistics.median(values), 2) for values in zip(*rates)), flush=True)


if __name__ == "__main__":
    main()
