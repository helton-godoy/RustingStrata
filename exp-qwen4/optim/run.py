#!/usr/bin/env python3
"""Harness A/B/A de otimizacao do Qwen4-35B-A3B na GTX 1650 + i5-11300H.

Garante ambiente controlado (energia AC, GPU livre, lock exclusivo, watchdog de RAM/swap),
reusa cubins compilados, isola e restaura o perfil de experts entre amostras, e registra
todas as metricas (prefill, decode, expert hit rate, worker busy, MTP, PLE cache e hash de saida)
em `ledger.jsonl`.
"""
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
DEFAULT_MODEL = Path(
    "/home/helton/git/RustingStrata/exp-qwen4/Qwen4-35B-A3B/UD-IQ4_XS/"
    "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
)
PROFILE_INITIAL = HERE / "profile-initial.f32"
PROFILE_NAME_FILE = HERE / "profile-name.txt"
DEVICE_FIELDS = "memory.used,temperature.gpu,clocks.sm,pcie.link.gen.current,pcie.link.width.current"

RE_SPEED = re.compile(r"prompt (\d+) tok ([\d.]+) tok/s \| gen (\d+) tok ([\d.]+) tok/s")
RE_PLAN = re.compile(
    r"plan: weights\+state\+scratch (\d+) MB .*?expert slots (\d+) MB, resident experts (\d+)/(\d+)"
)
RE_HIT = re.compile(r"expert hit rate ([\d.]+)% \((\d+) misses\), cache swaps (\d+)")
RE_WORKER = re.compile(r"worker busy ([\d.]+) .s/token, worker stalls (\d+)")
RE_MTP = re.compile(r"MTP drafts accepted (\d+)/(\d+) \(([\d.]+)%\)")
RE_PLE = re.compile(r"PLE cache: ([\d.]+)% hit \((\d+) hits, (\d+) misses\), I/O ([\d.]+) ms")
RE_PROFILE_PATH = re.compile(r"expert profile: ([^\s]+)")


def gpu_snapshot():
    return subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={DEVICE_FIELDS}", "--format=csv,noheader,nounits", "-i", "0"],
        text=True,
    ).strip()


def ac_power():
    supplies = list(Path("/sys/class/power_supply").glob("*/online"))
    if not supplies:
        return True
    return any(s.read_text().strip() == "1" for s in supplies)


def mem_info_mib():
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        info[k] = int(v.strip().split()[0]) // 1024
    return info


def parse_stderr_metrics(log: str) -> dict:
    m = {}
    if s := RE_SPEED.search(log):
        m["prefill_tokens"] = int(s.group(1))
        m["prefill"] = float(s.group(2))
        m["generated"] = int(s.group(3))
        m["decode"] = float(s.group(4))
    if p := RE_PLAN.search(log):
        m["plan_fixed_mb"] = int(p.group(1))
        m["expert_slots_mb"] = int(p.group(2))
        m["resident_experts"] = int(p.group(3))
        m["total_experts"] = int(p.group(4))
    if h := RE_HIT.search(log):
        m["expert_hit_pct"] = float(h.group(1))
        m["expert_misses"] = int(h.group(2))
        m["cache_swaps"] = int(h.group(3))
    if w := RE_WORKER.search(log):
        m["worker_busy_us"] = float(w.group(1))
        m["worker_stalls"] = int(w.group(2))
    if d := RE_MTP.search(log):
        m["mtp_accepted"] = int(d.group(1))
        m["mtp_made"] = int(d.group(2))
        m["mtp_accept_pct"] = float(d.group(3))
    if ple := RE_PLE.search(log):
        m["ple_hit_pct"] = float(ple.group(1))
        m["ple_hits"] = int(ple.group(2))
        m["ple_misses"] = int(ple.group(3))
        m["ple_io_ms"] = float(ple.group(4))
    return m


def run_once(command, prompt_bytes, env, name, sample, record, timeout_s=360):
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        gpu_before = gpu_snapshot()
        m0 = mem_info_mib()
        swap0 = m0.get("SwapTotal", 0) - m0.get("SwapFree", 0)
        if not ac_power() or m0.get("MemAvailable", 0) < 2560:
            raise SystemExit(
                f"Benchmark requer energia AC e >=2560 MiB RAM disponivel (atual: {m0.get('MemAvailable')} MiB)."
            )
        started = time.monotonic()
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=stdout,
            stderr=stderr,
            env=env,
        )
        assert process.stdin is not None
        process.stdin.write(prompt_bytes)
        process.stdin.close()

        min_ram = m0.get("MemAvailable", 0)
        max_swap = swap0
        peak_vram = int(gpu_before.split(",")[0])
        gpu_samples = []
        next_gpu_sample = started + 1.5
        stopped = None
        try:
            while process.poll() is None:
                time.sleep(0.25)
                now = time.monotonic()
                mi = mem_info_mib()
                avail = mi.get("MemAvailable", 0)
                swap_used = mi.get("SwapTotal", 0) - mi.get("SwapFree", 0)
                min_ram = min(min_ram, avail)
                max_swap = max(max_swap, swap_used)
                if now >= next_gpu_sample:
                    snap = gpu_snapshot()
                    peak_vram = max(peak_vram, int(snap.split(",")[0]))
                    gpu_samples.append(snap)
                    next_gpu_sample = now + 2.0
                if avail < 1024 or not ac_power() or now - started > timeout_s:
                    stopped = f"watchdog: avail={avail}MiB ac={ac_power()} elapsed={now-started:.1f}s"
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
        metrics = parse_stderr_metrics(log)

        result = {
            **record,
            "run": name,
            "sample": sample,
            "rc": process.returncode,
            "wall_seconds": round(wall_seconds, 3),
            "min_ram_mib": min_ram,
            "swap_delta_mib": max_swap - swap0,
            "gpu_before": gpu_before,
            "gpu_after": gpu_after,
            "gpu_samples": gpu_samples,
            "peak_vram_mib": peak_vram,
            "stopped": stopped,
            "output_sha256": hashlib.sha256(output).hexdigest(),
            "output_chars": len(output),
            "output_preview": output[:300].decode(errors="replace"),
            **metrics,
            "stderr": log,
        }
        expected = record["config"].get("expected")
        if expected is not None:
            norm_out = output.lower().replace(b"_", b"")
            norm_exp = expected.lower().replace("_", "").encode()
            result["expected_found"] = norm_exp in norm_out

        with (HERE / "ledger.jsonl").open("a") as ledger:
            ledger.write(json.dumps(result, ensure_ascii=False) + "\n")

        if stopped or process.returncode or "decode" not in metrics or not output or metrics.get("generated", 0) == 0:
            raise SystemExit(f"FALHA em {name}#{sample} (rc={process.returncode}, stopped={stopped}):\n{log}")
        if expected is not None and not result["expected_found"]:
            raise SystemExit(f"FALHA em {name}#{sample}: texto esperado {expected!r} ausente na saida:\n{output.decode(errors='replace')}")

        extras = []
        if "expert_hit_pct" in metrics:
            extras.append(f"hit={metrics['expert_hit_pct']:.1f}%")
        if "worker_busy_us" in metrics:
            extras.append(f"cpu={metrics['worker_busy_us']/1000:.2f}ms/tok")
        if "mtp_accept_pct" in metrics:
            extras.append(f"mtp={metrics['mtp_accepted']}/{metrics['mtp_made']}({metrics['mtp_accept_pct']:.0f}%)")
        if "ple_io_ms" in metrics:
            extras.append(f"ple={metrics['ple_hit_pct']:.1f}%/{metrics['ple_io_ms']:.1f}ms")
        extras.append(f"vram={peak_vram}MiB")
        extras.append(f"ram_min={min_ram}MiB")
        print(
            f"{name} #{sample}: pp={metrics['prefill_tokens']}@{metrics['prefill']:.2f} "
            f"tg={metrics['generated']}@{metrics['decode']:.2f} tok/s "
            f"sha={result['output_sha256'][:10]} " + " ".join(extras),
            flush=True,
        )
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="Nome da config em configs/<name>.json")
    parser.add_argument(
        "--warmup-profile",
        action="store_true",
        help="Gera e salva o perfil inicial de experts em profile-initial.f32",
    )
    args = parser.parse_args()

    path = HERE / "configs" / f"{args.name}.json"
    config = json.loads(path.read_text())
    executable = Path(config.get("binary", ROOT / "target/release/rustingstrata"))
    if not executable.is_absolute():
        executable = (ROOT / executable).resolve()
    model = Path(config.get("model", DEFAULT_MODEL))
    prompt_path = HERE.parent / config["prompt"]
    prompt_bytes = prompt_path.read_bytes()
    cache_source = Path.home() / ".cache" / "rusting_strata"
    bench_cubins = Path(tempfile.gettempdir()) / f"strata-bench-cubins-{os.getuid()}"

    flags = config["flags"]
    variables = config.get("env", {})
    prefix = config.get("prefix", [])
    command = [
        *prefix,
        str(executable),
        "generate",
        "--model",
        str(model),
        "--gpu",
        "--backend",
        "cuda",
        "--device",
        "0",
        "--temp",
        "0",
        "--prompt",
        "-",
        *flags,
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env.update({k: str(v) for k, v in variables.items()})

    with (Path(tempfile.gettempdir()) / "strata-gtx1650.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        other = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
        )
        if other.strip():
            raise SystemExit(f"GPU ocupada por PID(s): {other.strip()}")
        bench_cubins.mkdir(mode=0o700, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="strata-qwen4-") as cache:
            env["XDG_CACHE_HOME"] = cache
            isolated = Path(cache) / "rusting_strata"
            isolated.mkdir()
            for directory in (cache_source, bench_cubins):
                if directory.exists():
                    for cubin in directory.glob("*.cubin"):
                        shutil.copy(cubin, isolated)

            profile_name = PROFILE_NAME_FILE.read_text().strip() if PROFILE_NAME_FILE.exists() else None
            profile_bytes = PROFILE_INITIAL.read_bytes() if PROFILE_INITIAL.exists() else None

            if args.warmup_profile:
                # Aquecimento em 2 passadas sequenciais no mesmo cache para estabilizar o perfil inicial.
                rec = {
                    "config": config,
                    "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "binary_sha256": hashlib.file_digest(executable.open("rb"), "sha256").hexdigest(),
                    "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
                    "profile_sha256": "warmup",
                    "governor": Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip(),
                }
                for step in (1, 2):
                    res = run_once(command, prompt_bytes, env, f"{args.name}-warmup", step, rec)
                    for cubin in isolated.glob("*.cubin"):
                        if not (cache_source / cubin.name).exists() and not (bench_cubins / cubin.name).exists():
                            shutil.copy(cubin, bench_cubins)
                profiles = list(isolated.glob("profile-*.f32"))
                if not profiles:
                    raise SystemExit("Nenhum arquivo profile-*.f32 foi gravado durante o warmup!")
                src_prof = profiles[0]
                shutil.copy(src_prof, PROFILE_INITIAL)
                PROFILE_NAME_FILE.write_text(src_prof.name + "\n")
                # Copia tambem para o cache padrao do usuario para uso diario.
                cache_source.mkdir(parents=True, exist_ok=True)
                shutil.copy(src_prof, cache_source / src_prof.name)
                print(
                    f"Perfil inicial salvo: {src_prof.name} ({src_prof.stat().st_size} bytes, "
                    f"sha256={hashlib.sha256(src_prof.read_bytes()).hexdigest()[:12]})",
                    flush=True,
                )
                return

            if not profile_name or profile_bytes is None:
                raise SystemExit("Execute primeiro com --warmup-profile para gerar profile-initial.f32.")

            record = {
                "config": config,
                "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "binary_sha256": hashlib.file_digest(executable.open("rb"), "sha256").hexdigest(),
                "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
                "profile_sha256": hashlib.sha256(profile_bytes).hexdigest(),
                "governor": Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip(),
            }
            results = []
            for sample in range(1, config["samples"] + 1):
                (isolated / profile_name).write_bytes(profile_bytes)
                res = run_once(command, prompt_bytes, env, args.name, sample, record)
                results.append(res)
                for cubin in isolated.glob("*.cubin"):
                    if not (cache_source / cubin.name).exists() and not (bench_cubins / cubin.name).exists():
                        shutil.copy(cubin, bench_cubins)

            med_pp = statistics.median(r["prefill"] for r in results)
            med_tg = statistics.median(r["decode"] for r in results)
            med_hit = statistics.median(r.get("expert_hit_pct", 0.0) for r in results)
            med_cpu = statistics.median(r.get("worker_busy_us", 0.0) for r in results) / 1000.0
            med_ple = statistics.median(r.get("ple_io_ms", 0.0) for r in results)
            peak_vram = max(r["peak_vram_mib"] for r in results)
            min_ram = min(r["min_ram_mib"] for r in results)
            hashes = len({r["output_sha256"] for r in results})
            print(
                f"SUMMARY {args.name} (N={len(results)}): med_pp={med_pp:.2f} med_tg={med_tg:.2f} tok/s "
                f"hit={med_hit:.1f}% cpu={med_cpu:.2f}ms/tok ple_io={med_ple:.1f}ms "
                f"vram_peak={peak_vram}MiB ram_min={min_ram}MiB unique_hashes={hashes}",
                flush=True,
            )


if __name__ == "__main__":
    main()
