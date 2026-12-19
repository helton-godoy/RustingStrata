"""Run a serialized control measurement and retain the command, result and telemetry."""
import argparse
import csv
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CACHE = Path(os.environ.get("BENCH_CACHE", REPO / ".bench_cache"))
OUT = Path(os.environ.get("BENCH_OUT", HERE.parent / "runs"))
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


def measure(model, chunk, tag, reps, binary, flags, layers):
    out = OUT / (tag + ".json")
    log = OUT / (tag + ".log")
    telemetry = OUT / (tag + "-gpu.csv")
    if any(path.exists() for path in (out, log, telemetry)):
        raise FileExistsError("Choose a new run tag")
    args = [str(binary.resolve()), "bench", "--model", str(model.resolve()),
            "--gpu", "--backend", "cuda", "--pp", "512,2048", "--tg", "64", "--reps", str(reps),
            "--ctx", "16384", "--kv", "q5", "--chunk",chunk,"--vram-margin","256",
            "--mtp","0","--prefill-cpu","--threads","4","--temp","0","--json-out",str(out)]
    args.extend(flags)
    env = dict(os.environ, STRATA_CUBIN_CACHE_DIR=str(CACHE/"cubin_cache"), XDG_CACHE_HOME=str(CACHE/"runs"/tag))
    env.update(layers)
    start = datetime.datetime.now().astimezone().isoformat()
    power_files = list(Path("/sys/class/power_supply").glob("AC*/online"))
    power = power_files[0] if power_files else None
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    state = lambda: (
        power.read_text().strip() if power and power.exists() else "1",
        governor.read_text().strip() if governor.exists() else "performance",
    )
    initial = state()
    if initial != ("1","performance"):
        raise RuntimeError(f"Power state {initial}")
    smi = ["nvidia-smi","--query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw",
           "--format=csv,noheader,nounits","-l","1"]
    peak = None
    with telemetry.open("w") as stream, log.open("w") as output:
        monitor = subprocess.Popen(smi,stdout=stream)
        try:
            with subprocess.Popen(args, env=env, stdout=output, stderr=subprocess.STDOUT) as bench:
                while bench.poll() is None:
                    mem = Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
                    if int(mem) < 1024*1024 or state() != initial:
                        bench.terminate()
                        output.write("Guard stopped run: low host memory or changed power state.\n")
                        break
                    time.sleep(1)
                code = bench.wait()
        finally:
            monitor.terminate()
            monitor.wait()
    with telemetry.open() as f:
        values = [int(line[1]) for line in csv.reader(f) if len(line)==6 and line[1].strip().isdigit()]
        if values:
            peak = max(values)
    result = dict(start=start,command=args,run=tag,exit_code=code,peak_device_mib_sampled=peak,
                  power_start=initial,power_end=state(),log=log.name,telemetry=telemetry.name,env_overrides=layers,
                  result=json.loads(out.read_text()) if out.exists() else None)
    with (OUT/"ledger.jsonl").open("a") as ledger:
        ledger.write(json.dumps(result)+"\n")
    print(tag, code, peak,flush=True)
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("chunk",choices=["512","dynamic"])
    parser.add_argument("tag")
    parser.add_argument("--reps",type=int,default=6)
    parser.add_argument("--binary", type=Path, default=CACHE/"rustingstrata_baseline")
    parser.add_argument("--flag", action="append", default=[], help="Append a model flag, e.g. --flag=--head-host")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    opts = parser.parse_args()
    overrides = dict(item.split("=", 1) for item in opts.env)
    with (CACHE/"baseline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raise SystemExit(measure(opts.model, opts.chunk, opts.tag, opts.reps, opts.binary, opts.flag, overrides))
