#!/usr/bin/env python3
"""Noise-controlled A/B & profiling harness for Qwen4-35B-A3B optimization."""

import argparse
import csv
import datetime
import fcntl
import itertools
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

CAMPAIGN_DIR = Path(__file__).resolve().parent
REPO_ROOT = CAMPAIGN_DIR.parents[3]
CACHE_DIR = Path(os.environ.get("BENCH_CACHE", REPO_ROOT.parent / ".bench_cache"))
LOCK_PATH = CACHE_DIR / "baseline.lock"
CUBIN_CACHE = CACHE_DIR / "cubin_cache"
RUN_OUT_DIR = Path(os.environ.get("BENCH_OUT", REPO_ROOT / "bench/gtx1650/runs/opt-qwen4-max"))
LEDGER_PATH = RUN_OUT_DIR / "ledger.jsonl"
RUNS_DIR = RUN_OUT_DIR / "runs_raw"

SUITES = {
    "default": ["--pp", "512,2048", "--tg", "128"],
    "code": ["--prompt-file", str(CAMPAIGN_DIR / "prompts/prompt_code_1k.txt"), "--pp", "1024", "--tg", "128"],
    "prose": ["--prompt-file", str(CAMPAIGN_DIR / "prompts/prompt_prose_1k.txt"), "--pp", "1024", "--tg", "128"],
}


def read_sys_state():
    ac_files = sorted(Path("/sys/class/power_supply").glob("AC*/online"))
    ac = ac_files[0].read_text().strip() if ac_files else "1"
    govs = []
    for i in range(4):
        p = Path(f"/sys/devices/system/cpu/cpu{i}/cpufreq/scaling_governor")
        if p.exists():
            govs.append(p.read_text().strip())
    gov = govs[0] if govs and all(g == govs[0] for g in govs) else ",".join(govs) or "unknown"
    return ac, gov


def read_vmstat_swap():
    pswpin = pswpout = 0
    for line in Path("/proc/vmstat").read_text().splitlines():
        if line.startswith("pswpin "):
            pswpin = int(line.split()[1])
        elif line.startswith("pswpout "):
            pswpout = int(line.split()[1])
    return pswpin, pswpout


def read_mem_avail_mib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 0


def query_gpu_free_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits", "-i", "0"],
        text=True,
    ).strip().splitlines()[0]
    free_mb, util = [int(x.strip()) for x in out.split(",")]
    return free_mb, util


def load_config(path: Path):
    cfg = json.loads(path.read_text())
    return cfg


def build_cmd(cfg, suite_name, out_json: Path, reps: int):
    ws = str(REPO_ROOT.parent)
    bin_raw = str(cfg["binary"]).replace("<WORKSPACE>", ws).replace("<HOME>", str(Path.home()))
    binary = Path(os.environ.get("BIN", bin_raw))
    if not binary.is_absolute():
        binary = (REPO_ROOT.parent / binary).resolve()
    model_raw = str(cfg["model"]).replace("<WORKSPACE>", ws).replace("<HOME>", str(Path.home()))
    model = os.environ.get("MODEL", model_raw)
    flags = [
        str(f).replace("<WORKSPACE>", ws).replace("<HOME>", str(Path.home()))
        for f in cfg.get("flags", [])
    ]
    cmd = [
        str(binary),
        "bench",
        "--model",
        model,
        "--gpu",
        "--backend",
        "cuda",
        "--device",
        "0",
        "--reps",
        str(reps),
        "--json-out",
        str(out_json),
    ]
    cmd.extend(SUITES[suite_name])
    cmd.extend(flags)
    return cmd


def run_one(cfg, suite_name, tag, reps=1, isolated_profile=True, extra_env=None):
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    CUBIN_CACHE.mkdir(parents=True, exist_ok=True)
    out_json = RUNS_DIR / f"{tag}.json"
    log_path = RUNS_DIR / f"{tag}.log"
    csv_path = RUNS_DIR / f"{tag}-gpu.csv"
    if out_json.exists() or log_path.exists():
        raise FileExistsError(f"Tag already exists: {tag}")

    ac_start, gov_start = read_sys_state()
    if ac_start != "1" or gov_start != "performance":
        raise RuntimeError(f"Unsafe environment state at start: AC={ac_start}, gov={gov_start}")
    free_mb, util = query_gpu_free_mib()
    if free_mb < 3300:
        raise RuntimeError(f"Insufficient free VRAM at start: {free_mb} MiB (util={util}%)")

    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = env.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    env["STRATA_CUBIN_CACHE_DIR"] = str(CUBIN_CACHE)
    env["STRATA_NO_UPDATE_CHECK"] = "1"
    if isolated_profile:
        prof_dir = RUNS_DIR / f"xdg_{tag}"
        prof_dir.mkdir(parents=True, exist_ok=True)
        env["XDG_CACHE_HOME"] = str(prof_dir)
    for k, v in cfg.get("env", {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    if extra_env:
        for k, v in extra_env.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = str(v)

    cmd = build_cmd(cfg, suite_name, out_json, reps)
    si0, so0 = read_vmstat_swap()
    t0 = datetime.datetime.now().astimezone().isoformat()
    smi_cmd = [
        "nvidia-smi",
        "--query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw",
        "--format=csv,noheader,nounits",
        "-l",
        "1",
    ]
    env_changed = False
    oom_guard = False
    with csv_path.open("w") as csv_f, log_path.open("w") as log_f:
        mon = subprocess.Popen(smi_cmd, stdout=csv_f, stderr=subprocess.DEVNULL)
        try:
            proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
            while proc.poll() is None:
                if read_mem_avail_mib() < 1024:
                    oom_guard = True
                    proc.terminate()
                    log_f.write("\n[harness] Watchdog terminated run: MemAvailable < 1024 MiB\n")
                    break
                if read_sys_state() != (ac_start, gov_start):
                    env_changed = True
                    proc.terminate()
                    log_f.write("\n[harness] Watchdog terminated run: power/governor changed\n")
                    break
                time.sleep(1.0)
            rc = proc.wait(timeout=30)
        finally:
            mon.terminate()
            mon.wait()

    si1, so1 = read_vmstat_swap()
    ac_end, gov_end = read_sys_state()
    if (ac_end, gov_end) != (ac_start, gov_start):
        env_changed = True

    peak_vram = max_temp = min_sm = None
    rows = []
    for line in csv_path.read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 6 and parts[1].isdigit():
            rows.append(parts)
    if rows:
        peak_vram = max(int(r[1]) for r in rows)
        max_temp = max(int(r[3]) for r in rows if r[3].isdigit())
        sms = [int(r[4]) for r in rows if r[4].isdigit() and int(r[2]) > 0]
        if sms:
            min_sm = min(sms)

    bench_data = json.loads(out_json.read_text()) if out_json.exists() else None
    rec = {
        "timestamp": t0,
        "tag": tag,
        "config": cfg["name"],
        "suite": suite_name,
        "exit_code": rc,
        "env_changed": env_changed,
        "oom_guard": oom_guard,
        "peak_vram_mib": peak_vram,
        "max_temp_c": max_temp,
        "min_active_sm_mhz": min_sm,
        "swap_pages_delta": {"si": si1 - si0, "so": so1 - so0},
        "command": cmd,
        "env_overrides": cfg.get("env", {}),
        "result": bench_data,
    }
    with LEDGER_PATH.open("a") as lf:
        lf.write(json.dumps(rec) + "\n")
    return rec


def bootstrap_ci(a_vals, b_vals):
    n = len(a_vals)
    assert len(b_vals) == n
    eff = 100.0 * (median(b_vals) / median(a_vals) - 1.0)
    if n <= 6:
        ratios = sorted(
            100.0 * (median(b_vals[i] for i in idx) / median(a_vals[i] for i in idx) - 1.0)
            for idx in itertools.product(range(n), repeat=n)
        )
    else:
        import random
        rng = random.Random(42)
        ratios = sorted(
            100.0 * (
                median(b_vals[i] for i in [rng.randrange(n) for _ in range(n)])
                / median(a_vals[i] for i in [rng.randrange(n) for _ in range(n)])
                - 1.0
            )
            for _ in range(20000)
        )
    lo = ratios[max(0, len(ratios) // 40)]
    hi = ratios[min(len(ratios) - 1, len(ratios) - 1 - len(ratios) // 40)]
    return median(a_vals), median(b_vals), eff, lo, hi


def extract_metrics(rec, suite_name):
    res = rec["result"]
    if not res or rec["exit_code"] != 0 or rec["env_changed"] or rec["oom_guard"]:
        raise RuntimeError(f"Invalid run {rec['tag']}: rc={rec['exit_code']} env_changed={rec['env_changed']}")
    if not res.get("results"):
        raise RuntimeError(f"Missing benchmark results for {rec['tag']}")
    out = {}
    for item in res["results"]:
        pp = item["pp"]
        out[f"pp{pp}_pf"] = item["prefill_tok_s"]["mean"]
        decode = item.get("decode_median") or item["decode_tok_s"]["mean"]
        if not math.isfinite(decode) or decode <= 0:
            raise RuntimeError(f"Invalid decode rate for {rec['tag']}")
        out[f"pp{pp}_dec"] = decode
    out["vram"] = rec["peak_vram_mib"] or 0
    out["hit_pct"] = res.get("expert", {}).get("hit_rate_pct", 0.0)
    out["resident"] = res.get("expert", {}).get("resident", 0)
    d = res.get("drafts", {})
    made, acc = d.get("made", 0), d.get("accepted", 0)
    out["draft_acc_pct"] = (100.0 * acc / made) if made > 0 else 0.0
    out["draft_made"] = made
    out["draft_acc"] = acc
    return out


def cmd_single(args):
    cfg = load_config(Path(args.config))
    extra_env = dict(item.split("=", 1) for item in args.env)
    suites = args.suites.split(",")
    for s in suites:
        if args.warmup:
            w_rec = run_one(cfg, s, f"{args.tag}-{s}-warmup", reps=1, isolated_profile=not args.shared_profile, extra_env=extra_env)
            print(f"[warmup] {w_rec['tag']} rc={w_rec['exit_code']} vram={w_rec['peak_vram_mib']} MiB", flush=True)
        recs = []
        for i in range(1, args.n + 1):
            rec = run_one(cfg, s, f"{args.tag}-{s}-{i}", reps=args.reps, isolated_profile=not args.shared_profile, extra_env=extra_env)
            m = extract_metrics(rec, s)
            recs.append(m)
            print(f"[{i}/{args.n}] {rec['tag']} {m} swap={rec['swap_pages_delta']}", flush=True)
        print(f"\n=== SUMMARY {cfg['name']} suite={s} (n={args.n}) ===", flush=True)
        for k in recs[0]:
            vals = [r[k] for r in recs]
            print(f"  {k:16s}: median={median(vals):.2f} [min={min(vals):.2f}, max={max(vals):.2f}]", flush=True)


def cmd_ab(args):
    ctrl = load_config(Path(args.control))
    cand = load_config(Path(args.candidate))
    suites = args.suites.split(",")
    regressions = []
    for s in suites:
        if args.warmup:
            run_one(ctrl, s, f"{args.tag}-{s}-warmup-ctrl", reps=1, isolated_profile=not args.shared_profile)
            run_one(cand, s, f"{args.tag}-{s}-warmup-cand", reps=1, isolated_profile=not args.shared_profile)
        c_runs, t_runs = [], []
        # Interleaved C_1, T_1, C_2, T_2, ..., C_N, T_N, C_{N+1} so every T_i is bracketed by controls
        for i in range(1, args.n + 1):
            cr = run_one(ctrl, s, f"{args.tag}-{s}-c{i}", reps=1, isolated_profile=not args.shared_profile)
            c_runs.append(extract_metrics(cr, s))
            tr = run_one(cand, s, f"{args.tag}-{s}-t{i}", reps=1, isolated_profile=not args.shared_profile)
            t_runs.append(extract_metrics(tr, s))
            print(f"[{s} pair {i}/{args.n}] ctrl={c_runs[-1]} | cand={t_runs[-1]}", flush=True)
        cr_last = run_one(ctrl, s, f"{args.tag}-{s}-c{args.n + 1}", reps=1, isolated_profile=not args.shared_profile)
        c_runs.append(extract_metrics(cr_last, s))
        print(f"[{s} end-ctrl {args.n + 1}] ctrl={c_runs[-1]}", flush=True)

        # Bracketed local control averages for paired comparison
        c_local = [
            {k: 0.5 * (c_runs[i][k] + c_runs[i + 1][k]) for k in c_runs[0]}
            for i in range(args.n)
        ]
        if args.max_decode_regression_pct is not None:
            for metric in t_runs[0]:
                if not metric.endswith("_dec"):
                    continue
                control = median(run[metric] for run in c_local)
                candidate = median(run[metric] for run in t_runs)
                if control <= 0 or candidate <= 0:
                    regressions.append(f"{s}/{metric}: invalid decode rate")
                elif candidate < control * (1 - args.max_decode_regression_pct / 100):
                    regressions.append(f"{s}/{metric}: {control:.2f} -> {candidate:.2f} tok/s")
        print(f"\n=== A/B SUMMARY {args.tag} suite={s} ({ctrl['name']} vs {cand['name']}, n={args.n}) ===", flush=True)
        for k in t_runs[0]:
            if k in ("vram", "resident", "draft_made", "draft_acc", "draft_acc_pct", "hit_pct"):
                c_med = median([r[k] for r in c_runs])
                t_med = median([r[k] for r in t_runs])
                print(f"  {k:16s}: ctrl_med={c_med:.2f} -> cand_med={t_med:.2f}", flush=True)
                continue
            ca = [r[k] for r in c_local]
            tb = [r[k] for r in t_runs]
            mc, mt, eff, lo, hi = bootstrap_ci(ca, tb)
            beats_both = sum(1 for i in range(args.n) if t_runs[i][k] > c_runs[i][k] and t_runs[i][k] > c_runs[i + 1][k])
            print(f"  {k:16s}: {mc:.2f} -> {mt:.2f} ({eff:+.2f}% [{lo:+.2f}%; {hi:+.2f}%]) | beats_neighbors={beats_both}/{args.n}", flush=True)
    if regressions:
        raise SystemExit("Decode regression: " + "; ".join(regressions))


def cmd_profile(args):
    cfg = load_config(Path(args.config))
    extra_env = dict(item.split("=", 1) for item in args.env)
    rec = run_one(cfg, args.suite, f"{args.tag}-{args.suite}-prof", reps=1, isolated_profile=not args.shared_profile, extra_env=extra_env)
    log_path = RUNS_DIR / f"{rec['tag']}.log"
    print(f"Profile run complete rc={rec['exit_code']} vram={rec['peak_vram_mib']} MiB log={log_path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("single")
    ps.add_argument("--config", required=True)
    ps.add_argument("--tag", required=True)
    ps.add_argument("--suites", default="default,code,prose")
    ps.add_argument("--n", type=int, default=6)
    ps.add_argument("--reps", type=int, default=1)
    ps.add_argument("--warmup", action="store_true")
    ps.add_argument("--shared-profile", action="store_true")
    ps.add_argument("--env", action="append", default=[])
    ps.set_defaults(func=cmd_single)

    pa = sub.add_parser("ab")
    pa.add_argument("--control", required=True)
    pa.add_argument("--candidate", required=True)
    pa.add_argument("--tag", required=True)
    pa.add_argument("--suites", default="code,prose")
    pa.add_argument("--n", type=int, default=6)
    pa.add_argument("--warmup", action="store_true")
    pa.add_argument("--shared-profile", action="store_true")
    pa.add_argument("--max-decode-regression-pct", type=float,
                    help="Exit nonzero if any decode median falls below the control by more than this percentage")
    pa.set_defaults(func=cmd_ab)

    pp = sub.add_parser("profile")
    pp.add_argument("--config", required=True)
    pp.add_argument("--tag", required=True)
    pp.add_argument("--suite", default="default")
    pp.add_argument("--shared-profile", action="store_true")
    pp.add_argument("--env", action="append", default=[])
    pp.set_defaults(func=cmd_profile)

    args = p.parse_args()
    if hasattr(args, "n") and args.n < 1:
        p.error("--n must be at least 1")
    if getattr(args, "max_decode_regression_pct", None) is not None:
        if not 0 <= args.max_decode_regression_pct < 100:
            p.error("--max-decode-regression-pct must be between 0 and 100")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with LOCK_PATH.open("a") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        args.func(args)
