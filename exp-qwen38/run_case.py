#!/usr/bin/env python3
import argparse, json, os, re, subprocess, sys, threading, time

def read_mem():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            info[k] = int(v.strip().split()[0]) // 1024  # MiB
    return info

def read_temp():
    temps = []
    base = "/sys/class/thermal"
    try:
        for d in sorted(os.listdir(base)):
            if not d.startswith("thermal_zone"): continue
            tpath = os.path.join(base, d, "type")
            vpath = os.path.join(base, d, "temp")
            try:
                t = open(tpath).read().strip()
                v = int(open(vpath).read().strip()) / 1000.0
                if "x86_pkg" in t or "TCPU" in t or "core" in t.lower():
                    temps.append((t, v))
            except Exception:
                pass
    except Exception:
        pass
    return temps

def read_igpu_freq():
    for p in ["/sys/class/drm/card0/gt_cur_freq_mhz", "/sys/class/drm/card1/gt_cur_freq_mhz"]:
        if os.path.exists(p):
            try:
                return int(open(p).read().strip())
            except Exception:
                pass
    return None

def read_proc_rss(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except Exception:
        pass
    return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--no-watchdog", action="store_true")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    prompt = open(args.prompt_file).read()
    full_cmd = cmd + ["--prompt", prompt, "-n", str(args.max_tokens), "--temp", "0", "--think", "false"]

    env = os.environ.copy()
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    m0 = read_mem()
    swap0 = m0.get("SwapTotal", 0) - m0.get("SwapFree", 0)
    stats = {
        "min_avail_mib": m0.get("MemAvailable", 0),
        "max_swap_mib": swap0,
        "peak_rss_mib": 0,
        "max_temp_c": 0.0,
        "max_igpu_mhz": 0,
        "watchdog_killed": False,
    }
    stop = threading.Event()
    t0 = time.monotonic()
    p = subprocess.Popen(full_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)

    def monitor():
        while not stop.is_set() and p.poll() is None:
            m = read_mem()
            avail = m.get("MemAvailable", 0)
            swap_used = m.get("SwapTotal", 0) - m.get("SwapFree", 0)
            swap_free = m.get("SwapFree", 0)
            rss = read_proc_rss(p.pid)
            stats["min_avail_mib"] = min(stats["min_avail_mib"], avail)
            stats["max_swap_mib"] = max(stats["max_swap_mib"], swap_used)
            stats["peak_rss_mib"] = max(stats["peak_rss_mib"], rss)
            for _, tc in read_temp():
                stats["max_temp_c"] = max(stats["max_temp_c"], tc)
            f = read_igpu_freq()
            if f:
                stats["max_igpu_mhz"] = max(stats["max_igpu_mhz"], f)
            if not args.no_watchdog and (avail < 800 and swap_free < 1000):
                stats["watchdog_killed"] = True
                p.terminate()
                time.sleep(1.0)
                if p.poll() is None:
                    p.kill()
                break
            time.sleep(0.25)

    th = threading.Thread(target=monitor, daemon=True)
    th.start()
    try:
        out, err = p.communicate(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        out, err = p.communicate()
        stats["timeout"] = True
    finally:
        stop.set()
        th.join(timeout=1.0)
    elapsed = time.monotonic() - t0
    m1 = read_mem()
    swap1 = m1.get("SwapTotal", 0) - m1.get("SwapFree", 0)

    res = {
        "name": args.name,
        "rc": p.returncode,
        "elapsed_s": round(elapsed, 2),
        "mem_avail_start_mib": m0.get("MemAvailable", 0),
        "mem_avail_min_mib": stats["min_avail_mib"],
        "mem_avail_end_mib": m1.get("MemAvailable", 0),
        "swap_start_mib": swap0,
        "swap_max_mib": stats["max_swap_mib"],
        "swap_delta_mib": stats["max_swap_mib"] - swap0,
        "peak_rss_mib": stats["peak_rss_mib"],
        "max_temp_c": round(stats["max_temp_c"], 1),
        "max_igpu_mhz": stats["max_igpu_mhz"],
        "watchdog_killed": stats["watchdog_killed"],
        "out_chars": len(out),
        "out_preview": out[:200],
        "stderr": err,
    }
    # Parse key metrics from stderr
    for line in err.splitlines():
        if "prefill:" in line or "tok/s" in line or "plan:" in line or "expert" in line or "draft" in line or "vulkan" in line or "worker" in line or "split" in line:
            print(f"[{args.name}] {line}")
    print(f"[{args.name}] rc={p.returncode} wall={elapsed:.2f}s rss_peak={stats['peak_rss_mib']}MiB "
          f"avail_min={stats['min_avail_mib']}MiB swap_delta={res['swap_delta_mib']:+d}MiB "
          f"temp_max={res['max_temp_c']}C igpu_max={res['max_igpu_mhz']}MHz out_chars={len(out)}")
    with open("/home/helton/git/RustingStrata/exp-qwen38/results.jsonl", "a") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    sys.exit(p.returncode if p.returncode is not None else 1)

if __name__ == "__main__":
    main()
