"""Measure how link latency changes decode speed of a real llama.cpp RPC split.

Starts, all on this machine:
  ggml-rpc-server  (the remote device)
  delay_proxy.py   (optional; adds a fixed one-way delay and/or a bandwidth cap)
  llama-server     (--rpc through the proxy; model split across local GPU and the RPC device)
then decodes fixed prompts at temperature 0 and reports tokens/s and the bytes
that crossed the link. It kills everything it started.

    python rpc_latency_probe.py MODEL.gguf --delay-ms 1.0
    python rpc_latency_probe.py MODEL.gguf --no-proxy          # direct, no proxy
    python rpc_latency_probe.py MODEL.gguf --local-only        # no RPC at all

Prints one JSON object. Only for measuring: both "machines" share one GPU, so the
absolute speed is not what two laptops give; the CHANGE with delay is the result.
"""
import argparse, json, os, subprocess, sys, time, urllib.request

LLAMA = r"D:\hyper_model\llama.cpp"
CUDA_RT = r"D:\nuke\nukiee"
HERE = os.path.dirname(os.path.abspath(__file__))
SRV_PORT, RPC_PORT, PROXY_PORT = 18941, 18942, 18943
PROMPTS = ["Write a long, detailed essay about the history of computer networking. Do not stop early.",
           "Write a long, detailed explanation of how a compiler works, step by step. Do not stop early.",
           "Write a long story about a lighthouse keeper and a storm. Do not stop early."]


def post(url, body, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def kill_tree(p):
    if p and p.poll() is None:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)


def wait_http(url, procs, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        for p in procs:
            if p.poll() is not None:
                return False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.4)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--delay-ms", type=float, default=0.0, help="one-way delay added by the proxy")
    ap.add_argument("--mbps", type=float, default=0.0)
    ap.add_argument("--no-proxy", action="store_true")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--split", default="1,1", help="--tensor-split: RPC device first, then local GPU")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=150)
    ap.add_argument("--extra", default="", help="extra llama-server args")
    a = ap.parse_args()

    env = dict(os.environ)
    env["PATH"] = CUDA_RT + os.pathsep + env["PATH"]
    tmp = os.environ.get("TEMP", ".")
    stats_file = os.path.join(tmp, "delay_stats.json")
    if os.path.exists(stats_file):
        os.remove(stats_file)
    procs, logs = [], []
    out = {"model": os.path.basename(a.model), "mode": "local" if a.local_only else ("direct" if a.no_proxy else "proxy"),
           "delay_ms_one_way": a.delay_ms, "rtt_ms": round(2 * a.delay_ms, 3), "mbps": a.mbps, "split": a.split}
    try:
        def start(args, name):
            lf = open(os.path.join(tmp, f"rpcprobe-{name}.log"), "w", encoding="utf-8", errors="replace")
            logs.append(lf)
            p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT, env=env)
            procs.append(p)
            return p

        rpc_endpoint = None
        if not a.local_only:
            start([os.path.join(LLAMA, "rpc-server.exe"), "-H", "127.0.0.1", "-p", str(RPC_PORT), "-d", "CUDA0"], "rpc")
            time.sleep(2.0)
            rpc_endpoint = f"127.0.0.1:{RPC_PORT}"
            if not a.no_proxy:
                start([sys.executable, os.path.join(HERE, "delay_proxy.py"), "--listen", str(PROXY_PORT),
                       "--target", rpc_endpoint, "--delay-ms", str(a.delay_ms), "--mbps", str(a.mbps),
                       "--stats-file", stats_file], "proxy")
                time.sleep(1.0)
                rpc_endpoint = f"127.0.0.1:{PROXY_PORT}"

        cmd = [os.path.join(LLAMA, "llama-server.exe"), "-m", a.model, "-c", str(a.ctx), "-ngl", "99", "-ub", "256",
               "--host", "127.0.0.1", "--port", str(SRV_PORT), "--no-warmup", "--parallel", "1", "-fit", "off"]
        if rpc_endpoint:
            cmd += ["--rpc", rpc_endpoint, "--tensor-split", a.split]
        if a.extra:
            cmd += a.extra.split()
        srv = start(cmd, "server")
        if not wait_http(f"http://127.0.0.1:{SRV_PORT}/health", procs, a.timeout):
            out["error"] = "server did not become ready"
            print(json.dumps(out)); return 1

        # warm up once (first request pays one-time costs), then measure
        post(f"http://127.0.0.1:{SRV_PORT}/v1/chat/completions",
             {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8, "temperature": 0, "cache_prompt": False})
        base = {"to_server": 0, "to_client": 0}
        if not a.local_only and not a.no_proxy:
            for _ in range(20):
                time.sleep(0.4)
                if os.path.exists(stats_file):
                    try:
                        base = json.load(open(stats_file))
                        break
                    except ValueError:
                        pass
        speeds, toks = [], []
        for pr in PROMPTS:
            r = post(f"http://127.0.0.1:{SRV_PORT}/v1/chat/completions",
                     {"messages": [{"role": "user", "content": pr}], "max_tokens": a.n, "temperature": 0, "top_k": 1,
                      "seed": 1, "cache_prompt": False})
            speeds.append(round(r["timings"]["predicted_per_second"], 3))
            toks.append(r["usage"]["completion_tokens"])
        out["decode_tps"] = speeds
        out["decode_tps_median"] = sorted(speeds)[len(speeds) // 2]
        out["ms_per_token_median"] = round(1000.0 / out["decode_tps_median"], 2)
        out["tokens_generated"] = toks
        if os.path.exists(stats_file):
            time.sleep(1.0)
            s = json.load(open(stats_file))
            moved_up = s["to_server"] - base["to_server"]
            moved_down = s["to_client"] - base["to_client"]
            # includes the three prompts' prefill, so treat per-token figures as upper bounds
            n_tok = max(1, sum(toks))
            out["bytes_to_server"], out["bytes_to_client"] = moved_up, moved_down
            out["flights"] = s.get("flights", 0) - base.get("flights", 0)
            out["flights_per_token_upper_bound"] = round(out["flights"] / n_tok, 2)
            out["bytes_per_token_total_upper_bound"] = round((moved_up + moved_down) / n_tok)
    except Exception as e:
        out["error"] = repr(e)
    finally:
        for p in reversed(procs):
            kill_tree(p)
        for lf in logs:
            lf.close()
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
