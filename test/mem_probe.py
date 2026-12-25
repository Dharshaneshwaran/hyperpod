"""Load a model in llama-server and report where its memory actually went.

For each run it records, from llama.cpp's own log, the weights, KV cache and
compute buffers per device, plus the GPU memory the driver reports before and
after loading. It exists to compare HyperPod's fit estimate with reality.

    python mem_probe.py MODEL.gguf [--ctx 2048] [--ngl 99] [--extra "..."]

Prints one JSON object. Always kills the server it started.
"""
import argparse, json, os, re, subprocess, sys, time, urllib.request

LLAMA = r"D:\hyper_model\llama.cpp"
CUDA_RT = r"D:\nuke\nukiee"          # cudart64_12 / cublas64_12; PATH for this process only
PORT = 18931


def gpu_used_mib():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=20).stdout.strip().split(",")
    return int(out[0]), int(out[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--ngl", default="99")
    ap.add_argument("--extra", default="")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--keep-log", default="")
    a = ap.parse_args()

    env = dict(os.environ)
    env["PATH"] = CUDA_RT + os.pathsep + env["PATH"]
    used_before, total = gpu_used_mib()
    cmd = [os.path.join(LLAMA, "llama-server.exe"), "-m", a.model, "-c", str(a.ctx), "--host", "127.0.0.1", "--port", str(PORT), "-lv", "4",
           "--no-warmup"] + (["-ngl", str(a.ngl)] if a.ngl != "auto" else []) + (a.extra.split() if a.extra else [])
    log_path = a.keep_log or os.path.join(os.environ.get("TEMP", "."), "mem_probe.log")
    logf = open(log_path, "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    result = {"model": os.path.basename(a.model), "ctx": a.ctx, "ngl": str(a.ngl), "extra": a.extra,
              "gpu_total_mib": total, "gpu_used_before_mib": used_before}
    try:
        t0 = time.time()
        ready = False
        while time.time() - t0 < a.timeout:
            if p.poll() is not None:
                result["error"] = f"server exited with code {p.returncode}"
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(0.5)
        result["ready"] = ready
        result["load_secs"] = round(time.time() - t0, 1)
        if ready:
            time.sleep(1.0)
            result["gpu_used_after_mib"] = gpu_used_mib()[0]
            result["gpu_delta_mib"] = result["gpu_used_after_mib"] - used_before
    finally:
        p.kill()
        try:
            p.wait(timeout=15)
        except Exception:
            pass
        logf.close()

    text = open(log_path, encoding="utf-8", errors="replace").read()
    buf = {}
    for kind, pat in (("weights", r"load_tensors:\s+(\S+) model buffer size\s*=\s*([\d.]+) MiB"),
                      ("kv", r"llama_kv_cache:\s+(\S+) KV buffer size\s*=\s*([\d.]+) MiB"),
                      ("compute", r"(?:sched_reserve|llama_context):\s+(\S+) compute buffer size\s*=\s*([\d.]+) MiB")):
        # --fit builds the context twice (a dry run, then the real one) and logs
        # each, so keep the LAST value per device rather than summing the repeats.
        for dev, mib in re.findall(pat, text):
            buf.setdefault(kind, {})[dev] = float(mib)
    result["buffers_mib"] = buf
    gpu = {k: round(sum(v for d, v in dv.items() if re.fullmatch(r"CUDA\d+", d)), 1) for k, dv in buf.items()}
    result["gpu_buffers_mib"] = gpu
    result["gpu_buffers_total_mib"] = round(sum(gpu.values()), 1)
    m = re.search(r"offloaded (\d+/\d+) layers", text)
    result["offloaded"] = m.group(1) if m else None
    print(json.dumps(result))
    return 0 if result.get("ready") else 1


if __name__ == "__main__":
    sys.exit(main())

