"""End-to-end: start the real HyperPod controller, let it launch llama-server,
then measure what it launched.

    python e2e_controller.py MODEL.gguf [--ngl 99] [--draft DRAFT.gguf] [--ctx 2048]

--ngl sets HYPERPOD_NGL (the pre-change behaviour when 99). Omit it to use the
controller's own choice. Prints one JSON object. Always kills the controller
and the llama-server it started.
"""
import argparse, json, os, subprocess, sys, time, urllib.request

CONTROLLER = r"D:\meta\hyperpod\controller"
LLAMA_SERVER = r"D:\hyper_model\llama.cpp\llama-server.exe"
CUDA_RT = r"D:\nuke\nukiee"
CTL_PORT, SRV_PORT = 18090, 18091
PROMPTS = ["Explain in three sentences why the sky is blue.",
           "What is 17 * 23? Show the steps, then give the final answer.",
           "List five practical differences between TCP and UDP."]


def call(url, body=None, timeout=300):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def kill_tree(p):
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ngl", default="")
    ap.add_argument("--draft", default="")
    ap.add_argument("--ctx", default="2048")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--timeout", type=int, default=240)
    a = ap.parse_args()

    exe = os.path.join(os.environ.get("TEMP", "."), "hp-ctl-e2e.exe")
    b = subprocess.run(["go", "build", "-o", exe, "."], cwd=CONTROLLER, capture_output=True, text=True)
    if b.returncode:
        print(json.dumps({"error": "build failed: " + b.stderr[-300:]})); return 1

    env = dict(os.environ)
    env["PATH"] = CUDA_RT + os.pathsep + env["PATH"]
    for k in ("HYPERPOD_NGL", "HYPERPOD_DRAFT_MODEL", "HYPERPOD_API_TOKEN", "HYPERPOD_RPC_WORKERS", "HYPERPOD_SMALL_MODEL"):
        env.pop(k, None)
    env.update({"HYPERPOD_CONTROLLER_ADDR": f"127.0.0.1:{CTL_PORT}", "HYPERPOD_LLAMA_SERVER": LLAMA_SERVER,
                "HYPERPOD_MODEL": a.model, "HYPERPOD_SERVER_PORT": str(SRV_PORT), "HYPERPOD_CTX": a.ctx})
    if a.ngl:
        env["HYPERPOD_NGL"] = a.ngl
    if a.draft:
        env["HYPERPOD_DRAFT_MODEL"] = a.draft

    logp = os.path.join(os.environ.get("TEMP", "."), "e2e-ctl.log")
    log = open(logp, "w", encoding="utf-8", errors="replace")
    ctl = subprocess.Popen([exe], stdout=log, stderr=subprocess.STDOUT, env=env)
    out = {"model": os.path.basename(a.model), "ngl_env": a.ngl or "(unset)", "draft": bool(a.draft), "ctx": a.ctx}
    try:
        t0 = time.time()
        while time.time() - t0 < 30:
            try:
                call(f"http://127.0.0.1:{CTL_PORT}/pipeline", timeout=2); break
            except Exception:
                time.sleep(0.5)
        # First /infer starts llama-server (no RPC workers configured) and waits.
        t1 = time.time()
        r = None
        while time.time() - t1 < a.timeout:
            r = call(f"http://127.0.0.1:{CTL_PORT}/infer", {"prompt": "Say hello.", "tier": "big", "n_predict": 8}, timeout=a.timeout)
            if r.get("ok"):
                break
            time.sleep(2)
        out["first_infer_ok"] = bool(r and r.get("ok"))
        out["load_to_first_answer_secs"] = round(time.time() - t1, 1)
        pipe = call(f"http://127.0.0.1:{CTL_PORT}/pipeline")
        p = pipe.get("pipeline", {})
        out["state"] = p.get("state"); out["strategy"] = p.get("scheduler_strategy"); out["offloaded"] = p.get("offloaded")
        out["devices"] = p.get("devices")
        if out["first_infer_ok"]:
            speeds = []; texts = []
            for pr in PROMPTS:
                x = call(f"http://127.0.0.1:{SRV_PORT}/v1/chat/completions",
                         {"messages": [{"role": "user", "content": pr}], "max_tokens": a.n, "temperature": 0,
                          "top_k": 1, "seed": 1, "cache_prompt": False})
                speeds.append(round(x["timings"]["predicted_per_second"], 2)); texts.append(x["choices"][0]["message"]["content"])
            out["decode_tps"] = speeds
            out["decode_tps_median"] = sorted(speeds)[len(speeds) // 2]
            out["gpu_used_mib"] = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                                     capture_output=True, text=True).stdout.strip())
    except Exception as e:
        out["error"] = repr(e)
    finally:
        kill_tree(ctl)
        log.close()
    txt = open(logp, encoding="utf-8", errors="replace").read()
    for line in txt.splitlines():
        if "local launch:" in line or "launched llama-server" in line:
            out.setdefault("log", []).append(line.split(" supervisor: ", 1)[-1][:300])
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
