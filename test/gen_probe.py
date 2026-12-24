"""Run fixed prompts through llama-server at temperature 0 and report outputs + speed.

Used to check that a memory or speed option does not change what the model
says: run the same prompts under two configurations and compare the hashes.

    python gen_probe.py MODEL.gguf --extra "-ub 64" [--n 160] [--label name]

Prints one JSON object per run: per-prompt sha256 of the generated text, the
text itself, and llama-server's own timings (prompt and decode tokens/s).
"""
import argparse, hashlib, json, os, subprocess, sys, time, urllib.request

LLAMA = r"D:\hyper_model\llama.cpp"
CUDA_RT = r"D:\nuke\nukiee"          # cudart64_12 / cublas64_12; PATH for this process only
PORT = 18932

# Varied on purpose: prose, code, arithmetic, a long-context summary, a list.
PROMPTS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring.",
    "What is 17 * 23? Show the steps, then give the final answer.",
    "List five practical differences between TCP and UDP.",
    "Summarize the plot of Romeo and Juliet in about 80 words.",
    "Translate to French: 'The server restarted after the worker disappeared, and the request completed.'",
]


def post(path, body, timeout=300):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--extra", default="")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--ngl", default="99")
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--label", default="")
    ap.add_argument("--timeout", type=int, default=180)
    a = ap.parse_args()

    env = dict(os.environ)
    env["PATH"] = CUDA_RT + os.pathsep + env["PATH"]
    cmd = [os.path.join(LLAMA, "llama-server.exe"), "-m", a.model, "-c", str(a.ctx),
           "--host", "127.0.0.1", "--port", str(PORT), "--no-warmup", "--parallel", "1"] + (["-ngl", str(a.ngl)] if a.ngl != "auto" else []) + (a.extra.split() if a.extra else [])
    log = open(os.path.join(os.environ.get("TEMP", "."), "gen_probe.log"), "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    out = {"label": a.label, "model": os.path.basename(a.model), "extra": a.extra, "ctx": a.ctx, "n_predict": a.n}
    try:
        t0 = time.time()
        while True:
            if p.poll() is not None:
                out["error"] = f"server exited with code {p.returncode}"
                print(json.dumps(out)); return 1
            if time.time() - t0 > a.timeout:
                out["error"] = "server not ready in time"
                print(json.dumps(out)); return 1
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.5)
        results = []
        for prompt in PROMPTS:
            r = post("/v1/chat/completions", {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": a.n, "temperature": 0, "top_k": 1, "seed": 1,
                "cache_prompt": False})
            text = r["choices"][0]["message"]["content"]
            t = r.get("timings", {})
            results.append({"prompt": prompt, "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
                            "text": text, "tokens": r["usage"]["completion_tokens"],
                            "prompt_tps": round(t.get("prompt_per_second", 0), 1),
                            "decode_tps": round(t.get("predicted_per_second", 0), 2),
                            "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")})
        out["results"] = results
        dts = sorted(x["decode_tps"] for x in results)
        out["decode_tps_median"] = dts[len(dts) // 2]
        out["decode_tps_mean"] = round(sum(dts) / len(dts), 2)
        dn = sum(x["draft_n"] or 0 for x in results); da = sum(x["draft_accepted"] or 0 for x in results)
        if dn:
            out["draft_acceptance"] = round(da / dn, 3)
    finally:
        p.kill()
        try:
            p.wait(timeout=15)
        except Exception:
            pass
        log.close()
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

