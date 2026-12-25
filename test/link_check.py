"""Measure the latency of each network path to a HyperPod worker and say what it implies.

Run it on the controller laptop, once per address the worker can be reached at
(Wi-Fi, cable). It times TCP connects to the worker's HTTP port, which is the
same measurement the controller uses to choose a path, and prints the expected
cost per token of a split model across that link.

    python link_check.py 192.168.1.19 169.254.10.2 --port 9100

The prediction comes from a fit measured with the real llama.cpp RPC code on both
ends and a delay proxy between them (test/rpc_latency_probe.py):

    ms/token = 14.1 + 3.16 x round_trip_ms        3B model, one remote device, R^2 0.988

Read it with these limits:
  * The 14.1 ms is the compute of that test (one RTX 3050 doing both halves). Your
    machines differ, so treat the NUMBER as an estimate and the SLOPE as the
    finding: each round-trip millisecond costs about 3.2 ms per token, because a
    token needs about three sequential round trips.
  * It was measured for one remote device. A second remote device added its own
    round trips (19.0 -> 23.4 ms/token at 1.2 ms RTT, 31.4 -> 51.6 at 2.3 ms).
  * TCP connect time is one round trip. It is a good proxy for the RPC path, but
    it is not the RPC protocol itself.
"""
import argparse, socket, statistics, sys, threading, time

BASE_MS, SLOPE = 14.1, 3.16


def connect_ms(host, port, tries, timeout):
    xs = []
    for _ in range(tries):
        # A plain connect to a literal IPv4 address. socket.create_connection() resolves the
        # name and tries each address family first, which measured about 10 ms of overhead on
        # loopback and would have swamped a sub-millisecond cable.
        # No socket timeout: on Windows settimeout() makes connect() wait on select(), which
        # wakes on the ~15 ms timer tick and measured an 11 ms median on loopback. A blocking
        # connect measured 0.1-0.3 ms. Reachability is decided in a thread with a deadline.
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        box = {}
        def attempt(s=s, box=box):
            t = time.perf_counter()
            try:
                s.connect((host, port))
                box["ms"] = (time.perf_counter() - t) * 1000.0
            except OSError:
                box["err"] = True
        th = threading.Thread(target=attempt, daemon=True)
        th.start()
        th.join(timeout)
        if "ms" in box:
            xs.append(box["ms"])
        s.close()
        time.sleep(0.02)
    return xs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hosts", nargs="+")
    ap.add_argument("--port", type=int, default=9100, help="the worker's HTTP port (default 9100)")
    ap.add_argument("--tries", type=int, default=40)
    ap.add_argument("--timeout", type=float, default=0.5)
    a = ap.parse_args()

    print(f"TCP connect time to port {a.port}, {a.tries} tries each (minimum is the best estimate of the path itself)\n")
    print(f"{'host':<18} {'answered':>9} {'min ms':>8} {'median ms':>10} {'p95 ms':>8}   {'expected ms/token':>18} {'tok/s':>7}")
    results = []
    for h in a.hosts:
        xs = connect_ms(h, a.port, a.tries, a.timeout)
        if not xs:
            print(f"{h:<18} {'0/' + str(a.tries):>9}   no answer: not reachable on this path, or the worker is not running")
            continue
        xs.sort()
        lo, med, p95 = xs[0], statistics.median(xs), xs[int(len(xs) * 0.95) - 1] if len(xs) > 1 else xs[0]
        ms_tok = BASE_MS + SLOPE * med
        results.append((h, med))
        print(f"{h:<18} {len(xs):>4}/{a.tries:<4} {lo:>8.2f} {med:>10.2f} {p95:>8.2f}   {ms_tok:>18.1f} {1000/ms_tok:>7.1f}")
    if len(results) >= 2:
        results.sort(key=lambda r: r[1])
        best, worst = results[0], results[-1]
        print(f"\nFastest path: {best[0]} ({best[1]:.2f} ms). Slowest listed: {worst[0]} ({worst[1]:.2f} ms).")
        print(f"On this model each token would cost about {SLOPE*(worst[1]-best[1]):.1f} ms less over the fastest path.")
    print("\nThe expected speeds are an estimate from a loopback measurement, not a result for your hardware.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
