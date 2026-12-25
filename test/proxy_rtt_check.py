"""Measure the real round-trip time through delay_proxy.py for a given setting.

The decode sweep relies on the proxy adding the delay it was asked for. This
checks that with 1-byte ping-pongs against a local echo server.

    python proxy_rtt_check.py 0 0.25 0.5 1 2 3 4 6 8
"""
import socket, statistics, subprocess, sys, threading, time, os

HERE = os.path.dirname(os.path.abspath(__file__))
ECHO, PROXY = 18951, 18952


def echo():
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", ECHO)); s.listen(4)
    while True:
        c, _ = s.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        def run(c=c):
            try:
                while True:
                    d = c.recv(65536)
                    if not d: break
                    c.sendall(d)
            except OSError: pass
        threading.Thread(target=run, daemon=True).start()


def rtt_us(port, n=300):
    c = socket.create_connection(("127.0.0.1", port)); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    xs = []
    for _ in range(n):
        t = time.perf_counter(); c.sendall(b"x"); c.recv(1); xs.append((time.perf_counter() - t) * 1e6)
    c.close()
    xs.sort()
    return statistics.median(xs), xs[int(len(xs) * 0.95)], xs[0]


threading.Thread(target=echo, daemon=True).start()
time.sleep(0.3)
base = rtt_us(ECHO)
print(f"direct loopback echo : median {base[0]/1000:7.3f} ms   p95 {base[1]/1000:7.3f}   min {base[2]/1000:7.3f}")
print(f"{'asked one-way':>14} {'asked RTT':>10} {'measured median RTT':>20} {'p95':>8} {'error vs asked':>15}")
for d in [float(x) for x in sys.argv[1:]] or [0, 1, 2, 4]:
    p = subprocess.Popen([sys.executable, os.path.join(HERE, "delay_proxy.py"), "--listen", str(PROXY),
                          "--target", f"127.0.0.1:{ECHO}", "--delay-ms", str(d)])
    time.sleep(0.8)
    try:
        med, p95, _ = rtt_us(PROXY, 300)
        asked = 2 * d
        print(f"{d:>11.2f} ms {asked:>8.2f} ms {med/1000:>17.3f} ms {p95/1000:>7.2f} {med/1000 - asked:>+13.3f} ms")
    finally:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
        time.sleep(0.3)
