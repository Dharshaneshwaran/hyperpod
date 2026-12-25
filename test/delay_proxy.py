"""TCP proxy that adds a fixed one-way delay (and optionally a bandwidth cap).

Sits between llama-server and ggml-rpc-server so a loopback link behaves like a
slower one. Lets the cost of link latency be measured on one machine, with the
real RPC code on both ends, instead of being inferred from a Wi-Fi run whose
latency nobody measured.

    python delay_proxy.py --listen 18700 --target 127.0.0.1:50052 --delay-ms 1.0

Each direction is handled separately. Data read at time t is released at
t + delay, in order. Waiting uses a hybrid sleep and spin so sub-millisecond
delays are accurate on Windows. --mbps caps throughput per direction.

Prints one line of JSON per second to stderr with bytes moved, so a run can show
how much data a token really moves.
"""
import argparse, json, socket, sys, threading, time, queue

SPIN_BELOW_S = 0.002  # spin for the last 2 ms; sleep() is not that precise on Windows


def wait_until(t):
    while True:
        remaining = t - time.perf_counter()
        if remaining <= 0:
            return
        if remaining > SPIN_BELOW_S:
            time.sleep(remaining - SPIN_BELOW_S)


class Pipe:
    def __init__(self, src, dst, delay_s, bytes_per_s, name, stats):
        self.src, self.dst, self.delay_s, self.bps, self.name, self.stats = src, dst, delay_s, bytes_per_s, name, stats
        self.q = queue.Queue()
        self.last_in = 0.0
        threading.Thread(target=self.reader, daemon=True).start()
        threading.Thread(target=self.writer, daemon=True).start()

    def reader(self):
        try:
            while True:
                data = self.src.recv(1 << 20)
                if not data:
                    break
                now = time.perf_counter()
                # Count turn-taking: a "flight" is a run of data in one direction with no
                # data going the other way in between. Each reply that follows a request
                # is one network round trip; a burst of back-to-back writes is one flight.
                self.stats[self.name + "_chunks"] = self.stats.get(self.name + "_chunks", 0) + 1
                flight = self.stats.setdefault("_flight", {"dir": None, "n": 0})
                if flight["dir"] != self.name:
                    flight["dir"] = self.name
                    flight["n"] += 1
                    self.stats["flights"] = flight["n"]
                # A bandwidth cap serialises: this chunk cannot finish before the previous one.
                self.q.put((now, data))
        except OSError:
            pass
        finally:
            self.q.put((None, None))

    def writer(self):
        link_free_at = 0.0
        try:
            while True:
                t_in, data = self.q.get()
                if t_in is None:
                    break
                start = max(t_in, link_free_at)
                tx = (len(data) / self.bps) if self.bps else 0.0
                link_free_at = start + tx
                wait_until(link_free_at + self.delay_s)
                self.dst.sendall(data)
                self.stats[self.name] += len(data)
        except OSError:
            pass
        finally:
            for s in (self.dst, self.src):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


def serve(listen_port, target, delay_s, bps, stats):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", listen_port))
    srv.listen(8)
    host, port = target.rsplit(":", 1)
    while True:
        c, _ = srv.accept()
        c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        u = socket.create_connection((host, int(port)))
        u.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        Pipe(c, u, delay_s, bps, "to_server", stats)
        Pipe(u, c, delay_s, bps, "to_client", stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listen", type=int, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--delay-ms", type=float, default=0.0, help="one-way delay added in each direction")
    ap.add_argument("--mbps", type=float, default=0.0, help="per-direction bandwidth cap in megabits/s (0 = none)")
    ap.add_argument("--stats-file", default="")
    a = ap.parse_args()
    stats = {"to_server": 0, "to_client": 0}
    if a.stats_file:
        def dump():
            while True:
                time.sleep(0.5)
                try:
                    with open(a.stats_file, "w") as f:
                        json.dump({k: v for k, v in stats.items() if not k.startswith("_")}, f)
                except OSError:
                    pass
        threading.Thread(target=dump, daemon=True).start()
    serve(a.listen, a.target, a.delay_ms / 1000.0, (a.mbps * 1e6 / 8) if a.mbps else 0.0, stats)


if __name__ == "__main__":
    sys.exit(main())
