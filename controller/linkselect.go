// HyperPod Controller — choose the fastest network path to a worker.
//
// Why this exists
//
// Measured with the real llama.cpp RPC code on both ends (test/rpc_latency_probe.py),
// a split model needs about three sequential network round trips per generated
// token, and moves only about 96 KB per token. So the speed of a split is set by
// the link's latency, not its bandwidth:
//
//	ms/token = 14.1 + 3.16 x round-trip-ms      (3B model, R^2 0.988, 0.3-16 ms)
//
// A cable between two laptops is therefore worth having, but only if HyperPod
// actually sends the RPC traffic over it. Until now it could not: a worker's
// discovery broadcast leaves on one interface (the default route, normally
// Wi-Fi), and the controller replaced whatever RPC address the worker advertised
// with that broadcast's source address. A worker that advertised its cable
// address was silently moved back to Wi-Fi within three seconds.
//
// What this does
//
// When a worker can be reached at more than one address, the controller times a
// TCP connect to each and uses the lowest. The candidates are the host the
// worker advertised and the host its broadcast came from.
//
// It times the worker's HTTP port, not the RPC port: ggml-rpc-server serves one
// client at a time, and the supervisor already avoids connecting to it while a
// model is loaded. Both ports sit on the same address, so the same interface and
// cable carry both. It never blocks discovery: a worker is registered at once
// with the previous behaviour, measured in the background, and the decision is
// cached.
//
// What it does not do
//
// It does not create a network link. Both machines must already be able to reach
// each other on the faster path. It only measures IPv4 hosts on private,
// link-local or CGNAT ranges, so a worker cannot make the controller probe an
// arbitrary public address.

package main

import (
	"log"
	"net"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	// linkProbeTries is how many connects are timed per candidate. The minimum is
	// used: noise only ever adds time, so the smallest sample is the best
	// estimate of the path itself.
	linkProbeTries = 3
	// linkProbeTimeout bounds one connect to a candidate that does not answer.
	linkProbeTimeout = 400 * time.Millisecond
	// linkTieMargin: a candidate must be this much faster to displace an earlier
	// one in the list. The worker's own advertised address is listed first, so on
	// a tie the worker's choice stands.
	linkTieMargin = 150 * time.Microsecond
	// linkRecheckAfter is how long a decision is kept before it is measured
	// again, so a cable that is plugged in later is noticed.
	linkRecheckAfter = 5 * time.Minute
)

// linkMeasure times one connect to host on the worker's HTTP port. ok is false
// when nothing answered. It is a variable so tests can supply latencies.
var linkMeasure = tcpConnectTime

// tcpConnectTime returns the fastest of linkProbeTries TCP connects to host:port.
func tcpConnectTime(host, port string) (time.Duration, bool) {
	best := time.Duration(0)
	got := false
	for i := 0; i < linkProbeTries; i++ {
		start := time.Now()
		conn, err := net.DialTimeout("tcp", net.JoinHostPort(host, port), linkProbeTimeout)
		elapsed := time.Since(start)
		if err != nil {
			continue
		}
		_ = conn.Close()
		if !got || elapsed < best {
			best, got = elapsed, true
		}
	}
	return best, got
}

// isLinkHost reports whether ip is on a range where probing a worker is
// reasonable: private (RFC 1918), link-local (169.254/16, what a direct cable
// gets), or CGNAT 100.64/10 (Tailscale and similar overlays).
func isLinkHost(ip net.IP) bool {
	v4 := ip.To4()
	if v4 == nil {
		return false
	}
	if v4.IsPrivate() || v4.IsLinkLocalUnicast() {
		return true
	}
	return v4[0] == 100 && v4[1]&0xC0 == 64
}

// linkCandidates lists the distinct IPv4 hosts a worker may be reached at, best
// guess first: what the worker advertised for RPC, what it advertised as its
// address, then the address its broadcast came from. The observed source is
// always kept (the controller already knows it reaches it); advertised hosts are
// kept only when they pass isLinkHost.
func linkCandidates(advertisedRPCHost, advertisedAddrHost, srcHost string) []string {
	var out []string
	seen := map[string]bool{}
	add := func(host string, alwaysOK bool) {
		ip := net.ParseIP(strings.TrimSpace(host))
		if ip == nil || ip.To4() == nil || ip.IsUnspecified() {
			return
		}
		key := ip.To4().String()
		if seen[key] {
			return
		}
		if !alwaysOK && !isLinkHost(ip) {
			return
		}
		seen[key] = true
		out = append(out, key)
	}
	add(advertisedRPCHost, false)
	add(advertisedAddrHost, false)
	add(srcHost, true)
	return out
}

// pickFastestHost times each candidate and returns the quickest. Earlier
// candidates win ties within linkTieMargin. ok is false when none answered, in
// which case the caller keeps its previous behaviour.
func pickFastestHost(candidates []string, port string, measure func(host, port string) (time.Duration, bool)) (host string, rtts map[string]time.Duration, ok bool) {
	rtts = map[string]time.Duration{}
	best := time.Duration(0)
	for _, c := range candidates {
		d, answered := measure(c, port)
		if !answered {
			continue
		}
		rtts[c] = d
		if !ok || d+linkTieMargin < best {
			host, best, ok = c, d, true
		}
	}
	return host, rtts, ok
}

// linkDecision is a remembered choice for one worker.
type linkDecision struct {
	candidates string // the candidate list it was made for
	host       string
	rtts       map[string]time.Duration
	at         time.Time
	pending    bool // a measurement is already running
}

// linkBook remembers the choice per worker, so discovery (which re-announces
// every three seconds) neither re-measures nor flips the address.
type linkBook struct {
	mu sync.Mutex
	by map[string]*linkDecision
}

var linkDecisions = &linkBook{by: map[string]*linkDecision{}}

// resolve returns the host to use for workerID, and starts a background
// measurement when there is no current decision for this candidate list.
// onDecided is called (from that goroutine) with the new host and the measured
// times. It returns "" when no decision exists yet.
func (b *linkBook) resolve(workerID string, candidates []string, port string, now time.Time, onDecided func(host string, rtts map[string]time.Duration)) string {
	if len(candidates) < 2 {
		return "" // nothing to choose between
	}
	key := strings.Join(candidates, ",")
	b.mu.Lock()
	d := b.by[workerID]
	if d != nil && d.candidates == key && !d.pending && now.Sub(d.at) < linkRecheckAfter {
		host := d.host
		b.mu.Unlock()
		return host
	}
	previous := ""
	if d != nil && d.candidates == key {
		previous = d.host // keep using the last decision while re-measuring
	}
	if d != nil && d.pending {
		b.mu.Unlock()
		return previous
	}
	if d == nil {
		d = &linkDecision{}
		b.by[workerID] = d
	}
	d.pending = true
	d.candidates = key
	b.mu.Unlock()

	go func() {
		host, rtts, ok := pickFastestHost(candidates, port, linkMeasure)
		b.mu.Lock()
		d.pending = false
		d.at = time.Now()
		if ok {
			d.host, d.rtts = host, rtts
		} else {
			d.host, d.rtts = "", nil
		}
		b.mu.Unlock()
		if ok && onDecided != nil {
			onDecided(host, rtts)
		}
	}()
	return previous
}

// formatRTTs renders measured times for a log line, fastest first.
func formatRTTs(rtts map[string]time.Duration) string {
	hosts := make([]string, 0, len(rtts))
	for h := range rtts {
		hosts = append(hosts, h)
	}
	sort.Slice(hosts, func(i, j int) bool { return rtts[hosts[i]] < rtts[hosts[j]] })
	parts := make([]string, len(hosts))
	for i, h := range hosts {
		parts[i] = h + " " + rtts[h].Round(10*time.Microsecond).String()
	}
	return strings.Join(parts, ", ")
}

// hostOf returns the host of "http://host:port", "host:port" or a bare host.
func hostOf(s string) string {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(strings.TrimPrefix(s, "http://"), "https://")
	if i := strings.IndexByte(s, '/'); i >= 0 {
		s = s[:i]
	}
	if h, _, err := net.SplitHostPort(s); err == nil {
		return h
	}
	return s
}

// portOf returns the port of "http://host:port" or "host:port", or def.
func portOf(s, def string) string {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(strings.TrimPrefix(s, "http://"), "https://")
	if i := strings.IndexByte(s, '/'); i >= 0 {
		s = s[:i]
	}
	if _, p, err := net.SplitHostPort(s); err == nil && p != "" {
		return p
	}
	return def
}

// workerHTTPPort is where a worker's HTTP server listens when it says nothing.
const workerHTTPPort = "9100"

// chooseRPCAddr decides which address to give the scheduler for a worker's RPC
// server when the worker can be reached on more than one. It returns ok=false
// to mean "use the address the older logic chose".
//
// The first announcement from a worker has no measurement yet, so it returns
// false and starts one in the background. When that finishes, the registry entry
// is updated at once, and later announcements reuse the stored choice.
func (s *server) chooseRPCAddr(workerID, advertisedRPC, advertisedAddr, reportedPort, srcHost string) (string, bool) {
	candidates := linkCandidates(hostOf(advertisedRPC), hostOf(advertisedAddr), srcHost)
	rpcPort := reportedPort
	if rpcPort == "" {
		rpcPort = portOf(advertisedRPC, defaultRPCPort)
	}
	httpPort := portOf(advertisedAddr, workerHTTPPort)

	host := linkDecisions.resolve(workerID, candidates, httpPort, time.Now(), func(host string, rtts map[string]time.Duration) {
		addr := net.JoinHostPort(host, rpcPort)
		s.reg.setRPCAddr(workerID, addr)
		log.Printf("link: worker %q reached at %s; using %s for RPC", workerID, formatRTTs(rtts), addr)
	})
	if host == "" {
		return "", false
	}
	return net.JoinHostPort(host, rpcPort), true
}
