package main

import (
	"net"
	"sync"
	"testing"
	"time"
)

func TestIsLinkHost(t *testing.T) {
	for ip, want := range map[string]bool{
		"192.168.1.20":    true, // home network
		"10.0.0.5":        true, // RFC 1918
		"172.16.4.1":      true,
		"172.32.0.1":      false, // just outside 172.16/12
		"169.254.205.255": true,  // what a direct Thunderbolt/Ethernet cable gets
		"100.64.0.7":      true,  // CGNAT / Tailscale
		"100.127.255.1":   true,
		"100.128.0.1":     false, // just outside 100.64/10
		"8.8.8.8":         false, // public: never probe
		"127.0.0.1":       false, // loopback is not a link to another machine
		"::1":             false,
		"fe80::1":         false, // IPv6 is not handled
	} {
		if got := isLinkHost(net.ParseIP(ip)); got != want {
			t.Errorf("isLinkHost(%s) = %v, want %v", ip, got, want)
		}
	}
}

func TestLinkCandidatesOrderDedupeAndFilter(t *testing.T) {
	got := linkCandidates("169.254.10.2", "192.168.1.19", "192.168.1.19")
	if len(got) != 2 || got[0] != "169.254.10.2" || got[1] != "192.168.1.19" {
		t.Fatalf("advertised first, duplicates removed: %v", got)
	}
	// An advertised public address is dropped; the observed source is kept.
	got = linkCandidates("8.8.8.8", "1.2.3.4", "192.168.1.19")
	if len(got) != 1 || got[0] != "192.168.1.19" {
		t.Fatalf("public advertised hosts must not be probed: %v", got)
	}
	// The observed source is trusted even if it is not in a private range.
	got = linkCandidates("", "", "203.0.113.9")
	if len(got) != 1 || got[0] != "203.0.113.9" {
		t.Fatalf("source must always be kept: %v", got)
	}
	// Garbage and IPv6 and unspecified are ignored.
	got = linkCandidates("not-an-ip", "::1", "0.0.0.0")
	if len(got) != 0 {
		t.Fatalf("expected nothing usable, got %v", got)
	}
}

func fakeMeasure(times map[string]time.Duration) func(host, port string) (time.Duration, bool) {
	return func(host, port string) (time.Duration, bool) {
		d, ok := times[host]
		return d, ok
	}
}

func TestPickFastestHost(t *testing.T) {
	cands := []string{"169.254.10.2", "192.168.1.19"}

	// The cable is much faster than Wi-Fi: it wins even though it is listed first anyway.
	h, rtts, ok := pickFastestHost(cands, "9100", fakeMeasure(map[string]time.Duration{
		"169.254.10.2": 300 * time.Microsecond, "192.168.1.19": 3 * time.Millisecond}))
	if !ok || h != "169.254.10.2" || len(rtts) != 2 {
		t.Fatalf("got %q %v %v", h, rtts, ok)
	}

	// The listed-first address is slower: the faster later one wins.
	h, _, _ = pickFastestHost([]string{"192.168.1.19", "169.254.10.2"}, "9100", fakeMeasure(map[string]time.Duration{
		"169.254.10.2": 300 * time.Microsecond, "192.168.1.19": 3 * time.Millisecond}))
	if h != "169.254.10.2" {
		t.Fatalf("the faster address must win regardless of order, got %s", h)
	}

	// Within the tie margin the earlier candidate (the worker's own choice) stands.
	h, _, _ = pickFastestHost(cands, "9100", fakeMeasure(map[string]time.Duration{
		"169.254.10.2": 500 * time.Microsecond, "192.168.1.19": 450 * time.Microsecond}))
	if h != "169.254.10.2" {
		t.Fatalf("a near tie should keep the first candidate, got %s", h)
	}

	// A candidate that does not answer is skipped.
	h, rtts, ok = pickFastestHost(cands, "9100", fakeMeasure(map[string]time.Duration{"192.168.1.19": 2 * time.Millisecond}))
	if !ok || h != "192.168.1.19" || len(rtts) != 1 {
		t.Fatalf("unreachable cable must fall back to Wi-Fi: %q %v %v", h, rtts, ok)
	}

	// Nothing answers: no decision.
	if _, _, ok = pickFastestHost(cands, "9100", fakeMeasure(nil)); ok {
		t.Fatal("no candidate answered, so no decision should be made")
	}
}

// waitFor polls until cond is true, failing the test after a second.
func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	for i := 0; i < 200; i++ {
		if cond() {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func TestLinkBookMeasuresOnceInTheBackgroundAndRemembers(t *testing.T) {
	old := linkMeasure
	defer func() { linkMeasure = old }()
	var mu sync.Mutex
	calls := 0
	linkMeasure = func(host, port string) (time.Duration, bool) {
		mu.Lock()
		calls++
		mu.Unlock()
		if host == "169.254.10.2" {
			return 300 * time.Microsecond, true
		}
		return 3 * time.Millisecond, true
	}
	book := &linkBook{by: map[string]*linkDecision{}}
	cands := []string{"169.254.10.2", "192.168.1.19"}
	decided := make(chan string, 4)

	now := time.Now()
	if got := book.resolve("w", cands, "9100", now, func(h string, _ map[string]time.Duration) { decided <- h }); got != "" {
		t.Fatalf("the first call has no measurement yet, got %q", got)
	}
	select {
	case h := <-decided:
		if h != "169.254.10.2" {
			t.Fatalf("decided %q", h)
		}
	case <-time.After(time.Second):
		t.Fatal("no decision reported")
	}
	waitFor(t, "decision to be stored", func() bool { return book.resolve("w", cands, "9100", now, nil) != "" })
	if got := book.resolve("w", cands, "9100", now, nil); got != "169.254.10.2" {
		t.Fatalf("later announcements must reuse the decision, got %q", got)
	}
	mu.Lock()
	first := calls
	mu.Unlock()
	for i := 0; i < 20; i++ {
		book.resolve("w", cands, "9100", now.Add(time.Second), nil)
	}
	mu.Lock()
	if calls != first {
		t.Fatalf("a cached decision must not re-measure: %d then %d calls", first, calls)
	}
	mu.Unlock()
}

func TestLinkBookRemeasuresWhenCandidatesChangeOrAfterTheInterval(t *testing.T) {
	old := linkMeasure
	defer func() { linkMeasure = old }()
	cable := false
	var mu sync.Mutex
	linkMeasure = func(host, port string) (time.Duration, bool) {
		mu.Lock()
		defer mu.Unlock()
		if host == "169.254.10.2" {
			return 300 * time.Microsecond, cable
		}
		return 3 * time.Millisecond, true
	}
	book := &linkBook{by: map[string]*linkDecision{}}
	cands := []string{"169.254.10.2", "192.168.1.19"}
	start := time.Now()

	// Cable not plugged in yet: Wi-Fi is chosen.
	book.resolve("w", cands, "9100", start, nil)
	waitFor(t, "wifi decision", func() bool { return book.resolve("w", cands, "9100", start, nil) == "192.168.1.19" })

	// The cable is plugged in. Inside the interval the old choice stands...
	mu.Lock()
	cable = true
	mu.Unlock()
	if got := book.resolve("w", cands, "9100", start.Add(time.Minute), nil); got != "192.168.1.19" {
		t.Fatalf("inside the recheck interval the decision must not change, got %q", got)
	}
	// ...and after it, the cable is noticed, with the old choice used meanwhile.
	late := start.Add(linkRecheckAfter + time.Second)
	if got := book.resolve("w", cands, "9100", late, nil); got != "192.168.1.19" {
		t.Fatalf("while re-measuring, keep the previous decision: %q", got)
	}
	waitFor(t, "cable decision", func() bool { return book.resolve("w", cands, "9100", late, nil) == "169.254.10.2" })

	// A different candidate list is a different question and is measured afresh.
	other := []string{"10.0.0.2", "192.168.1.19"}
	if got := book.resolve("w", other, "9100", late, nil); got != "" {
		t.Fatalf("a new candidate list has no decision yet, got %q", got)
	}
}

func TestLinkBookIgnoresSingleCandidates(t *testing.T) {
	book := &linkBook{by: map[string]*linkDecision{}}
	if got := book.resolve("w", []string{"192.168.1.19"}, "9100", time.Now(), nil); got != "" {
		t.Fatalf("nothing to choose between: %q", got)
	}
	if len(book.by) != 0 {
		t.Fatal("no state should be kept for a single candidate")
	}
}

func TestHostAndPortHelpers(t *testing.T) {
	for in, host := range map[string]string{
		"http://192.168.1.19:9100": "192.168.1.19",
		"192.168.1.19:50052":       "192.168.1.19",
		"169.254.10.2":             "169.254.10.2",
		"http://10.0.0.1:9100/x":   "10.0.0.1",
		"":                         "",
	} {
		if got := hostOf(in); got != host {
			t.Errorf("hostOf(%q) = %q, want %q", in, got, host)
		}
	}
	if portOf("http://192.168.1.19:9100", "x") != "9100" || portOf("1.2.3.4:50052", "x") != "50052" ||
		portOf("1.2.3.4", "9100") != "9100" || portOf("", "7") != "7" {
		t.Fatal("portOf wrong")
	}
}

// The bug this change fixes, through the real function the discovery loop calls.
// A worker advertises its RPC server on the cable address while its broadcast
// came from the Wi-Fi address. Before, the controller always chose the broadcast
// source. Now the faster path wins once measured, and the registry entry follows.
func TestChooseRPCAddrPrefersTheMeasuredFasterPath(t *testing.T) {
	old := linkMeasure
	defer func() { linkMeasure = old }()
	linkMeasure = func(host, port string) (time.Duration, bool) {
		if host == "169.254.10.2" {
			return 300 * time.Microsecond, true
		}
		return 4 * time.Millisecond, true
	}
	oldBook := linkDecisions
	linkDecisions = &linkBook{by: map[string]*linkDecision{}}
	defer func() { linkDecisions = oldBook }()

	s := &server{reg: newRegistry()}
	s.reg.register(&worker{ID: "mac", Address: "http://169.254.10.2:9100", RPCAddr: "192.168.1.19:50052"})

	if addr, ok := s.chooseRPCAddr("mac", "169.254.10.2:50052", "http://169.254.10.2:9100", "50052", "192.168.1.19"); ok {
		t.Fatalf("no measurement yet, so the older choice stands; got %q", addr)
	}
	waitFor(t, "registry to switch to the cable", func() bool {
		s.reg.mu.Lock()
		defer s.reg.mu.Unlock()
		return s.reg.workers["mac"].RPCAddr == "169.254.10.2:50052"
	})
	addr, ok := s.chooseRPCAddr("mac", "169.254.10.2:50052", "http://169.254.10.2:9100", "50052", "192.168.1.19")
	if !ok || addr != "169.254.10.2:50052" {
		t.Fatalf("after measuring, the cable path must be used: %q %v", addr, ok)
	}
}

func TestChooseRPCAddrLeavesSingleHomedWorkersAlone(t *testing.T) {
	oldBook := linkDecisions
	linkDecisions = &linkBook{by: map[string]*linkDecision{}}
	defer func() { linkDecisions = oldBook }()
	s := &server{reg: newRegistry()}
	// Advertised host equals the broadcast source: one candidate, nothing to decide.
	if addr, ok := s.chooseRPCAddr("w", "192.168.1.19:50052", "http://192.168.1.19:9100", "50052", "192.168.1.19"); ok {
		t.Fatalf("a worker with one address must keep the existing behaviour, got %q", addr)
	}
}

// The wire-level check that the measuring function really measures: connect to
// a local listener and a closed port.
func TestTCPConnectTimeAgainstALocalListener(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			c.Close()
		}
	}()
	_, port, _ := net.SplitHostPort(ln.Addr().String())
	// A loopback connect can finish inside the clock's resolution (0s on Windows), so only
	// success and a sane upper bound are asserted.
	if d, ok := tcpConnectTime("127.0.0.1", port); !ok || d < 0 || d > 200*time.Millisecond {
		t.Fatalf("connect to a live listener: %v %v", d, ok)
	}
	closed, _ := net.Listen("tcp", "127.0.0.1:0")
	_, cport, _ := net.SplitHostPort(closed.Addr().String())
	closed.Close()
	if _, ok := tcpConnectTime("127.0.0.1", cport); ok {
		t.Fatal("a closed port must report unreachable")
	}
}
