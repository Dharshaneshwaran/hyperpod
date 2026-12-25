// HyperPod Controller — Supervisor (Phase 2, Path A)
//
// Supervises a real llama.cpp RPC pipeline: one model split across the
// registered healthy workers via `llama-server --rpc ... --tensor-split ...`.
// On node death the controller recomputes the split over survivors, relaunches
// llama-server, and re-runs the in-flight request.
//
// Config (env):
//
//	HYPERPOD_LLAMA_SERVER   path to llama-server binary (required for supervisor)
//	HYPERPOD_MODEL          path to .gguf model (required for supervisor)
//	HYPERPOD_SERVER_HOST    host llama-server binds to (default 127.0.0.1)
//	HYPERPOD_SERVER_PORT    port llama-server binds to (default 9931)
//	HYPERPOD_NGL            gpu layers. Unset (the default): a single-laptop launch
//	                        offloads the layers its memory estimate says fit
//	                        (launch.go); set: used as given.
//	HYPERPOD_UBATCH         llama.cpp micro-batch for single-laptop launches
//	                        (default 256; llama.cpp's own default is 512)
//	HYPERPOD_CTX            context size (default 2048); also sizes the KV cache
//	                        in the memory estimate
//	HYPERPOD_RPC_WORKERS    comma list host:port of ggml-rpc-server endpoints.
//	                        If set, these are used directly as the split targets.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

type supervisor struct {
	mu sync.Mutex
	// rebuildMu serializes launch/wait so only one (re)build runs at a time.
	rebuildMu sync.Mutex

	llamaServer string
	model       string
	host        string
	port        string
	ngl         string
	nglAuto     bool   // HYPERPOD_NGL was not set, so a local launch may choose

	// small-tier model: a separate always-local llama-server (no split) for fast
	// responses. Optional; enabled when HYPERPOD_SMALL_MODEL is set.
	smallModel string
	smallPort  string
	smallCmd   *exec.Cmd
	smallUp    bool

	// rpcWorkers is the ordered list of ggml-rpc-server endpoints in the current split.
	rpcWorkers []string
	planner    func([]string, heldVRAM, uint64) splitPlan

	// Scheduler decision used for the current generation.
	schedulerStrategy string
	tensorSplit       string
	splitWeightsMiB   []uint64
	vramReserveMiB    uint64

	cmd     *exec.Cmd
	running bool
	// ready is true once the current generation answered /health with 200.
	ready bool
	// generation increments every (re)launch; used to detect restarts.
	generation int

	// inferWait is how long one /infer request will wait for a loading
	// pipeline before answering "still loading". It never kills the load.
	inferWait time.Duration

	// startedAt/readyAfter time the current generation's load.
	startedAt  time.Time
	readyAfter time.Duration

	// placement is parsed from llama-server's own load log: how many MiB of
	// model weights each device (local GPU, CPU, or RPC node) actually holds.
	placement []devicePlacement
	offloaded string // e.g. "29/29" layers offloaded to non-CPU devices

	// readyGen is the last generation that reached ready. loadFailures counts
	// consecutive generations that exited on their own before ever becoming
	// ready (typically out of memory). After one, the next launch lets
	// llama.cpp's --fit place layers, spilling to system RAM if needed.
	readyGen     int
	loadFailures int
	fitMode      bool // true if the current generation was launched in fit mode
}

// maxLoadFailures stops automatic relaunching after this many consecutive
// failed loads, so an impossible placement does not loop forever.
const maxLoadFailures = 3

// devicePlacement is one line of llama.cpp's "model buffer size" report.
type devicePlacement struct {
	Device string  `json:"device"` // e.g. "CUDA0", "RPC0[192.168.1.38:50052]", "CPU_Mapped"
	MiB    float64 `json:"mib"`
}

// pipelineInfo is the observable state of the big-tier pipeline.
type pipelineInfo struct {
	Generation        int               `json:"generation"`
	State             string            `json:"state"` // down | loading | ready
	RPCWorkers        []string          `json:"rpc_workers"`
	Devices           []devicePlacement `json:"devices"`
	Offloaded         string            `json:"offloaded"`
	Split             bool              `json:"split"` // true only if a remote RPC device holds weights
	SchedulerStrategy string            `json:"scheduler_strategy"`
	TensorSplit       string            `json:"tensor_split"`
	SplitWeightsMiB   []uint64          `json:"split_weights_mib"`
	VRAMReserveMiB    uint64            `json:"vram_reserve_mib"`
	// ModelName is the GGUF file name, and ModelBytes its size on disk. Both
	// describe the file being served, so the interface can state how large the
	// model actually is instead of only its parameter count.
	ModelName  string `json:"model_name,omitempty"`
	ModelBytes int64  `json:"model_bytes,omitempty"`
	// SmallModelName is the small tier's file, reported for the same reason:
	// so the interface can name what it is serving instead of assuming.
	SmallModelName string `json:"small_model_name,omitempty"`
	// LoadingSecs is how long the current generation has been loading (0 once ready).
	LoadingSecs float64 `json:"loading_secs"`
	// ReadySecs is how long the current generation took to become ready.
	ReadySecs float64 `json:"ready_secs"`
}

// ReadyAfter formats the load time of a ready pipeline.
func (p pipelineInfo) ReadyAfter() string {
	return fmt.Sprintf("%.0fs", p.ReadySecs)
}

var (
	reBuffer    = regexp.MustCompile(`load_tensors:\s+(\S+) model buffer size\s*=\s*([\d.]+) MiB`)
	reOffloaded = regexp.MustCompile(`offloaded (\d+/\d+) layers`)
)

func newSupervisor() (*supervisor, bool) {
	ls := os.Getenv("HYPERPOD_LLAMA_SERVER")
	model := os.Getenv("HYPERPOD_MODEL")
	if ls == "" || model == "" {
		return nil, false // supervisor mode not configured
	}
	host := envDefault("HYPERPOD_SERVER_HOST", "127.0.0.1")
	port := envDefault("HYPERPOD_SERVER_PORT", "9931")
	ngl := envDefault("HYPERPOD_NGL", "99")
	// Only an explicit HYPERPOD_NGL is final. Left unset, a single-laptop launch
	// picks the layer count that fits (launch.go).
	nglAuto := os.Getenv("HYPERPOD_NGL") == ""

	var workers []string
	if rw := os.Getenv("HYPERPOD_RPC_WORKERS"); rw != "" {
		for _, p := range strings.Split(rw, ",") {
			if p = strings.TrimSpace(p); p != "" {
				if isLocalEndpoint(p) {
					log.Printf("supervisor: ignoring RPC worker %s (it is this machine; its GPU is already the local device)", p)
					continue
				}
				workers = append(workers, p)
			}
		}
	}
	waitSecs, err := strconv.Atoi(envDefault("HYPERPOD_INFER_WAIT_SECS", "120"))
	if err != nil || waitSecs <= 0 {
		waitSecs = 120
	}
	return &supervisor{
		llamaServer: ls,
		model:       model,
		host:        host,
		port:        port,
		ngl:         ngl,
		nglAuto:     nglAuto,
		smallModel:  os.Getenv("HYPERPOD_SMALL_MODEL"), // optional
		smallPort:   envDefault("HYPERPOD_SMALL_PORT", "9932"),
		rpcWorkers:  workers,
		inferWait:   time.Duration(waitSecs) * time.Second,
	}, true
}

// localIPs returns every IP address bound to this machine.
func localIPs() map[string]bool {
	ips := map[string]bool{"127.0.0.1": true, "::1": true, "localhost": true}
	addrs, err := net.InterfaceAddrs()
	if err != nil {
		return ips
	}
	for _, a := range addrs {
		if ipn, ok := a.(*net.IPNet); ok {
			ips[ipn.IP.String()] = true
		}
	}
	return ips
}

// isLocalEndpoint reports whether host:port points at this machine. Splitting
// "over" our own rpc-server would put the same GPU in the pipeline twice, which
// is not a real split, so such endpoints are excluded from the pool.
func isLocalEndpoint(endpoint string) bool {
	host, _, err := net.SplitHostPort(endpoint)
	if err != nil {
		return false
	}
	return localIPs()[host]
}

func envDefault(k, d string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return d
}

func (s *supervisor) baseURL() string {
	return fmt.Sprintf("http://%s:%s", s.host, s.port)
}

func (s *supervisor) smallBaseURL() string {
	return fmt.Sprintf("http://%s:%s", s.host, s.smallPort)
}

func (s *supervisor) hasSmall() bool {
	return s.smallModel != ""
}

// launchSmall starts the always-local small-tier llama-server (no split).
func (s *supervisor) launchSmall() error {
	if !s.hasSmall() {
		return fmt.Errorf("small model not configured")
	}
	args := []string{
		"-m", s.smallModel,
		"-ngl", s.ngl,
		"--host", s.host,
		"--port", s.smallPort,
		"-c", envDefault("HYPERPOD_CTX", "2048"),
	}
	cmd := exec.Command(s.llamaServer, args...)
	cmd.Dir = filepath.Dir(s.llamaServer)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("failed to start small llama-server: %w", err)
	}
	s.mu.Lock()
	s.smallCmd = cmd
	s.smallUp = true
	s.mu.Unlock()
	log.Printf("supervisor: launched SMALL-tier llama-server on %s (model=%s)", s.smallBaseURL(), s.smallModel)
	go func() {
		err := cmd.Wait()
		s.mu.Lock()
		s.smallUp = false
		s.mu.Unlock()
		log.Printf("supervisor: small-tier llama-server exited: %v", err)
	}()
	return nil
}

// waitReadyURL polls a given base URL's /health until ready or timeout.
func (s *supervisor) waitReadyURL(base string, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	client := &http.Client{Timeout: 3 * time.Second}
	for time.Now().Before(deadline) {
		resp, err := client.Get(base + "/health")
		if err == nil {
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return nil
			}
		}
		time.Sleep(500 * time.Millisecond)
	}
	return fmt.Errorf("server at %s not ready within %s", base, timeout)
}

// launch (re)starts llama-server with the current set of rpc workers.
// Caller must hold s.mu.
func (s *supervisor) launchLocked(workers []string) error {
	s.stopLocked()

	// What the generation we just stopped still occupies. stopLocked kills the
	// process but leaves s.placement intact precisely so this is available:
	// that memory is ours and will be free once the driver and the remote
	// rpc-servers finish releasing it.
	held := heldFromPlacement(s.placement)

	plan := splitPlan{Workers: append([]string(nil), workers...), Strategy: "llama.cpp-auto"}
	if s.planner != nil {
		// The memory the model needs lets the planner use only as many laptops
		// as it needs. Unknown (zero) means every laptop is used. The 512
		// micro-batch is llama.cpp's default, which a split launch uses.
		needMiB := modelNeedMiB(s.model, intEnv("HYPERPOD_CTX", 2048), defaultUBatch)
		plan = s.planner(workers, held, needMiB)
	}
	// After a failed load the retry gets the whole pool back (see
	// workersForLaunch), so --fit can place layers on any laptop.
	workers = workersForLaunch(plan, s.loadFailures)

	args := []string{
		"-m", s.model,
		"--host", s.host,
		"--port", s.port,
		"-c", envDefault("HYPERPOD_CTX", "2048"),
		// Verbosity 4 makes llama.cpp print where every model buffer lives
		// ("<device> model buffer size = N MiB"). We parse that as ground truth.
		"-lv", "4",
	}
	// Fit mode: the previous generation died while loading. llama.cpp's --fit
	// (on by default) refuses to adjust anything the caller set explicitly,
	// so -ngl and --tensor-split are left out and it may spill layers to RAM.
	s.fitMode = s.loadFailures > 0
	nglArg := s.ngl
	if !s.fitMode && len(workers) == 0 {
		// A launch on this laptop alone: place layers by predicted memory and
		// shrink the micro-batch. See launch.go for the measurements.
		var model *ggufInfo
		if g, err := readGGUF(s.model); err == nil {
			model = g
		} else {
			log.Printf("supervisor: cannot read %s for memory accounting (%v); using -ngl %s", s.model, err, s.ngl)
		}
		free, known := localFreeForLaunch(held)
		tune := tuneLocalLaunch(localLaunchInput{
			Model: model, NGLAuto: s.nglAuto, NGL: s.ngl,
			Ctx: intEnv("HYPERPOD_CTX", 2048), UBatch: intEnv("HYPERPOD_UBATCH", 0),
			FreeMiB: free, FreeKnown: known, ReserveMiB: launchMarginMiB,
		})
		nglArg = tune.NGL
		args = append(args, tune.Args...)
		plan.Strategy += " · " + tune.Summary()
		log.Printf("supervisor: local launch: -ngl %s %v (%s)", nglArg, tune.Args, tune.Note)
	}
	if !s.fitMode {
		args = append(args, "-ngl", nglArg)
	}
	if len(workers) > 0 {
		args = append(args, "--rpc", strings.Join(workers, ","))
		if plan.TensorSplit != "" && !s.fitMode {
			args = append(args, "--tensor-split", plan.TensorSplit)
		}
	}
	if s.fitMode {
		plan.Strategy = "llama.cpp-fit (after failed load)"
		plan.TensorSplit = ""
		plan.WeightsMiB = nil
		log.Printf("supervisor: previous load failed %d time(s); launching in fit mode without -ngl/--tensor-split", s.loadFailures)
	}

	cmd := exec.Command(s.llamaServer, args...)
	cmd.Dir = filepath.Dir(s.llamaServer)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return fmt.Errorf("stdout pipe: %w", err)
	}
	cmd.Stderr = cmd.Stdout // llama.cpp logs to stderr; merge into one stream
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("failed to start llama-server: %w", err)
	}
	s.cmd = cmd
	s.running = true
	s.ready = false
	s.placement = nil
	s.offloaded = ""
	s.schedulerStrategy = plan.Strategy
	s.tensorSplit = plan.TensorSplit
	s.splitWeightsMiB = append([]uint64(nil), plan.WeightsMiB...)
	s.vramReserveMiB = plan.ReserveMiB
	s.startedAt = time.Now()
	s.readyAfter = 0
	readerDone := make(chan struct{})
	s.rpcWorkers = workers
	s.generation++
	gen := s.generation
	log.Printf("supervisor: launched llama-server (gen %d) over %v; scheduler=%s; reclaimed from previous gen: %s",
		gen, workers, plan.String(), held.String())

	// Stream llama-server's log: keep only the useful lines, and capture the
	// device placement it reports while loading.
	go func() {
		sc := bufio.NewScanner(stdout)
		sc.Buffer(make([]byte, 64*1024), 1024*1024)
		for sc.Scan() {
			line := sc.Text()
			if m := reBuffer.FindStringSubmatch(line); m != nil {
				mib, _ := strconv.ParseFloat(m[2], 64)
				s.mu.Lock()
				if s.generation == gen {
					s.placement = append(s.placement, devicePlacement{Device: m[1], MiB: mib})
				}
				s.mu.Unlock()
				log.Printf("placement (gen %d): %s holds %.1f MiB of model weights", gen, m[1], mib)
			} else if m := reOffloaded.FindStringSubmatch(line); m != nil {
				s.mu.Lock()
				if s.generation == gen {
					s.offloaded = m[1]
				}
				s.mu.Unlock()
				log.Printf("placement (gen %d): offloaded %s layers to non-CPU devices", gen, m[1])
			} else if strings.Contains(line, " E ") || strings.Contains(line, "RPC") ||
				strings.Contains(line, "eval time") || strings.Contains(line, "listening") {
				log.Printf("llama-server[%d] %s", gen, strings.TrimSpace(line))
			}
		}
		// If Scan stopped early (e.g. a line over 1 MiB), keep draining so
		// llama-server never blocks writing to a full pipe.
		_, _ = io.Copy(io.Discard, stdout)
		close(readerDone)
	}()

	// Watch readiness independently of any caller, so "ready" is set the
	// moment /health returns 200, however long loading takes. There is no
	// timeout: a process that is still running is still loading.
	go func() {
		client := &http.Client{Timeout: 3 * time.Second}
		for {
			s.mu.Lock()
			alive := s.running && s.generation == gen
			s.mu.Unlock()
			if !alive {
				return
			}
			resp, err := client.Get(s.baseURL() + "/health")
			if err == nil {
				io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
				if resp.StatusCode == http.StatusOK {
					s.mu.Lock()
					if s.generation == gen && s.running {
						s.ready = true
						s.readyAfter = time.Since(s.startedAt)
						s.readyGen = gen
						s.loadFailures = 0
					}
					s.mu.Unlock()
					info := s.info()
					log.Printf("supervisor: pipeline ready (gen %d) after %s -> %s",
						gen, info.ReadyAfter(), info.describe())
					return
				}
			}
			time.Sleep(500 * time.Millisecond)
		}
	}()

	// Reap the process. Per os/exec, Wait must only be called after all reads
	// from the pipe are done, so wait for the reader first.
	go func() {
		<-readerDone
		err := cmd.Wait()
		s.mu.Lock()
		if s.generation == gen {
			// s.running is still true only if nobody stopped it on purpose
			// (stopLocked clears it first), so this was an unplanned exit.
			if s.running && s.readyGen != gen {
				s.loadFailures++
				log.Printf("supervisor: llama-server (gen %d) exited before becoming ready (consecutive load failures: %d)", gen, s.loadFailures)
			}
			s.running = false
			s.ready = false
			log.Printf("supervisor: llama-server (gen %d) exited: %v", gen, err)
		}
		s.mu.Unlock()
	}()
	return nil
}

func (s *supervisor) stopLocked() {
	if s.cmd != nil && s.cmd.Process != nil && s.running {
		_ = s.cmd.Process.Kill()
	}
	s.running = false
	s.ready = false
	s.cmd = nil
}

// errLoading means the pipeline is alive but still loading the model.
var errLoading = errors.New("big-tier model is still loading")

// waitReady waits up to timeout for the current generation to become ready.
// It only reads flags set by the readiness watcher; it never kills anything.
func (s *supervisor) waitReady(timeout time.Duration) error {
	s.mu.Lock()
	gen := s.generation
	s.mu.Unlock()
	deadline := time.Now().Add(timeout)
	for {
		s.mu.Lock()
		running, ready, sameGen := s.running, s.ready, s.generation == gen
		s.mu.Unlock()
		switch {
		case !sameGen:
			return fmt.Errorf("pipeline was relaunched while waiting")
		case !running:
			return fmt.Errorf("llama-server exited while loading")
		case ready:
			return nil
		case time.Now().After(deadline):
			return errLoading
		}
		time.Sleep(250 * time.Millisecond)
	}
}

// ensure makes sure a big-tier llama-server is running (launching one over
// workersFn() if none is), then waits up to `wait` for it to be ready.
// A load that outlasts `wait` returns errLoading and keeps loading.
// Launches are serialized so two pipelines never start at once.
func (s *supervisor) ensure(workersFn func() []string, wait time.Duration) error {
	s.rebuildMu.Lock()
	s.mu.Lock()
	if !s.running {
		if err := s.launchLocked(workersFn()); err != nil {
			s.mu.Unlock()
			s.rebuildMu.Unlock()
			return err
		}
	}
	s.mu.Unlock()
	s.rebuildMu.Unlock()
	if wait <= 0 {
		return nil
	}
	return s.waitReady(wait)
}

// info returns the observable state of the big-tier pipeline.
func (s *supervisor) info() pipelineInfo {
	s.mu.Lock()
	defer s.mu.Unlock()
	state := "down"
	if s.running {
		state = "loading"
		if s.ready {
			state = "ready"
		}
	}
	loading := 0.0
	if s.running && !s.ready {
		loading = time.Since(s.startedAt).Seconds()
	}
	devs := append([]devicePlacement(nil), s.placement...)
	split := false
	for _, d := range devs {
		if strings.HasPrefix(d.Device, "RPC") && d.MiB > 0 {
			split = true
		}
	}
	// The model file is fixed for the process, so stat it here rather than
	// caching a size that could go stale if the file is replaced.
	var modelName, smallName string
	var modelBytes int64
	if s.smallModel != "" {
		smallName = filepath.Base(s.smallModel)
	}
	if s.model != "" {
		modelName = filepath.Base(s.model)
		if fi, err := os.Stat(s.model); err == nil {
			modelBytes = fi.Size()
		}
	}
	return pipelineInfo{
		Generation:        s.generation,
		State:             state,
		RPCWorkers:        append([]string(nil), s.rpcWorkers...),
		Devices:           devs,
		Offloaded:         s.offloaded,
		Split:             split,
		SchedulerStrategy: s.schedulerStrategy,
		TensorSplit:       s.tensorSplit,
		SplitWeightsMiB:   append([]uint64(nil), s.splitWeightsMiB...),
		VRAMReserveMiB:    s.vramReserveMiB,
		ModelName:         modelName,
		ModelBytes:        modelBytes,
		SmallModelName:    smallName,
		LoadingSecs:       loading,
		ReadySecs:         s.readyAfter.Seconds(),
	}
}

// describe renders the real placement, e.g.
// "CUDA0 1262 MiB + RPC0[192.168.1.38:50052] 1002 MiB".
func (p pipelineInfo) describe() string {
	var parts []string
	for _, d := range p.Devices {
		if d.MiB <= 0 {
			continue
		}
		parts = append(parts, fmt.Sprintf("%s %.0f MiB", d.Device, d.MiB))
	}
	if len(parts) == 0 {
		return "placement unknown"
	}
	return strings.Join(parts, " + ")
}

func (s *supervisor) isRunning() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.running
}

// activeWorkers returns the RPC endpoints the current pipeline was launched with.
func (s *supervisor) activeWorkers() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]string, len(s.rpcWorkers))
	copy(out, s.rpcWorkers)
	return out
}

// probeAlive reports whether a host:port accepts a TCP connection.
func probeAlive(endpoint string, timeout time.Duration) bool {
	conn, err := net.DialTimeout("tcp", endpoint, timeout)
	if err != nil {
		return false
	}
	_ = conn.Close()
	return true
}

// monitorWorkers runs in the background. It TCP-probes every active RPC worker
// of the current pipeline; if any is unreachable it proactively tears the
// pipeline down and rebuilds it over the survivors (reported by healthyFn).
// This makes recovery DETERMINISTIC: it fires on a real node death even if
// llama-server itself would have limped along on cached weights.
// monitorWorkers runs in the background and detects a dead RPC node using the
// ONE unambiguous signal verified in Phase 0: when a remote RPC node truly
// dies, llama.cpp ABORTS and the llama-server PROCESS EXITS.
//
// We deliberately do NOT probe the RPC port (ggml-rpc-server is single-client
// and refuses extra connections -> false positives) nor poll /health (a busy
// server mid-generation is slow to answer -> false positives). Process exit is
// unambiguous: a busy/slow server is still running; a dead-node server exits.
//
// So: if a pipeline that was launched WITH remote workers stops running (the
// supervised process exited) and we are not already mid-rebuild, rebuild over
// the survivors reported by healthyFn.
func (s *supervisor) monitorWorkers(healthyFn func() []string) {
	for {
		time.Sleep(1 * time.Second)

		s.mu.Lock()
		running := s.running
		hadWorkers := len(s.rpcWorkers) > 0
		failures := s.loadFailures
		s.mu.Unlock()

		// Only act when a REMOTE-split pipeline has exited on its own.
		if running || !hadWorkers {
			continue
		}
		if failures >= maxLoadFailures {
			// Even fit mode could not load it on the survivors. Stop looping;
			// the next /infer still tries (bounded by its own attempt limit).
			continue
		}

		log.Printf("monitor: supervised llama-server EXITED (remote node died) -> rebuilding over survivors")
		if err := s.ensure(healthyFn, 0); err != nil {
			log.Printf("monitor: rebuild launch failed: %v (retrying in 5s)", err)
			time.Sleep(5 * time.Second)
			continue
		}
		info := s.info()
		log.Printf("monitor: pipeline REBUILT (gen %d) over %v; loading (ready is logged when done)", info.Generation, info.RPCWorkers)
	}
}

// completion sends a prompt to the supervised llama-server and returns the text
// along with llama.cpp's finish_reason.
func (s *supervisor) completion(ctx context.Context, prompt string, nPredict int) (string, string, error) {
	return s.completionAt(ctx, s.baseURL(), prompt, nPredict)
}

// completionAt sends a prompt to a specific llama-server base URL using the
// OpenAI-compatible chat endpoint (/v1/chat/completions). This makes llama-server
// apply the model's CHAT TEMPLATE, so the model answers cleanly instead of
// drifting into raw instruction tokens like [INST]/<<SYS>> (which happens when
// posting an un-templated prompt to the raw /completion endpoint).
//
// The second return value is llama.cpp's finish_reason. It is "length" when the
// answer was cut off at max_tokens and "stop" when the model ended on its own.
// The caller surfaces that difference, because a truncated answer that looks
// complete is worse than one that is labelled.
func (s *supervisor) completionAt(ctx context.Context, base, prompt string, nPredict int) (string, string, error) {
	body, _ := json.Marshal(map[string]any{
		"messages": []map[string]string{
			{"role": "user", "content": prompt},
		},
		"max_tokens": nPredict,
		"stream":     false,
	})
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, base+"/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	client := &http.Client{Timeout: 180 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return "", "", err
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return "", "", fmt.Errorf("llama-server status %d: %s", resp.StatusCode, string(raw))
	}
	var out struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(raw, &out); err != nil {
		return "", "", fmt.Errorf("bad llama-server response: %w", err)
	}
	if len(out.Choices) == 0 {
		return "", "", fmt.Errorf("llama-server returned no choices")
	}
	return strings.TrimSpace(out.Choices[0].Message.Content), out.Choices[0].FinishReason, nil
}

// modelPath returns the GGUF the big tier is configured to serve.
func (s *supervisor) modelPath() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.model
}

// setModelPath switches the big-tier model and stops the running pipeline so the
// next inference loads the new file. Stopping rather than reloading immediately
// keeps the cost where the user expects it: a prompt, not a settings change.
func (s *supervisor) setModelPath(path string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.model == path {
		return
	}
	s.model = path
	if s.running {
		s.stopLocked()
	}
	// Placement belongs to the model that was loaded, so it must not persist.
	s.placement = nil
	s.offloaded = ""
	s.tensorSplit = ""
	s.splitWeightsMiB = nil
}

// currentPlacement returns the loaded generation's per-device placement, as
// parsed from llama.cpp's own load output. Empty when nothing is loaded.
func (s *supervisor) currentPlacement() []devicePlacement {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]devicePlacement(nil), s.placement...)
}
