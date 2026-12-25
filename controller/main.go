// HyperPod Controller (Phase 1)
//
// The coordinator. It:
//   - lets workers register        (POST /register)
//   - tracks worker liveness        (POST /heartbeat)
//   - accepts user prompts          (POST /infer)  and dispatches to a worker
//   - exposes a debug view          (GET  /status)
//
// Phase 1 scope: a single worker on the same machine. The design already
// supports many workers so later phases can add pipeline split + failover.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

// heartbeatTimeout: a worker is considered dead if we have not heard from it
// within this window. This is the hook that Phase 3 failover will build on.
const heartbeatTimeout = 10 * time.Second

// worker is one registered worker agent.
type worker struct {
	ID            string     `json:"worker_id"`
	Address       string     `json:"address"`
	RPCAddr       string     `json:"rpc_addr"` // host:port of this worker's ggml-rpc-server
	GPU           string     `json:"gpu"`      // legacy summary; telemetry.gpu is authoritative
	OS            string     `json:"os"`
	Telemetry     *Telemetry `json:"telemetry"`
	LastHeartbeat time.Time  `json:"-"`
}

func (w *worker) healthy() bool {
	return time.Since(w.LastHeartbeat) < heartbeatTimeout
}

// registry holds all known workers, guarded by a mutex.
type registry struct {
	mu      sync.Mutex
	workers map[string]*worker
}

func newRegistry() *registry {
	return &registry{workers: make(map[string]*worker)}
}

func (r *registry) register(w *worker) {
	r.mu.Lock()
	defer r.mu.Unlock()
	_, existed := r.workers[w.ID]
	w.LastHeartbeat = time.Now()
	r.workers[w.ID] = w
	if !existed {
		log.Printf("registered worker %q (%s, %s) at %s", w.ID, w.GPU, w.OS, w.Address)
	}
}

// setRPCAddr replaces a known worker's RPC address, used when a faster network
// path to it has been measured. It does nothing for an unknown worker.
func (r *registry) setRPCAddr(id, addr string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if w, ok := r.workers[id]; ok {
		w.RPCAddr = addr
	}
}

func (r *registry) isKnown(id string) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	_, ok := r.workers[id]
	return ok
}

func (r *registry) heartbeat(id string, telemetry *Telemetry) bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	w, ok := r.workers[id]
	if !ok {
		return false
	}
	w.LastHeartbeat = time.Now()
	if telemetry != nil {
		w.Telemetry = telemetry
		if telemetry.GPU != nil && telemetry.GPU.Name != nil {
			w.GPU = *telemetry.GPU.Name
		}
	}
	return true
}

// pickHealthy returns any currently-healthy worker (Phase 1: just the first).
func (r *registry) pickHealthy() *worker {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, w := range r.workers {
		if w.healthy() {
			return w
		}
	}
	return nil
}

func (r *registry) snapshot() []worker {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]worker, 0, len(r.workers))
	for _, w := range r.workers {
		out = append(out, *w)
	}
	return out
}

// healthyRPCEndpoints returns the host:port RPC endpoints of all currently
// healthy workers that advertised one. This is the set the supervisor splits over.
func (r *registry) healthyRPCEndpoints() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	var eps []string
	for _, w := range r.workers {
		if w.healthy() && w.RPCAddr != "" && !isLocalEndpoint(w.RPCAddr) {
			eps = append(eps, w.RPCAddr)
		}
	}
	return eps
}

// ---- wire types -------------------------------------------------------

type registerReq struct {
	WorkerID  string     `json:"worker_id"`
	Address   string     `json:"address"`
	RPCAddr   string     `json:"rpc_addr"`
	GPU       string     `json:"gpu"`
	OS        string     `json:"os"`
	Telemetry *Telemetry `json:"telemetry"`
}

type heartbeatReq struct {
	WorkerID  string     `json:"worker_id"`
	Telemetry *Telemetry `json:"telemetry"`
}

// Output-length bounds. maxNPredict leaves room in the 2048-token context for
// the prompt itself; raising it without raising HYPERPOD_CTX would let a long
// answer collide with a long prompt.
const (
	defaultNPredict = 320
	maxNPredict     = 1024
)

type inferReq struct {
	Prompt   string `json:"prompt"`
	NPredict int    `json:"n_predict"`
	Tier     string `json:"tier"` // "small" (1B, fast single) or "big" (3B split, default)
}

type inferResp struct {
	OK       bool   `json:"ok"`
	WorkerID string `json:"worker_id,omitempty"`
	Text     string `json:"text,omitempty"`
	Error    string `json:"error,omitempty"`
	// Placement is where the model weights really live, from llama.cpp's log.
	Placement string `json:"placement,omitempty"`
	Split     bool   `json:"split"`
	// Loading is true when the big-tier model is still loading.
	Loading bool `json:"loading,omitempty"`
	// Truncated is true when llama.cpp stopped at the token limit rather than
	// because the model finished. Without this the answer just ends mid-sentence
	// and the caller cannot tell an incomplete answer from a complete one.
	Truncated bool `json:"truncated,omitempty"`
	// GeneratedChunks counts streamed content chunks (about one per token).
	GeneratedChunks int `json:"generated_chunks,omitempty"`
	// ResumedAt lists the chunk counts at which the pipeline died and the
	// answer was continued on a rebuilt pipeline instead of restarted.
	ResumedAt []int `json:"resumed_at,omitempty"`
	// RecoverySecs is, per resume, the time from the detected failure to the
	// rebuilt pipeline being ready.
	RecoverySecs []float64 `json:"recovery_secs,omitempty"`
}

// workerRunReq/Resp mirror the worker's POST /run contract.
type workerRunReq struct {
	Prompt   string `json:"prompt"`
	NPredict int    `json:"n_predict"`
}

type workerRunResp struct {
	OK    bool   `json:"ok"`
	Text  string `json:"text"`
	Error string `json:"error"`
}

// ---- server -----------------------------------------------------------

type server struct {
	reg    *registry
	client *http.Client
	sup    *supervisor // non-nil when supervisor (Path A) mode is active
	// pool returns the RPC endpoints the big-tier pipeline may split across.
	pool func() []string
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func (s *server) handleRegister(w http.ResponseWriter, r *http.Request) {
	var req registerReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.WorkerID == "" || req.Address == "" {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "bad register payload"})
		return
	}
	if !req.Telemetry.validVersion() {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "unsupported telemetry schema version"})
		return
	}
	gpu := req.GPU
	if req.Telemetry != nil && req.Telemetry.GPU != nil && req.Telemetry.GPU.Name != nil {
		gpu = *req.Telemetry.GPU.Name
	}
	s.reg.register(&worker{ID: req.WorkerID, Address: req.Address, RPCAddr: req.RPCAddr, GPU: gpu, OS: req.OS, Telemetry: req.Telemetry})
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func (s *server) handleHeartbeat(w http.ResponseWriter, r *http.Request) {
	var req heartbeatReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.WorkerID == "" {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "bad heartbeat payload"})
		return
	}
	if !req.Telemetry.validVersion() {
		writeJSON(w, http.StatusBadRequest, map[string]any{"ok": false, "error": "unsupported telemetry schema version"})
		return
	}
	if !s.reg.heartbeat(req.WorkerID, req.Telemetry) {
		writeJSON(w, http.StatusNotFound, map[string]any{"ok": false, "error": "unknown worker"})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

// handleInfer dispatches the user's prompt. In supervisor (Path A) mode it goes
// through the supervised llama-server with automatic detect+recover+rerun.
// Otherwise it falls back to Phase 1 single-worker dispatch.
func (s *server) handleInfer(w http.ResponseWriter, r *http.Request) {
	var req inferReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Prompt == "" {
		writeJSON(w, http.StatusBadRequest, inferResp{OK: false, Error: "bad infer payload"})
		return
	}
	// A missing limit gets a usable default rather than a stub answer. The upper
	// clamp exists because the server is launched with a fixed context window:
	// asking for more output than the window can hold wastes the whole request.
	if req.NPredict <= 0 {
		req.NPredict = defaultNPredict
	}
	if req.NPredict > maxNPredict {
		req.NPredict = maxNPredict
	}

	if s.sup != nil {
		// Tier routing: "small" -> fast single 1B model; "big"/default -> split 3B.
		if req.Tier == "small" && s.sup.hasSmall() {
			s.handleInferSmall(w, req)
			return
		}
		s.handleInferSupervised(w, req)
		return
	}
	s.handleInferDispatch(w, req)
}

// handleInferSmall serves the request from the fast, always-local small-tier model.
func (s *server) handleInferSmall(w http.ResponseWriter, req inferReq) {
	// Ensure the small server is up (launch lazily once).
	s.sup.mu.Lock()
	up := s.sup.smallUp
	s.sup.mu.Unlock()
	if !up {
		if err := s.sup.launchSmall(); err != nil {
			writeJSON(w, http.StatusBadGateway, inferResp{OK: false, Error: fmt.Sprintf("small tier launch failed: %v", err)})
			return
		}
		if err := s.sup.waitReadyURL(s.sup.smallBaseURL(), 90*time.Second); err != nil {
			writeJSON(w, http.StatusBadGateway, inferResp{OK: false, Error: fmt.Sprintf("small tier not ready: %v", err)})
			return
		}
	}
	text, finish, err := s.sup.completionAt(context.Background(), s.sup.smallBaseURL(), req.Prompt, req.NPredict)
	if err != nil {
		writeJSON(w, http.StatusBadGateway, inferResp{OK: false, Error: fmt.Sprintf("small tier inference failed: %v", err)})
		return
	}
	writeJSON(w, http.StatusOK, inferResp{
		OK:        true,
		WorkerID:  "small tier · 1B",
		Text:      text,
		Placement: "this laptop only (no split)",
		Truncated: finish == "length",
	})
}

// handleInferSupervised runs the prompt through the supervised split pipeline.
//
// Rules (each one fixes a bug seen in testing):
//   - If the pipeline is still LOADING, wait for it. Loading is not failure.
//   - A 503 "Loading model" reply is also treated as "wait", never as death.
//   - Only rebuild when the llama-server process has actually EXITED (the
//     verified signal that a remote node died). A live process is never killed.
//   - The response reports where the weights really are, parsed from
//     llama.cpp's own load log, instead of a fixed label.
func (s *server) handleInferSupervised(w http.ResponseWriter, req inferReq) {
	const maxAttempts = 3
	// A rebuild that is holding a partial answer keeps waiting this long for
	// the new pipeline, instead of answering "still loading" and losing it.
	const resumeLoadLimit = 10 * time.Minute
	var lastErr error
	st := &resumeState{}
	for attempt := 1; attempt <= maxAttempts; attempt++ {
		if err := s.sup.ensure(s.pool, s.sup.inferWait); err != nil {
			if errors.Is(err, errLoading) && st.chunks > 0 {
				log.Printf("infer attempt %d: rebuilt pipeline still loading; holding %d generated chunks and waiting", attempt, st.chunks)
				err = s.sup.waitReady(resumeLoadLimit)
			}
			if err != nil && errors.Is(err, errLoading) {
				// Still loading: answer now instead of hanging. The load continues.
				info := s.sup.info()
				writeJSON(w, http.StatusServiceUnavailable, inferResp{
					OK:      false,
					Loading: true,
					Error: fmt.Sprintf("big-tier model is still loading (%.0fs so far); try again shortly",
						info.LoadingSecs),
				})
				return
			}
			if err != nil {
				lastErr = fmt.Errorf("pipeline not available: %w", err)
				log.Printf("infer attempt %d: %v", attempt, lastErr)
				continue
			}
		}
		st.markRecovered()

		left := st.remaining(req.NPredict)
		if left <= 0 {
			// The limit was reached exactly as the node died.
			s.writeResumed(w, st, "length")
			return
		}
		if st.chunks > 0 {
			log.Printf("infer attempt %d: RESUMING after %d generated chunks (%d left)", attempt, st.chunks, left)
		}
		res, err := streamCompletion(context.Background(), s.sup.baseURL(), req.Prompt, st.partial(), left)
		st.add(res)
		if err == nil {
			s.writeResumed(w, st, res.Finish)
			return
		}
		lastErr = err
		if strings.Contains(err.Error(), "status 503") {
			log.Printf("infer attempt %d: model still loading, waiting", attempt)
			continue // ensure() will wait for readiness on the next loop
		}
		// When a remote node dies, the HTTP request usually fails (EOF) a moment
		// before llama-server finishes aborting. Give it a few seconds to exit
		// before deciding this was an ordinary request error.
		for i := 0; i < 20 && s.sup.isRunning(); i++ {
			time.Sleep(250 * time.Millisecond)
		}
		if s.sup.isRunning() {
			// Process is alive: this is a request error, not a dead node.
			log.Printf("infer attempt %d failed but llama-server is still running: %v", attempt, err)
			break
		}
		st.markFailure()
		log.Printf("infer attempt %d failed and llama-server exited (a node died) after %d generated chunks: %v -- rebuilding and resuming",
			attempt, st.chunks, err)
	}
	writeJSON(w, http.StatusBadGateway, inferResp{OK: false, Error: fmt.Sprintf("inference failed: %v", lastErr)})
}

// writeResumed sends the combined answer and records whether it was resumed.
func (s *server) writeResumed(w http.ResponseWriter, st *resumeState, finish string) {
	info := s.sup.info()
	label := "big tier · local only"
	if info.Split {
		label = "big tier · split"
	}
	if len(st.resumedAt) > 0 {
		log.Printf("infer: answer completed after %d resume(s) at chunks %v; recovery seconds %v",
			len(st.resumedAt), st.resumedAt, st.recovery)
	}
	writeJSON(w, http.StatusOK, inferResp{
		OK:              true,
		WorkerID:        label,
		Text:            strings.TrimSpace(st.partial()),
		Placement:       info.describe(),
		Split:           info.Split,
		Truncated:       finish == "length",
		GeneratedChunks: st.chunks,
		ResumedAt:       st.resumedAt,
		RecoverySecs:    st.recovery,
	})
}

// handlePipeline reports the big-tier pipeline's real state and placement.
func (s *server) handlePipeline(w http.ResponseWriter, r *http.Request) {
	if s.sup == nil {
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "enabled": false})
		return
	}
	info := s.sup.info()
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":          true,
		"enabled":     true,
		"pipeline":    info,
		"description": info.describe(),
	})
}

// handleInferDispatch is the Phase 1 path: send the whole prompt to one worker.
func (s *server) handleInferDispatch(w http.ResponseWriter, req inferReq) {
	wrk := s.reg.pickHealthy()
	if wrk == nil {
		writeJSON(w, http.StatusServiceUnavailable, inferResp{OK: false, Error: "no healthy worker"})
		return
	}

	body, _ := json.Marshal(workerRunReq{Prompt: req.Prompt, NPredict: req.NPredict})
	log.Printf("dispatching infer to worker %q at %s", wrk.ID, wrk.Address)
	resp, err := s.client.Post(wrk.Address+"/run", "application/json", bytes.NewReader(body))
	if err != nil {
		writeJSON(w, http.StatusBadGateway, inferResp{OK: false, Error: fmt.Sprintf("worker call failed: %v", err)})
		return
	}
	defer resp.Body.Close()

	var wr workerRunResp
	if err := json.NewDecoder(resp.Body).Decode(&wr); err != nil {
		writeJSON(w, http.StatusBadGateway, inferResp{OK: false, Error: "bad worker response"})
		return
	}
	if !wr.OK {
		writeJSON(w, http.StatusBadGateway, inferResp{OK: false, WorkerID: wrk.ID, Error: wr.Error})
		return
	}
	writeJSON(w, http.StatusOK, inferResp{OK: true, WorkerID: wrk.ID, Text: wr.Text})
}

func (s *server) handleStatus(w http.ResponseWriter, r *http.Request) {
	type row struct {
		worker
		Healthy      bool    `json:"healthy"`
		LastSeenSecs float64 `json:"last_seen_secs"`
		// Local is true when this worker runs on the controller's own laptop.
		// It is shown in the dashboard but never used as a remote split node.
		Local bool `json:"local"`
	}
	snap := s.reg.snapshot()
	rows := make([]row, 0, len(snap))
	for _, wk := range snap {
		rows = append(rows, row{
			worker:       wk,
			Healthy:      wk.healthy(),
			LastSeenSecs: time.Since(wk.LastHeartbeat).Seconds(),
			Local:        wk.RPCAddr != "" && isLocalEndpoint(wk.RPCAddr),
		})
	}
	writeJSON(w, http.StatusOK, map[string]any{"ok": true, "workers": rows})
}

func main() {
	addr := os.Getenv("HYPERPOD_CONTROLLER_ADDR")
	if addr == "" {
		addr = ":8080"
	}

	s := &server{
		reg:    newRegistry(),
		client: &http.Client{Timeout: 120 * time.Second},
	}

	// LAN auto-discovery: listen for worker UDP broadcasts and auto-register them.
	go s.startDiscovery()

	// Supervisor (Path A) mode: active only if llama-server + model are configured.
	if sup, ok := newSupervisor(); ok {
		s.sup = sup
		sup.planner = s.planSplitFor
		log.Printf("supervisor mode ENABLED (llama-server=%s model=%s)", sup.llamaServer, sup.model)

		// The pool used for every (re)build: auto-discovered workers plus any
		// explicitly configured ones that are reachable. The controller's own
		// laptop is never included (its GPU is already the local device).
		// Probing is safe here: it only runs when no llama-server holds the
		// single-client RPC connections.
		configured := append([]string(nil), sup.rpcWorkers...)
		s.pool = func() []string {
			seen := map[string]bool{}
			var out []string
			// A heartbeat only proves the worker agent is alive, not its
			// rpc-server, so discovered endpoints are probed too.
			for _, ep := range s.reg.healthyRPCEndpoints() {
				if !seen[ep] && probeAlive(ep, 2*time.Second) {
					seen[ep] = true
					out = append(out, ep)
				} else if !seen[ep] {
					log.Printf("pool: skipping %s (worker heartbeat ok, but its rpc-server is unreachable)", ep)
				}
			}
			for _, ep := range configured {
				if !seen[ep] && probeAlive(ep, 2*time.Second) {
					seen[ep] = true
					out = append(out, ep)
				}
			}
			return out
		}
		go sup.monitorWorkers(s.pool)
		// If explicit RPC workers were provided, load the split now so the first
		// request does not pay the load time. Otherwise it loads on first /infer.
		if len(configured) > 0 {
			go func() {
				// Launch only; the readiness watcher logs "pipeline ready" when done.
				if err := sup.ensure(s.pool, 0); err != nil {
					log.Printf("supervisor: initial launch failed: %v", err)
				}
			}()
		}
	} else {
		log.Printf("supervisor mode disabled (Phase 1 dispatch mode)")
	}

	token := apiTokenFromEnv()
	if token == "" {
		log.Printf("WARNING: HYPERPOD_API_TOKEN is not set, so the controller API is open to anyone who can reach %s", addr)
	} else {
		log.Printf("API token required on every endpoint (Authorization: Bearer ...)")
	}

	log.Printf("HyperPod controller listening on %s", addr)
	if err := http.ListenAndServe(addr, s.handler(token)); err != nil {
		log.Fatalf("controller failed: %v", err)
	}
}

// routes is every endpoint the controller serves.
func (s *server) routes() *http.ServeMux {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /register", s.handleRegister)
	mux.HandleFunc("POST /heartbeat", s.handleHeartbeat)
	mux.HandleFunc("POST /infer", s.handleInfer)
	mux.HandleFunc("GET /status", s.handleStatus)
	mux.HandleFunc("GET /pipeline", s.handlePipeline)
	mux.HandleFunc("GET /models", s.handleModels)
	mux.HandleFunc("POST /models/select", s.handleSelectModel)
	return mux
}

// handler is the whole HTTP stack: CORS outermost so preflight and 401s carry
// the headers the dashboard needs, then the token check, then the routes.
func (s *server) handler(token string) http.Handler {
	return withCORS(requireToken(token, s.routes()))
}

// withCORS allows the React dashboard (served from a different origin/port) to
// call the controller from the browser. Also answers CORS preflight (OPTIONS).
func withCORS(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

// describeEndpoint names the worker behind an RPC endpoint, for figures that
// have to be auditable by a reader rather than only correct.
func (r *registry) describeEndpoint(endpoint string) (label, gpu string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, w := range r.workers {
		if w.RPCAddr == endpoint {
			return strings.TrimPrefix(w.ID, "worker-"), w.GPU
		}
	}
	return endpoint, "unknown device"
}
