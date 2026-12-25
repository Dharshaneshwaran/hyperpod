package main

import (
	"fmt"
	"os"
	"os/exec"
	"sort"
	"strconv"
	"strings"
)

// vramReserveMiB is retained on every GPU for runtime buffers and other
// processes. It is a policy margin, not an invented hardware measurement.
const vramReserveMiB uint64 = 512

// splitPlan is the complete, ordered input to llama.cpp placement.
type splitPlan struct {
	Workers     []string
	TensorSplit string
	Strategy    string
	WeightsMiB  []uint64 // RPC workers first, local GPU last (llama.cpp order)
	ReserveMiB  uint64
	// Pool is every endpoint the planner was offered, sorted, before it chose
	// the fewest that fit. Workers is the subset actually used. They are equal
	// unless fewest-laptops selection dropped some.
	Pool []string
}

// modelSizeMiB is the model file's size in MiB, rounded up. It is a variable
// so scheduler tests can supply a size without a multi-gigabyte file.
var modelSizeMiB = func(path string) (uint64, bool) {
	if path == "" {
		return 0, false
	}
	fi, err := os.Stat(path)
	if err != nil || fi.Size() <= 0 {
		return 0, false
	}
	const mib = 1 << 20
	return uint64((fi.Size() + mib - 1) / mib), true
}

// deviceCap is one remote laptop's usable video memory.
type deviceCap struct {
	Endpoint  string
	UsableMiB uint64
}

// pickFewest returns the fewest remote laptops whose usable VRAM, added to the
// controller's own GPU, reaches need. The controller's GPU is always used, so
// an empty result means the model fits on this laptop alone. ok is false when
// even every laptop together falls short.
//
// Laptops are taken largest first, with the endpoint name breaking ties, so
// the same measurements always give the same choice. This is the rule that
// prima.cpp uses for device selection: every extra laptop adds a network hop
// to each token, so a model that fits on fewer should use fewer.
func pickFewest(local uint64, workers []deviceCap, need uint64) (chosen []string, ok bool) {
	if local >= need {
		return nil, true
	}
	ordered := append([]deviceCap(nil), workers...)
	sort.Slice(ordered, func(i, j int) bool {
		if ordered[i].UsableMiB != ordered[j].UsableMiB {
			return ordered[i].UsableMiB > ordered[j].UsableMiB
		}
		return ordered[i].Endpoint < ordered[j].Endpoint
	})
	total := local
	for _, w := range ordered {
		if w.UsableMiB == 0 {
			continue
		}
		chosen = append(chosen, w.Endpoint)
		total += w.UsableMiB
		if total >= need {
			sort.Strings(chosen)
			return chosen, true
		}
	}
	return nil, false
}

// fewestLaptops narrows pool to the fewest laptops that hold the model.
// needMiB is the memory the model needs when loaded whole (see modelNeedMiB:
// weights, KV cache at the configured context, compute buffers). It returns
// the pool unchanged, with an empty note, whenever it cannot decide honestly:
// the need unknown, the controller's GPU unmeasured, a needed laptop
// unmeasured, or the model too large for the whole pool.
func (s *server) fewestLaptops(pool []string, held heldVRAM, needMiB uint64) ([]string, string) {
	if needMiB == 0 || len(pool) == 0 {
		return pool, ""
	}
	need := needMiB

	localFree, ok := localVRAMFree()
	if !ok {
		return pool, ""
	}
	localTotal, haveLocalTotal := localVRAMTotal()
	local := usableVRAM(reclaimable(localFree, held.LocalMiB, localTotal, haveLocalTotal), vramReserveMiB)
	if local >= need {
		return nil, fmt.Sprintf("model needs %d MiB, this laptop has %d MiB usable", need, local)
	}

	caps := make([]deviceCap, 0, len(pool))
	for _, endpoint := range pool {
		free, ok := s.reg.measuredVRAMFree(endpoint)
		if !ok {
			return pool, ""
		}
		total, haveTotal := s.reg.measuredVRAMTotal(endpoint)
		caps = append(caps, deviceCap{
			Endpoint:  endpoint,
			UsableMiB: usableVRAM(reclaimable(free, held.heldOn(endpoint), total, haveTotal), vramReserveMiB),
		})
	}
	chosen, ok := pickFewest(local, caps, need)
	if !ok || len(chosen) == len(pool) {
		return pool, ""
	}
	return chosen, fmt.Sprintf("fewest laptops: %d of %d", len(chosen)+1, len(pool)+1)
}

// workersForLaunch is the RPC pool to start llama-server with. After a load
// failed, fewest-laptops pruning is dropped so the retry can spread layers over
// every laptop instead of repeating the plan that did not fit.
func workersForLaunch(plan splitPlan, loadFailures int) []string {
	if loadFailures > 0 && len(plan.Pool) > 0 {
		return plan.Pool
	}
	return plan.Workers
}

// planSplit assigns weights in proportion to measured usable VRAM, using every
// endpoint offered. See planSplitFor for the version that also drops laptops
// the model does not need.
func (s *server) planSplit(endpoints []string, held heldVRAM) splitPlan {
	return s.planSplitFor(endpoints, held, 0)
}

// planSplitFor assigns weights in proportion to measured usable VRAM.
//
// needMiB is what the model needs when loaded whole. When it is known and the
// model fits on fewer laptops than the pool holds, only that many are used, because each
// extra laptop adds a network hop to every token (3B on two laptops decoded at
// 11.79 tok/s, on three at 3.62, on one at 75.5). Zero means unknown, and then
// every endpoint is used.
//
// It never derives capacity from a GPU name. If any selected worker or the
// controller's local GPU lacks a measured free-VRAM value, TensorSplit is left
// empty and llama.cpp performs its own device probing (`llama.cpp-auto`).
//
// held is what the outgoing generation still occupies per device. It is added
// back before weighing, because that memory belongs to the model being replaced
// and will be free by the time the new one loads. Scheduling without it made
// the split depend on how far the previous teardown had progressed. See
// reclaim.go for the measurements that showed this.
func (s *server) planSplitFor(endpoints []string, held heldVRAM, needMiB uint64) splitPlan {
	pool := append([]string(nil), endpoints...)
	sort.Strings(pool)
	if len(pool) == 0 {
		return splitPlan{Workers: pool, Pool: pool, Strategy: "local-only", ReserveMiB: vramReserveMiB}
	}

	workers, note := s.fewestLaptops(pool, held, needMiB)
	if len(workers) == 0 && note != "" {
		return splitPlan{
			Workers: []string{}, Pool: pool, ReserveMiB: vramReserveMiB,
			Strategy: "local-only (" + note + ")",
		}
	}

	weights := make([]uint64, 0, len(workers)+1)
	for _, endpoint := range workers {
		free, ok := s.reg.measuredVRAMFree(endpoint)
		if !ok {
			return splitPlan{
				Workers: workers, Pool: pool, Strategy: "llama.cpp-auto (remote free VRAM unavailable)", ReserveMiB: vramReserveMiB,
			}
		}
		total, haveTotal := s.reg.measuredVRAMTotal(endpoint)
		effective := reclaimable(free, held.heldOn(endpoint), total, haveTotal)
		usable := usableVRAM(effective, vramReserveMiB)
		if usable == 0 {
			return splitPlan{
				Workers: workers, Pool: pool, Strategy: "llama.cpp-auto (remote usable VRAM is zero)", ReserveMiB: vramReserveMiB,
			}
		}
		weights = append(weights, usable)
	}

	localFree, ok := localVRAMFree()
	if !ok {
		return splitPlan{
			Workers: workers, Pool: pool, Strategy: "llama.cpp-auto (local free VRAM unavailable)", ReserveMiB: vramReserveMiB,
		}
	}
	localTotal, haveLocalTotal := localVRAMTotal()
	localEffective := reclaimable(localFree, held.LocalMiB, localTotal, haveLocalTotal)
	localUsable := usableVRAM(localEffective, vramReserveMiB)
	if localUsable == 0 {
		return splitPlan{
			Workers: workers, Pool: pool, Strategy: "llama.cpp-auto (local usable VRAM is zero)", ReserveMiB: vramReserveMiB,
		}
	}
	weights = append(weights, localUsable)

	parts := make([]string, len(weights))
	for i, weight := range weights {
		parts[i] = strconv.FormatUint(weight, 10)
	}
	strategy := "measured-free-vram"
	if note != "" {
		strategy += " (" + note + ")"
	}
	return splitPlan{
		Workers: workers, Pool: pool, TensorSplit: strings.Join(parts, ","),
		Strategy: strategy, WeightsMiB: weights, ReserveMiB: vramReserveMiB,
	}
}

func usableVRAM(free, reserve uint64) uint64 {
	if free <= reserve {
		return 0
	}
	return free - reserve
}

// measuredVRAMTotal reports a worker's total video memory, used only to cap the
// reclaim estimate. Absent means no cap rather than a guessed ceiling.
func (r *registry) measuredVRAMTotal(endpoint string) (uint64, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, worker := range r.workers {
		if worker.RPCAddr != endpoint || worker.Telemetry == nil || worker.Telemetry.GPU == nil || worker.Telemetry.GPU.VRAMTotalMiB == nil {
			continue
		}
		return *worker.Telemetry.GPU.VRAMTotalMiB, true
	}
	return 0, false
}

func (r *registry) measuredVRAMFree(endpoint string) (uint64, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, worker := range r.workers {
		if worker.RPCAddr != endpoint || worker.Telemetry == nil || worker.Telemetry.GPU == nil || worker.Telemetry.GPU.VRAMFreeMiB == nil {
			continue
		}
		return *worker.Telemetry.GPU.VRAMFreeMiB, true
	}
	return 0, false
}

// localVRAMFree is a variable so scheduler tests can supply a measured fixture
// without depending on the test machine's GPU.
var localVRAMFree = collectLocalVRAMFreeMiB

// localVRAMTotal is a variable for the same reason as localVRAMFree: tests
// supply a fixture instead of depending on the machine's GPU.
var localVRAMTotal = collectLocalVRAMTotalMiB

// collectLocalVRAMTotalMiB asks the local driver for total VRAM. Used only to
// cap the reclaim estimate, so unavailability simply means no cap.
func collectLocalVRAMTotalMiB() (uint64, bool) {
	output, err := exec.Command(
		"nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits",
	).Output()
	if err != nil {
		return 0, false
	}
	return parseSingleMiB(string(output))
}

// collectLocalVRAMFreeMiB asks the local NVIDIA driver for current free VRAM.
// A missing command, N/A field, parse failure, or multiple-value ambiguity is
// reported as unavailable.
func collectLocalVRAMFreeMiB() (uint64, bool) {
	output, err := exec.Command(
		"nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
	).Output()
	if err != nil {
		return 0, false
	}
	return parseSingleMiB(string(output))
}

func parseSingleMiB(output string) (uint64, bool) {
	lines := strings.Fields(strings.TrimSpace(output))
	if len(lines) != 1 {
		return 0, false
	}
	value, err := strconv.ParseFloat(lines[0], 64)
	if err != nil || value < 0 {
		return 0, false
	}
	return uint64(value + 0.5), true
}

func (p splitPlan) String() string {
	if p.TensorSplit == "" {
		return p.Strategy
	}
	return fmt.Sprintf("%s weights=%s reserve=%dMiB", p.Strategy, p.TensorSplit, p.ReserveMiB)
}
