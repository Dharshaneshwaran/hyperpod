package main

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// fewestFixture is the three-laptop pool from the measured benchmarks: the
// controller (3716 MiB free, as the ROG reported) and two workers.
//
//	this laptop  3716 free -> 3204 usable
//	10.0.0.1     6144 free -> 5632 usable
//	10.0.0.2     4096 free -> 3584 usable
func fewestFixture(t *testing.T, modelMiB uint64) *server {
	t.Helper()
	oldFree, oldTotal, oldSize := localVRAMFree, localVRAMTotal, modelSizeMiB
	localVRAMFree = func() (uint64, bool) { return 3716, true }
	localVRAMTotal = func() (uint64, bool) { return 0, false }
	modelSizeMiB = func(string) (uint64, bool) { return modelMiB, modelMiB > 0 }
	t.Cleanup(func() { localVRAMFree, localVRAMTotal, modelSizeMiB = oldFree, oldTotal, oldSize })

	s := &server{reg: newRegistry()}
	s.reg.register(&worker{ID: "a", RPCAddr: "10.0.0.1:50052", Telemetry: telemetryWithFreeVRAM(6144)})
	s.reg.register(&worker{ID: "b", RPCAddr: "10.0.0.2:50052", Telemetry: telemetryWithFreeVRAM(4096)})
	return s
}

var fewestPool = []string{"10.0.0.2:50052", "10.0.0.1:50052"}

// need is what a model of this file size needs under the 1.15 headroom, which
// is the floor modelNeedMiB applies. The planner now takes the need directly.
func need(fileMiB uint64) uint64 { return uint64(float64(fileMiB) * fitHeadroom) }

func TestPickFewest(t *testing.T) {
	workers := []deviceCap{
		{"10.0.0.2:50052", 3584},
		{"10.0.0.1:50052", 5632},
		{"10.0.0.3:50052", 5632}, // ties on size break by endpoint name
	}
	for _, tc := range []struct {
		name   string
		local  uint64
		need   uint64
		want   []string
		wantOK bool
	}{
		{"fits on this laptop alone", 3204, 3000, nil, true},
		{"exactly the local capacity", 3204, 3204, nil, true},
		{"one laptop is enough, the largest first", 3204, 5000, []string{"10.0.0.1:50052"}, true},
		{"needs two laptops", 3204, 12000, []string{"10.0.0.1:50052", "10.0.0.3:50052"}, true},
		{"needs all of them", 3204, 17000, []string{"10.0.0.1:50052", "10.0.0.2:50052", "10.0.0.3:50052"}, true},
		{"too large for the whole pool", 3204, 20000, nil, false},
	} {
		got, ok := pickFewest(tc.local, workers, tc.need)
		if ok != tc.wantOK || !reflect.DeepEqual(got, tc.want) {
			t.Errorf("%s: pickFewest(%d, need %d) = %v, %v; want %v, %v",
				tc.name, tc.local, tc.need, got, ok, tc.want, tc.wantOK)
		}
	}
}

func TestPickFewestSkipsLaptopsWithNoUsableMemory(t *testing.T) {
	got, ok := pickFewest(1000, []deviceCap{{"a", 0}, {"b", 4000}}, 3000)
	if !ok || !reflect.DeepEqual(got, []string{"b"}) {
		t.Fatalf("got %v, %v; want [b], true", got, ok)
	}
}

// The 3B model (about 1.9 GB) fits on the ROG alone. Measured: one laptop
// decoded at 75.6 tok/s, two at 11.79, three at 3.62.
func TestPlanSplitUsesOnlyThisLaptopWhenTheModelFits(t *testing.T) {
	s := fewestFixture(t, 1925)
	plan := s.planSplitFor(fewestPool, heldVRAM{}, need(1925))

	if len(plan.Workers) != 0 || plan.TensorSplit != "" {
		t.Fatalf("expected no workers and no split, got %+v", plan)
	}
	if !strings.HasPrefix(plan.Strategy, "local-only (") {
		t.Fatalf("strategy = %q", plan.Strategy)
	}
	if want := []string{"10.0.0.1:50052", "10.0.0.2:50052"}; !reflect.DeepEqual(plan.Pool, want) {
		t.Fatalf("pool = %v, want %v", plan.Pool, want)
	}
}

// The 8B Q4 model (about 4.7 GB) does not fit on the ROG alone but fits with
// the larger worker, so the smaller worker is left out.
func TestPlanSplitDropsTheLaptopTheModelDoesNotNeed(t *testing.T) {
	s := fewestFixture(t, 4700)
	plan := s.planSplitFor(fewestPool, heldVRAM{}, need(4700))

	if want := []string{"10.0.0.1:50052"}; !reflect.DeepEqual(plan.Workers, want) {
		t.Fatalf("workers = %v, want %v", plan.Workers, want)
	}
	if got, want := plan.TensorSplit, "5632,3204"; got != want {
		t.Fatalf("tensor split = %q, want %q", got, want)
	}
	if got, want := plan.Strategy, "measured-free-vram (fewest laptops: 2 of 3)"; got != want {
		t.Fatalf("strategy = %q, want %q", got, want)
	}
	if len(plan.Pool) != 2 {
		t.Fatalf("pool should still list both offered laptops: %v", plan.Pool)
	}
}

func TestPlanSplitKeepsEveryLaptopWhenTheModelNeedsThemAll(t *testing.T) {
	s := fewestFixture(t, 9000) // 10350 MiB with headroom; 3204+5632 is not enough
	plan := s.planSplitFor(fewestPool, heldVRAM{}, need(9000))

	if want := []string{"10.0.0.1:50052", "10.0.0.2:50052"}; !reflect.DeepEqual(plan.Workers, want) {
		t.Fatalf("workers = %v, want %v", plan.Workers, want)
	}
	if got, want := plan.TensorSplit, "5632,3584,3204"; got != want {
		t.Fatalf("tensor split = %q, want %q", got, want)
	}
	if plan.Strategy != "measured-free-vram" {
		t.Fatalf("strategy = %q, want it unchanged", plan.Strategy)
	}
}

func TestPlanSplitDoesNotPruneWhenTheModelIsTooLargeForThePool(t *testing.T) {
	s := fewestFixture(t, 20000)
	plan := s.planSplitFor(fewestPool, heldVRAM{}, need(20000))

	if len(plan.Workers) != 2 || plan.Strategy != "measured-free-vram" {
		t.Fatalf("expected the unpruned plan, got %+v", plan)
	}
}

func TestPlanSplitDoesNotPruneWithoutAModelSize(t *testing.T) {
	s := fewestFixture(t, 1925)
	plan := s.planSplitFor(fewestPool, heldVRAM{}, need(0))

	if len(plan.Workers) != 2 || plan.Strategy != "measured-free-vram" {
		t.Fatalf("unknown model size must keep every laptop, got %+v", plan)
	}
}

// If this laptop alone is enough, the workers' readings do not matter, so a
// worker with no measurement is still left out.
func TestPlanSplitLocalOnlyIgnoresAnUnmeasuredWorker(t *testing.T) {
	s := fewestFixture(t, 1925)
	s.reg.register(&worker{ID: "mac", RPCAddr: "10.0.0.3:50052", Telemetry: nil})
	plan := s.planSplitFor(append([]string{"10.0.0.3:50052"}, fewestPool...), heldVRAM{}, 1925)

	if len(plan.Workers) != 0 || !strings.HasPrefix(plan.Strategy, "local-only (") {
		t.Fatalf("got %+v", plan)
	}
}

// When this laptop is not enough and a worker has no measurement, nothing can
// be claimed about it, so the existing fallback applies instead of a guess.
func TestPlanSplitDoesNotGuessWhenAWorkerIsUnmeasured(t *testing.T) {
	s := fewestFixture(t, 4700)
	s.reg.register(&worker{ID: "mac", RPCAddr: "10.0.0.3:50052", Telemetry: nil})
	plan := s.planSplitFor(append([]string{"10.0.0.3:50052"}, fewestPool...), heldVRAM{}, 4700)

	if plan.TensorSplit != "" || plan.Strategy != "llama.cpp-auto (remote free VRAM unavailable)" {
		t.Fatalf("got %+v", plan)
	}
	if len(plan.Workers) != 3 {
		t.Fatalf("every laptop should stay in the pool, got %v", plan.Workers)
	}
}

func TestPlanSplitDoesNotPruneWhenThisLaptopIsUnmeasured(t *testing.T) {
	s := fewestFixture(t, 1925)
	localVRAMFree = func() (uint64, bool) { return 0, false }
	plan := s.planSplitFor(fewestPool, heldVRAM{}, need(1925))

	if len(plan.Workers) != 2 {
		t.Fatalf("got %+v", plan)
	}
}

// planSplit, the form without a model size, still uses every laptop.
func TestPlanSplitWithoutModelSizeIsUnchanged(t *testing.T) {
	s := fewestFixture(t, 1925)
	plan := s.planSplit(fewestPool, heldVRAM{})
	if len(plan.Workers) != 2 || plan.TensorSplit != "5632,3584,3204" {
		t.Fatalf("got %+v", plan)
	}
}

// After a failed load the retry must get the whole pool back.
func TestWorkersForLaunch(t *testing.T) {
	plan := splitPlan{Workers: []string{"a"}, Pool: []string{"a", "b"}}
	if got := workersForLaunch(plan, 0); !reflect.DeepEqual(got, []string{"a"}) {
		t.Fatalf("first launch: %v", got)
	}
	if got := workersForLaunch(plan, 1); !reflect.DeepEqual(got, []string{"a", "b"}) {
		t.Fatalf("after a failed load: %v", got)
	}
	if got := workersForLaunch(splitPlan{Workers: []string{"a"}}, 2); !reflect.DeepEqual(got, []string{"a"}) {
		t.Fatalf("no pool recorded: %v", got)
	}
}

// ---- modelNeedMiB: the figure the planner is given ---------------------------

func TestModelNeedGrowsWithContext(t *testing.T) {
	path := writeModel(t, smallModel(false))
	// Make the KV cache dominate: a huge context on a tiny model.
	small := modelNeedMiB(path, 2048, 512)
	huge := modelNeedMiB(path, 8<<20, 512)
	if huge <= small {
		t.Fatalf("a longer context must need more memory: %d then %d", small, huge)
	}
	// The old file-size rule is a floor, so this is never less cautious.
	fileMiB, _ := modelSizeMiB(path)
	if floor := uint64(float64(fileMiB) * fitHeadroom); small < floor {
		t.Fatalf("need %d is below the old rule %d", small, floor)
	}
}

func TestModelNeedFallsBackToTheFileSizeRule(t *testing.T) {
	// A file that is not a readable GGUF is still sized by the older rule.
	dir := t.TempDir()
	path := filepath.Join(dir, "odd.bin")
	if err := os.WriteFile(path, make([]byte, 10<<20), 0o644); err != nil {
		t.Fatal(err)
	}
	fileMiB := float64(10)
	if got, want := modelNeedMiB(path, 2048, 512), uint64(fileMiB*fitHeadroom); got != want {
		t.Fatalf("got %d, want %d", got, want)
	}
	// A missing file is unknown (0), which makes the scheduler keep every laptop.
	if got := modelNeedMiB(filepath.Join(dir, "missing.gguf"), 2048, 512); got != 0 {
		t.Fatalf("a missing file must be unknown, got %d", got)
	}
}

// The reason for this change: at a long context the old rule said a model fit
// on one laptop when it did not. With the real 3B file at 16,384 tokens the
// estimator needs 3,933 MiB, where file x 1.15 said 2,215.
func TestLongContextNoLongerFitsOnOneSmallLaptop(t *testing.T) {
	dir := os.Getenv("HYPERPOD_TEST_MODEL_DIR")
	if dir == "" {
		dir = filepath.Join("..", "test", "models")
	}
	path := filepath.Join(dir, "Llama-3.2-3B-Instruct-Q4_K_M.gguf")
	if _, err := readGGUF(path); err != nil {
		t.Skip("3B model file not available")
	}
	s := fewestFixture(t, 1925)
	modelSizeMiB = func(p string) (uint64, bool) { // use the real size for the real file
		fi, err := os.Stat(p)
		if err != nil {
			return 0, false
		}
		return uint64(fi.Size()+(1<<20)-1) >> 20, true
	}

	short := s.planSplitFor(fewestPool, heldVRAM{}, modelNeedMiB(path, 2048, 512))
	if len(short.Workers) != 0 {
		t.Fatalf("at 2048 tokens the 3B fits this laptop alone: %+v", short)
	}
	long := s.planSplitFor(fewestPool, heldVRAM{}, modelNeedMiB(path, 16384, 512))
	if len(long.Workers) == 0 {
		t.Fatalf("at 16384 tokens the 3B needs about 3.9 GB and this laptop has 3.2 usable; it must not run alone: %+v", long)
	}
}
