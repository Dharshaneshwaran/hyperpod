package main

import (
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
	plan := s.planSplitFor(fewestPool, heldVRAM{}, 1925)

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
	plan := s.planSplitFor(fewestPool, heldVRAM{}, 4700)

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
	plan := s.planSplitFor(fewestPool, heldVRAM{}, 9000)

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
	plan := s.planSplitFor(fewestPool, heldVRAM{}, 20000)

	if len(plan.Workers) != 2 || plan.Strategy != "measured-free-vram" {
		t.Fatalf("expected the unpruned plan, got %+v", plan)
	}
}

func TestPlanSplitDoesNotPruneWithoutAModelSize(t *testing.T) {
	s := fewestFixture(t, 1925)
	plan := s.planSplitFor(fewestPool, heldVRAM{}, 0)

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
	plan := s.planSplitFor(fewestPool, heldVRAM{}, 1925)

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
