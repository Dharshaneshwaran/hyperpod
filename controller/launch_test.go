package main

import (
	"os"
	"path/filepath"
	"testing"
)

func hasArgs(args []string, want ...string) bool {
	for i := 0; i+len(want) <= len(args); i++ {
		match := true
		for j, w := range want {
			if args[i+j] != w {
				match = false
				break
			}
		}
		if match {
			return true
		}
	}
	return false
}

// A model that needs 5 layers' worth of room: 4 blocks of 100 MiB, a 50 MiB
// output stage, small vocabulary so the compute buffer is negligible.
func launchModel() *ggufInfo {
	return &ggufInfo{
		Layers: 4, Embd: 8, HeadsKV: 1, KeyLen: 1, ValueLen: 1, Vocab: 8,
		BlockBytes:  []uint64{100 << 20, 100 << 20, 100 << 20, 100 << 20},
		OutputBytes: 50 << 20,
	}
}

func baseLaunch() localLaunchInput {
	return localLaunchInput{
		Model: launchModel(), NGLAuto: true, NGL: "99", Ctx: 2048,
		FreeMiB: 10000, FreeKnown: true, ReserveMiB: 64,
	}
}

func TestLaunchUsesEveryLayerWhenTheModelFits(t *testing.T) {
	got := tuneLocalLaunch(baseLaunch())
	if got.NGL != "99" || got.Partial {
		t.Fatalf("a model that fits must keep -ngl 99: %+v", got)
	}
	if !hasArgs(got.Args, "-ub", "256") {
		t.Fatalf("expected -ub 256, got %v", got.Args)
	}
	if got.Summary() != "all 5 layers on GPU" {
		t.Fatalf("summary = %q", got.Summary())
	}
}

func TestLaunchPlacesOnlyTheLayersThatFit(t *testing.T) {
	in := baseLaunch()
	// output (50) + 2 blocks (200) + overhead (80) + tiny buffers = about 330.
	in.FreeMiB = 400 + 64
	got := tuneLocalLaunch(in)
	if !got.Partial || got.Layers != 3 || got.NGL != "3" {
		t.Fatalf("expected 3 layers (output stage + 2 blocks), got %+v", got)
	}
	if got.Summary() != "3/5 layers on GPU, rest on CPU" {
		t.Fatalf("summary = %q", got.Summary())
	}
	// One MiB less must not offload the third layer.
	in.FreeMiB = launchModel().estimate(3, 2048, 256).TotalMiB + 64 - 1
	if tight := tuneLocalLaunch(in); tight.Layers != 2 {
		t.Fatalf("one MiB short of 3 layers should give 2, got %d", tight.Layers)
	}
}

func TestLaunchNeverOverCommitsTheReserve(t *testing.T) {
	in := baseLaunch()
	in.FreeMiB = 60 // less than the margin
	got := tuneLocalLaunch(in)
	if got.NGL != "0" || got.Layers != 0 {
		t.Fatalf("with nothing usable the model must run on the CPU, got %+v", got)
	}
}

func TestLaunchRespectsAnExplicitNGL(t *testing.T) {
	in := baseLaunch()
	in.NGLAuto, in.NGL = false, "12"
	in.FreeMiB = 100 // would otherwise force a CPU launch
	got := tuneLocalLaunch(in)
	if got.NGL != "12" {
		t.Fatalf("HYPERPOD_NGL is final, got %q", got.NGL)
	}
	if got.Partial || got.Layers != -1 {
		t.Fatalf("an explicit -ngl must not be second-guessed: %+v", got)
	}
}

func TestLaunchFallsBackWhenItCannotDecide(t *testing.T) {
	noModel := baseLaunch()
	noModel.Model = nil
	if got := tuneLocalLaunch(noModel); got.NGL != "99" || got.Partial {
		t.Fatalf("unreadable model: %+v", got)
	}
	noFree := baseLaunch()
	noFree.FreeKnown = false
	if got := tuneLocalLaunch(noFree); got.NGL != "99" || got.Partial {
		t.Fatalf("unknown free memory: %+v", got)
	}
	if got := tuneLocalLaunch(noFree); got.Summary() != "layers placed by llama.cpp" {
		t.Fatalf("summary = %q", got.Summary())
	}
}

func TestLaunchMicroBatchOverride(t *testing.T) {
	in := baseLaunch()
	in.UBatch = 128
	if got := tuneLocalLaunch(in); !hasArgs(got.Args, "-ub", "128") {
		t.Fatalf("got %v", got.Args)
	}
}

// With the real 8B file and the free memory measured on the RTX 3050, the
// choice must be a layer count that did not spill when it was measured. At 24
// layers the 8B held 15.2 tok/s; at 25 the driver began moving weights into
// shared memory. Skipped when the model file is not available.
func TestLaunchOnTheRealEightBillionModel(t *testing.T) {
	dir := os.Getenv("HYPERPOD_TEST_MODEL_DIR")
	if dir == "" {
		dir = filepath.Join("..", "test", "models")
	}
	g, err := readGGUF(filepath.Join(dir, "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"))
	if err != nil {
		t.Skip("8B model file not available")
	}
	in := localLaunchInput{Model: g, NGLAuto: true, NGL: "99", Ctx: 2048,
		FreeMiB: 3738, FreeKnown: true, ReserveMiB: launchMarginMiB}
	got := tuneLocalLaunch(in)
	if !got.Partial {
		t.Fatalf("the 8B does not fit 3738 MiB whole: %+v", got)
	}
	if got.Layers > 24 {
		t.Fatalf("chose %d layers; 25 and above spilled to shared memory when measured", got.Layers)
	}
	if got.Layers < 22 {
		t.Fatalf("chose %d layers; the measured best was 24 and 22 already lost 5%%", got.Layers)
	}
	t.Logf("8B Q4_K_M on 3738 MiB free: %s", got.Note)

	// The 3B fits whole at the same free memory, so nothing is held back.
	g3, err := readGGUF(filepath.Join(dir, "Llama-3.2-3B-Instruct-Q4_K_M.gguf"))
	if err != nil {
		t.Skip("3B model file not available")
	}
	in.Model = g3
	if r := tuneLocalLaunch(in); r.Partial || r.NGL != "99" {
		t.Fatalf("the 3B fits whole: %+v", r)
	}
}

func TestIntEnv(t *testing.T) {
	t.Setenv("HYPERPOD_TEST_INT", "7")
	if intEnv("HYPERPOD_TEST_INT", 3) != 7 {
		t.Fatal("expected 7")
	}
	for _, bad := range []string{"", "0", "-2", "abc"} {
		t.Setenv("HYPERPOD_TEST_INT", bad)
		if intEnv("HYPERPOD_TEST_INT", 3) != 3 {
			t.Fatalf("%q should give the default", bad)
		}
	}
}
