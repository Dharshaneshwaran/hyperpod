// HyperPod Controller — memory-aware launch settings for a single laptop.
//
// Before this, every launch passed -ngl 99, meaning "put everything on the GPU".
// When the model does not fit, Windows does not fail: the driver quietly moves
// the excess into shared system memory over PCIe. Measured on an RTX 3050 with
// Llama 3.1 8B Q4_K_M, launched through this controller:
//
//	-ngl 99 (as before)                 9.5 tok/s
//	-ngl 23 (what the estimate picks)  19.1 tok/s     same weights, same perplexity
//
// So for a launch that uses only this laptop, the controller now picks the
// largest layer count its memory estimate (memest.go) says fits, and a smaller
// micro-batch (-ub 256), which freed 140 MiB with identical perplexity and
// prompt speed within 0.2%. Both are measured in test/phase10-*.log.
//
// Nothing here changes which weights run or how they are quantised. It only
// decides where they live, so output quality is unchanged (perplexity matched
// to four decimals between full and partial offload).
//
// Speculative decoding was measured and deliberately left out. A 1B draft model
// gave no gain on the 3B (74.9 vs 74.1 tok/s), crashed llama-server build 8986
// when placed on the GPU, and on the 8B moved a well-placed baseline from 19.08
// to 19.19 tok/s while using 124 MiB more memory. The +18% seen earlier was
// against the badly placed 9-15 tok/s baseline, so placement was the real gain.

package main

import (
	"fmt"
	"strconv"
)

const (
	// defaultLocalUBatch is the micro-batch for single-laptop launches.
	// llama.cpp's own default is 512. At 256, 3B prompt processing measured
	// 2162 vs 2167 tok/s and perplexity was identical; 128 cost 9% and 64
	// cost 20% (and moved perplexity by 0.06%), so 256 is the floor.
	defaultLocalUBatch = 256
	// launchMarginMiB is kept free beyond the prediction for a single-laptop
	// launch. The estimate over-predicts by 0.2-2% (up to 5.5% at the cliff),
	// and free memory is read just before launch, so this only covers drift.
	// Going over costs far more than staying under: one layer too many
	// measured 31% slower (15.2 -> 14.1 tok/s at 24 -> 28 layers, 8B Q4),
	// while one layer short measured 3% slower.
	launchMarginMiB uint64 = 64
)

// localLaunchInput is everything the decision depends on, so it can be tested
// without a GPU or a model file.
type localLaunchInput struct {
	Model      *ggufInfo // nil when the file could not be read
	NGLAuto    bool      // true when the user did not set HYPERPOD_NGL
	NGL        string    // the user's -ngl, or "99"
	Ctx        int
	UBatch     int    // 0 means defaultLocalUBatch
	FreeMiB    uint64 // GPU memory available to this launch
	FreeKnown  bool
	ReserveMiB uint64 // memory kept back beyond the prediction
}

// localLaunch is the decision.
type localLaunch struct {
	NGL     string   // value for -ngl
	Args    []string // further arguments (-ub)
	Layers  int      // layers placed on the GPU; -1 if unknown
	Total   int      // layers llama.cpp counts for this model; 0 if unknown
	Partial bool     // some layers stay on the CPU
	Note    string   // one line for the log
}

// Summary is a short phrase for the dashboard's scheduler line.
func (l localLaunch) Summary() string {
	switch {
	case l.Layers < 0 || l.Total == 0:
		return "layers placed by llama.cpp"
	case l.Partial:
		return fmt.Sprintf("%d/%d layers on GPU, rest on CPU", l.Layers, l.Total)
	default:
		return fmt.Sprintf("all %d layers on GPU", l.Total)
	}
}

// tuneLocalLaunch decides -ngl and the memory-related arguments for a launch
// that uses only this laptop. When it cannot decide honestly it returns the
// previous behaviour unchanged.
func tuneLocalLaunch(in localLaunchInput) localLaunch {
	ub := in.UBatch
	if ub <= 0 {
		ub = defaultLocalUBatch
	}
	out := localLaunch{NGL: in.NGL, Layers: -1}
	out.Args = []string{"-ub", strconv.Itoa(ub)}

	switch {
	case !in.NGLAuto:
		out.Note = fmt.Sprintf("-ngl %s set by HYPERPOD_NGL; used as given", in.NGL)
		return out
	case in.Model == nil:
		out.Note = "model header unreadable; keeping -ngl " + in.NGL
		return out
	case !in.FreeKnown:
		out.Note = "free GPU memory unknown; keeping -ngl " + in.NGL
		return out
	}

	g := in.Model
	out.Total = g.Layers + 1
	usable := uint64(0)
	if in.FreeMiB > in.ReserveMiB {
		usable = in.FreeMiB - in.ReserveMiB
	}
	n := g.fitLayers(usable, in.Ctx, ub)
	out.Layers = n
	e := g.estimate(n, in.Ctx, ub)
	if n >= out.Total {
		out.NGL = "99"
		out.Note = fmt.Sprintf("all %d layers fit: predicted %d MiB of %d MiB usable", out.Total, e.TotalMiB, usable)
		return out
	}
	out.NGL = strconv.Itoa(n)
	out.Partial = true
	out.Note = fmt.Sprintf("model does not fit whole: %d of %d layers on the GPU (predicted %d MiB of %d MiB usable); the rest run on the CPU",
		n, out.Total, e.TotalMiB, usable)
	return out
}

// localFreeForLaunch is the GPU memory this launch can use: what is free now
// plus what the generation being replaced still holds, capped at the card's
// total. The same accounting the scheduler uses (reclaim.go).
func localFreeForLaunch(held heldVRAM) (uint64, bool) {
	free, ok := localVRAMFree()
	if !ok {
		return 0, false
	}
	total, haveTotal := localVRAMTotal()
	return reclaimable(free, held.LocalMiB, total, haveTotal), true
}

// intEnv reads a positive integer environment variable, or returns def.
func intEnv(key string, def int) int {
	if v, err := strconv.Atoi(envDefault(key, "")); err == nil && v > 0 {
		return v
	}
	return def
}

// modelNeedMiB is the memory a model needs when it is loaded whole, which is
// what the scheduler compares against a laptop's free VRAM to decide how many
// laptops to use. It is the larger of two figures:
//
//   - the estimator's total (weights, KV cache at ctx, compute buffers, CUDA
//     context), which grows with the context; and
//   - the older "file size x 1.15" rule, kept as a floor so this can only make
//     the scheduler more cautious than before, never less.
//
// The old rule alone ignored context completely: at 16,384 tokens a 3B model
// needs 3,933 MiB, but the rule said 2,215. It returns 0 when the file cannot be
// sized, which tells the scheduler to use every laptop as before.
//
// Compute buffers and the CUDA context of additional (remote) devices were not
// measured on this hardware, so for a split this is a floor, not a prediction.
func modelNeedMiB(path string, ctx, ubatch int) uint64 {
	fileMiB, ok := modelSizeMiB(path)
	if !ok {
		return 0
	}
	need := uint64(float64(fileMiB) * fitHeadroom)
	if g, err := readGGUF(path); err == nil {
		if est := g.estimate(g.Layers+1, ctx, ubatch).TotalMiB; est > need {
			need = est
		}
	}
	return need
}
