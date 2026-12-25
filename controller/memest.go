// HyperPod Controller — predicted GPU memory for a model, from its GGUF file.
//
// The older rule was "file size x 1.15". Measured on an RTX 3050, that is wrong
// in both directions: it ignores the KV cache (which grows with context and
// reaches 896 MiB for a 3B model at 8192 tokens) and it ignores that Q4_K_M
// files keep a few tensors at higher precision, so layers are not equal in size.
//
// This predicts what llama.cpp will actually place on one GPU for a given
// number of offloaded layers, context size and micro-batch. Every term was read
// off llama.cpp's own log and the driver's memory counter, then checked on
// configurations that were not used to derive it (test/phase10-*.log):
//
//	weights   the exact bytes of the tensors on the GPU. llama.cpp counts the
//	          output stage as one extra "layer", so -ngl N puts the output stage
//	          and the last N-1 transformer blocks on the GPU. With tied
//	          embeddings (Llama 3.2 1B and 3B) the GPU holds a copy of the token
//	          embedding as its output projection.
//	KV cache  ctx x kv_heads x (key_len + value_len) x 2 bytes, for each block
//	          on the GPU. Assumes the default f16 cache.
//	compute   the logits buffer, ubatch x (vocab + embd) x 4 bytes, plus a
//	          margin because the 3B model measured 9% above that.
//	overhead  the CUDA context, 79 MiB measured here and rounded up.
//
// Limits, stated so they are not over-claimed: llama-family dense models only
// (other architectures may place tensors differently); f16 KV cache only;
// numbers come from one GPU generation and one llama.cpp build (8986).

package main

import "math"

const (
	// cudaContextMiB is the per-process CUDA context. Measured 78-79.5 MiB.
	cudaContextMiB = 80
	// computeSlack covers the compute-buffer variation seen across models.
	computeSlack = 1.10
	// defaultCtx and defaultUBatch are llama-server's own defaults for -ub, and
	// HyperPod's default context.
	defaultUBatch = 512
)

// memEstimate is the predicted GPU memory for one offload setting, in MiB.
type memEstimate struct {
	NGL          int // -ngl value this describes, clamped to 0..layers+1
	BlocksOnGPU  int
	WeightsMiB   uint64
	KVMiB        uint64
	ComputeMiB   uint64
	OverheadMiB  uint64
	TotalMiB     uint64
	FullyOffload bool // every block and the output stage are on the GPU
}

func ceilMiB(bytes float64) uint64 {
	return uint64(math.Ceil(bytes / (1 << 20)))
}

// estimate predicts GPU memory when ngl layers are offloaded at the given
// context size and micro-batch. ngl <= 0 means nothing is offloaded.
func (g *ggufInfo) estimate(ngl, ctx, ubatch int) memEstimate {
	if ubatch <= 0 {
		ubatch = defaultUBatch
	}
	maxNGL := g.Layers + 1
	if ngl > maxNGL {
		ngl = maxNGL
	}
	if ngl <= 0 {
		return memEstimate{}
	}
	blocks := ngl - 1
	if blocks > g.Layers {
		blocks = g.Layers
	}

	var weights uint64
	for i := g.Layers - blocks; i < g.Layers; i++ {
		weights += g.BlockBytes[i]
	}
	weights += g.OutputBytes + g.OtherBytes
	if g.TiedEmbeddings {
		weights += g.EmbedBytes // the output projection reuses the embedding
	}

	kv := float64(blocks) * float64(ctx) * float64(g.HeadsKV) * float64(g.KeyLen+g.ValueLen) * 2
	compute := float64(ubatch) * float64(g.Vocab+g.Embd) * 4 * computeSlack

	e := memEstimate{
		NGL:          ngl,
		BlocksOnGPU:  blocks,
		WeightsMiB:   ceilMiB(float64(weights)),
		KVMiB:        ceilMiB(kv),
		ComputeMiB:   ceilMiB(compute),
		OverheadMiB:  cudaContextMiB,
		FullyOffload: ngl >= maxNGL,
	}
	e.TotalMiB = e.WeightsMiB + e.KVMiB + e.ComputeMiB + e.OverheadMiB
	return e
}

// fitLayers is the largest -ngl whose predicted memory stays within freeMiB.
// It returns 0 when not even the output stage fits, meaning the model should
// run on the CPU.
//
// Going one layer over is not graceful: on Windows the driver silently moves
// the excess into shared system memory over PCIe, and the 8B model measured
// 9 tok/s with every layer requested against 15 tok/s with the layers that fit.
func (g *ggufInfo) fitLayers(freeMiB uint64, ctx, ubatch int) int {
	best := 0
	for n := 1; n <= g.Layers+1; n++ {
		if g.estimate(n, ctx, ubatch).TotalMiB > freeMiB {
			break
		}
		best = n
	}
	return best
}
