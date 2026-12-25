package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// ---- a tiny GGUF writer, so the reader is tested without a real model -------

type ggufBuilder struct {
	kv      bytes.Buffer
	nKV     uint64
	tensors []struct {
		name string
		size uint64
	}
}

func (b *ggufBuilder) str(w *bytes.Buffer, s string) {
	_ = binary.Write(w, binary.LittleEndian, uint64(len(s)))
	w.WriteString(s)
}

func (b *ggufBuilder) putU32(key string, v uint32) {
	b.str(&b.kv, key)
	_ = binary.Write(&b.kv, binary.LittleEndian, uint32(ggufU32))
	_ = binary.Write(&b.kv, binary.LittleEndian, v)
	b.nKV++
}

func (b *ggufBuilder) putString(key, v string) {
	b.str(&b.kv, key)
	_ = binary.Write(&b.kv, binary.LittleEndian, uint32(ggufString))
	b.str(&b.kv, v)
	b.nKV++
}

// putStringArray writes an array of n short strings (the vocabulary).
func (b *ggufBuilder) putStringArray(key string, n int) {
	b.str(&b.kv, key)
	_ = binary.Write(&b.kv, binary.LittleEndian, uint32(ggufArray))
	_ = binary.Write(&b.kv, binary.LittleEndian, uint32(ggufString))
	_ = binary.Write(&b.kv, binary.LittleEndian, uint64(n))
	for i := 0; i < n; i++ {
		b.str(&b.kv, "t")
	}
	b.nKV++
}

func (b *ggufBuilder) tensor(name string, size uint64) {
	b.tensors = append(b.tensors, struct {
		name string
		size uint64
	}{name, size})
}

// build returns the file bytes. Tensor data is zero filled, each tensor
// starting on a 32-byte boundary like llama.cpp writes them.
func (b *ggufBuilder) build() []byte {
	var out bytes.Buffer
	out.WriteString("GGUF")
	_ = binary.Write(&out, binary.LittleEndian, uint32(3))
	_ = binary.Write(&out, binary.LittleEndian, uint64(len(b.tensors)))
	_ = binary.Write(&out, binary.LittleEndian, b.nKV)
	out.Write(b.kv.Bytes())
	var off uint64
	for _, t := range b.tensors {
		b.str(&out, t.name)
		_ = binary.Write(&out, binary.LittleEndian, uint32(1)) // one dimension
		_ = binary.Write(&out, binary.LittleEndian, uint64(1))
		_ = binary.Write(&out, binary.LittleEndian, uint32(0)) // type
		_ = binary.Write(&out, binary.LittleEndian, off)
		off += (t.size + 31) / 32 * 32
	}
	for out.Len()%32 != 0 {
		out.WriteByte(0)
	}
	out.Write(make([]byte, off))
	return out.Bytes()
}

// smallModel builds a 4-block model: blocks of 3200 bytes (2048 + 1152, both\n// multiples of the 32-byte alignment), a 6400-byte token
// embedding, a 3200-byte output.weight and a 64-byte output norm.
func smallModel(tied bool) *ggufBuilder {
	b := &ggufBuilder{}
	b.putString("general.architecture", "llama")
	b.putU32("llama.block_count", 4)
	b.putU32("llama.embedding_length", 64)
	b.putU32("llama.attention.head_count", 8)
	b.putU32("llama.attention.head_count_kv", 2)
	b.putU32("llama.context_length", 4096)
	b.putStringArray("tokenizer.ggml.tokens", 100)
	b.tensor("token_embd.weight", 6400)
	for i := 0; i < 4; i++ {
		b.tensor("blk."+string(rune('0'+i))+".attn_q.weight", 2048)
		b.tensor("blk."+string(rune('0'+i))+".ffn_down.weight", 1152)
	}
	b.tensor("output_norm.weight", 64)
	if !tied {
		b.tensor("output.weight", 3200)
	}
	return b
}

func writeModel(t *testing.T, b *ggufBuilder) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "m.gguf")
	if err := os.WriteFile(path, b.build(), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestReadGGUFParsesArchitectureAndTensorSizes(t *testing.T) {
	info, err := readGGUF(writeModel(t, smallModel(false)))
	if err != nil {
		t.Fatal(err)
	}
	if info.Arch != "llama" || info.Layers != 4 || info.Embd != 64 || info.HeadsKV != 2 {
		t.Fatalf("architecture wrong: %+v", info)
	}
	// head_dim is derived: 64 / 8 heads = 8.
	if info.KeyLen != 8 || info.ValueLen != 8 {
		t.Fatalf("key/value length = %d/%d, want 8/8", info.KeyLen, info.ValueLen)
	}
	if info.Vocab != 100 || info.CtxTrain != 4096 {
		t.Fatalf("vocab/ctx = %d/%d", info.Vocab, info.CtxTrain)
	}
	for i, b := range info.BlockBytes {
		if b != 3200 {
			t.Fatalf("block %d = %d bytes, want 3200", i, b)
		}
	}
	if info.EmbedBytes != 6400 {
		t.Fatalf("embedding = %d, want 6400", info.EmbedBytes)
	}
	// output_norm (64, padded to 96) + output.weight (3200): the last tensor
	// runs to end of file, the first to the next offset.
	if info.TiedEmbeddings {
		t.Fatal("a model with output.weight must not be reported as tied")
	}
	if info.OutputBytes < 3264 || info.OutputBytes > 3264+32 {
		t.Fatalf("output stage = %d bytes, want about 3264", info.OutputBytes)
	}
}

func TestReadGGUFDetectsTiedEmbeddings(t *testing.T) {
	info, err := readGGUF(writeModel(t, smallModel(true)))
	if err != nil {
		t.Fatal(err)
	}
	if !info.TiedEmbeddings {
		t.Fatal("no output.weight means the embedding is reused as the output projection")
	}
}

func TestReadGGUFRejectsWhatItDoesNotUnderstand(t *testing.T) {
	good := smallModel(false).build()
	cases := map[string][]byte{
		"empty":         {},
		"not gguf":      []byte("hello world, this is not a model"),
		"truncated":     good[:40],
		"bad version":   append([]byte("GGUF\x09\x00\x00\x00"), good[8:]...),
		"huge tensors":  append(append([]byte("GGUF\x03\x00\x00\x00"), 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f), good[16:]...),
		"huge metadata": append(append(append([]byte("GGUF\x03\x00\x00\x00"), good[8:16]...), 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f), good[24:]...),
	}
	for name, data := range cases {
		path := filepath.Join(t.TempDir(), "bad.gguf")
		if err := os.WriteFile(path, data, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, err := readGGUF(path); err == nil {
			t.Errorf("%s: expected an error, got none", name)
		}
	}
	if _, err := readGGUF(filepath.Join(t.TempDir(), "missing.gguf")); err == nil {
		t.Error("a missing file must be an error")
	}
}

func TestReadGGUFRejectsPerLayerHeadCounts(t *testing.T) {
	b := &ggufBuilder{}
	b.putString("general.architecture", "llama")
	b.putU32("llama.block_count", 2)
	b.putU32("llama.embedding_length", 64)
	b.putU32("llama.attention.head_count", 8)
	// head_count_kv as an array: a model this estimator cannot size honestly.
	b.str(&b.kv, "llama.attention.head_count_kv")
	_ = binary.Write(&b.kv, binary.LittleEndian, uint32(ggufArray))
	_ = binary.Write(&b.kv, binary.LittleEndian, uint32(ggufU32))
	_ = binary.Write(&b.kv, binary.LittleEndian, uint64(2))
	_ = binary.Write(&b.kv, binary.LittleEndian, uint32(2))
	_ = binary.Write(&b.kv, binary.LittleEndian, uint32(4))
	b.nKV++
	b.putStringArray("tokenizer.ggml.tokens", 10)
	b.tensor("token_embd.weight", 100)
	if _, err := readGGUF(writeModel(t, b)); err == nil {
		t.Fatal("per-layer head_count_kv should be refused, not guessed")
	}
}

// ---- the estimator -----------------------------------------------------------

// A model whose numbers are easy to check by hand.
func handModel() *ggufInfo {
	return &ggufInfo{
		Layers: 4, Embd: 64, HeadsKV: 2, KeyLen: 8, ValueLen: 8, Vocab: 100,
		BlockBytes:  []uint64{1 << 20, 1 << 20, 1 << 20, 1 << 20}, // 1 MiB each
		OutputBytes: 2 << 20, EmbedBytes: 4 << 20,
	}
}

func TestEstimateCountsTheOutputStageAsOneLayer(t *testing.T) {
	g := handModel()
	// -ngl 1 puts only the output stage on the GPU; -ngl 3 adds two blocks.
	if e := g.estimate(1, 0, 1); e.BlocksOnGPU != 0 || e.WeightsMiB != 2 {
		t.Fatalf("ngl 1: %+v", e)
	}
	if e := g.estimate(3, 0, 1); e.BlocksOnGPU != 2 || e.WeightsMiB != 4 {
		t.Fatalf("ngl 3: %+v", e)
	}
	full := g.estimate(99, 0, 1)
	if !full.FullyOffload || full.BlocksOnGPU != 4 || full.NGL != 5 {
		t.Fatalf("ngl 99 should clamp to layers+1: %+v", full)
	}
	if e := g.estimate(0, 2048, 512); e.TotalMiB != 0 {
		t.Fatalf("nothing offloaded must cost nothing on the GPU: %+v", e)
	}
	if e := g.estimate(-3, 2048, 512); e.TotalMiB != 0 {
		t.Fatalf("a negative ngl must cost nothing: %+v", e)
	}
}

func TestEstimateTiedEmbeddingsAddTheEmbeddingToTheGPU(t *testing.T) {
	g := handModel()
	untied := g.estimate(99, 0, 1).WeightsMiB // 4 blocks + 2 output = 6
	g.TiedEmbeddings = true
	tied := g.estimate(99, 0, 1).WeightsMiB // + the 4 MiB embedding reused as output
	if untied != 6 || tied != 10 {
		t.Fatalf("untied=%d tied=%d, want 6 and 10", untied, tied)
	}
}

func TestEstimateKVCacheFormula(t *testing.T) {
	g := handModel()
	// 4 blocks x ctx 2048 x 2 kv heads x (8+8) x 2 bytes = 524288 B = 0.5 MiB
	// rounded up to 1.
	if e := g.estimate(99, 2048, 1); e.KVMiB != 1 {
		t.Fatalf("kv = %d, want 1", e.KVMiB)
	}
	// Doubling the context doubles the cache.
	a, b := g.estimate(99, 65536, 1).KVMiB, g.estimate(99, 131072, 1).KVMiB
	if b != 2*a {
		t.Fatalf("kv should scale with context: %d then %d", a, b)
	}
	// Fewer blocks on the GPU means a smaller cache on the GPU.
	if g.estimate(3, 65536, 1).KVMiB*2 != g.estimate(5, 65536, 1).KVMiB {
		t.Fatal("kv should scale with the blocks on the GPU")
	}
}

func TestEstimateComputeBufferScalesWithMicroBatch(t *testing.T) {
	g := &ggufInfo{Layers: 2, Embd: 4096, HeadsKV: 1, KeyLen: 1, ValueLen: 1, Vocab: 128256,
		BlockBytes: []uint64{0, 0}}
	small, large := g.estimate(99, 1, 128).ComputeMiB, g.estimate(99, 1, 512).ComputeMiB
	if large < 3*small || large > 5*small {
		t.Fatalf("compute should grow about 4x from ub 128 to 512: %d -> %d", small, large)
	}
	if got := g.estimate(99, 1, 0).ComputeMiB; got != large {
		t.Fatalf("ub 0 should mean llama.cpp's default 512: %d vs %d", got, large)
	}
}

func TestFitLayersPicksTheLargestThatFits(t *testing.T) {
	g := handModel()
	for n := 1; n <= 5; n++ {
		e := g.estimate(n, 0, 1)
		if got := g.fitLayers(e.TotalMiB, 0, 1); got != n {
			t.Errorf("free = estimate(%d) = %d MiB: fitLayers = %d, want %d", n, e.TotalMiB, got, n)
		}
		if n > 1 {
			if got := g.fitLayers(e.TotalMiB-1, 0, 1); got != n-1 {
				t.Errorf("one MiB short of %d layers: fitLayers = %d, want %d", n, got, n-1)
			}
		}
	}
	if got := g.fitLayers(1, 0, 1); got != 0 {
		t.Errorf("1 MiB free should fit no layers, got %d", got)
	}
	if got := g.fitLayers(1<<20, 0, 1); got != 5 {
		t.Errorf("plenty of room should offload everything (5), got %d", got)
	}
}

// TestEstimateMatchesMeasuredMemory is the reason the estimator exists. Each row
// in testdata/heldout_measured.json was measured with llama-server on an
// RTX 3050 after the model was written down, on settings the formula was not
// fitted to (see test/phase10-single-gpu-baseline.log). The prediction must
// match llama.cpp's own per-component figures and must never be below what the
// driver reported, which is the direction that would let a load run out of
// memory.
func TestEstimateMatchesMeasuredMemory(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("testdata", "heldout_measured.json"))
	if err != nil {
		t.Fatal(err)
	}
	var rows []struct {
		Model       string  `json:"model"`
		NGL         int     `json:"ngl"`
		Ctx         int     `json:"ctx"`
		UBatch      int     `json:"ubatch"`
		WeightsMiB  float64 `json:"weights_mib"`
		KVMiB       float64 `json:"kv_mib"`
		ComputeMiB  float64 `json:"compute_mib"`
		DriverDelta float64 `json:"driver_delta_mib"`
	}
	if err := json.Unmarshal(raw, &rows); err != nil {
		t.Fatal(err)
	}
	if len(rows) < 8 {
		t.Fatalf("expected the 8 measured configurations, found %d", len(rows))
	}
	modelDir := os.Getenv("HYPERPOD_TEST_MODEL_DIR")
	if modelDir == "" {
		modelDir = filepath.Join("..", "test", "models")
	}
	ran := 0
	for _, r := range rows {
		info, err := readGGUF(filepath.Join(modelDir, r.Model))
		if err != nil {
			continue // model files are not in the repository
		}
		ran++
		e := info.estimate(r.NGL, r.Ctx, r.UBatch)
		if d := float64(e.WeightsMiB) - r.WeightsMiB; d < -0.5 || d > 1 {
			t.Errorf("%s ngl %d: weights estimate %d vs measured %.1f MiB", r.Model, r.NGL, e.WeightsMiB, r.WeightsMiB)
		}
		if d := float64(e.KVMiB) - r.KVMiB; d < -0.5 || d > 1 {
			t.Errorf("%s ngl %d ctx %d: kv estimate %d vs measured %.1f MiB", r.Model, r.NGL, r.Ctx, e.KVMiB, r.KVMiB)
		}
		if float64(e.TotalMiB) < r.DriverDelta {
			t.Errorf("%s ngl %d ctx %d ub %d: estimate %d MiB is BELOW the driver's %.0f MiB",
				r.Model, r.NGL, r.Ctx, r.UBatch, e.TotalMiB, r.DriverDelta)
		}
		if over := (float64(e.TotalMiB) - r.DriverDelta) / r.DriverDelta; over > 0.07 {
			t.Errorf("%s ngl %d ctx %d ub %d: estimate %d MiB is %.1f%% above the driver's %.0f MiB",
				r.Model, r.NGL, r.Ctx, r.UBatch, e.TotalMiB, over*100, r.DriverDelta)
		}
	}
	if ran == 0 {
		t.Skip("no model files available; set HYPERPOD_TEST_MODEL_DIR to run the measured comparison")
	}
}
