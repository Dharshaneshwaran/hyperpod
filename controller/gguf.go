// HyperPod Controller — GGUF header reader.
//
// Reads only what memory accounting needs from a model file: the architecture
// numbers (layers, heads, embedding width, vocabulary) and the size in bytes of
// every tensor. It never loads weights, so it takes milliseconds on a 5 GB file.
//
// Tensor sizes come from the offsets in the file's own tensor table, so they
// include padding and match what llama.cpp will actually place on a device.
// That matters: a quantised model's layers are not the same size (a Q4_K_M file
// keeps some tensors at higher precision), so "file size / layer count" is
// wrong per layer.
//
// Anything this reader does not understand it reports as an error instead of
// guessing, and callers fall back to the older file-size rule.

package main

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"regexp"
	"sort"
	"strconv"
)

// ggufInfo is the part of a GGUF file that memory accounting reads.
type ggufInfo struct {
	Arch      string
	FileBytes int64

	Layers   int // transformer blocks
	Embd     int // embedding width
	HeadsKV  int // key/value heads (equals attention heads without GQA)
	KeyLen   int // per-head key width
	ValueLen int // per-head value width
	Vocab    int // vocabulary size
	CtxTrain int // context length the model was trained with

	// BlockBytes[i] is the total size of every tensor named blk.<i>.*.
	BlockBytes []uint64
	// OutputBytes is every tensor that belongs to the output stage and is not
	// the token embedding: output_norm.weight and, when present, output.weight.
	OutputBytes uint64
	// EmbedBytes is the token embedding. llama.cpp keeps it in system memory.
	EmbedBytes uint64
	// TiedEmbeddings is true when there is no separate output.weight, so the
	// output projection reuses the token embedding (Llama 3.2 1B and 3B).
	TiedEmbeddings bool
	// OtherBytes is any tensor not claimed above (for example rope frequency
	// factors). Counted with the output stage, which is the conservative side.
	OtherBytes uint64
}

var blkRe = regexp.MustCompile(`^blk\.(\d+)\.`)

// ggufValue types, from the GGUF specification.
const (
	ggufU8 = iota
	ggufI8
	ggufU16
	ggufI16
	ggufU32
	ggufI32
	ggufF32
	ggufBool
	ggufString
	ggufArray
	ggufU64
	ggufI64
	ggufF64
)

// ggufReader counts consumed bytes so the tensor data offset can be computed.
type ggufReader struct {
	r   *bufio.Reader
	pos int64
}

func (g *ggufReader) read(p []byte) error {
	n, err := io.ReadFull(g.r, p)
	g.pos += int64(n)
	return err
}

func (g *ggufReader) u32() (uint32, error) {
	var b [4]byte
	if err := g.read(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b[:]), nil
}

func (g *ggufReader) u64() (uint64, error) {
	var b [8]byte
	if err := g.read(b[:]); err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b[:]), nil
}

// sane bounds a length read from the file so a corrupt header cannot make the
// reader allocate or skip an absurd amount.
func sane(n uint64, limit uint64, what string) (uint64, error) {
	if n > limit {
		return 0, fmt.Errorf("gguf: %s of %d is not plausible", what, n)
	}
	return n, nil
}

func (g *ggufReader) str(keep bool) (string, error) {
	n, err := g.u64()
	if err != nil {
		return "", err
	}
	if _, err := sane(n, 1<<28, "string length"); err != nil {
		return "", err
	}
	if !keep {
		d, err := g.r.Discard(int(n))
		g.pos += int64(d)
		return "", err
	}
	b := make([]byte, n)
	if err := g.read(b); err != nil {
		return "", err
	}
	return string(b), nil
}

func scalarSize(t uint32) (int, bool) {
	switch t {
	case ggufU8, ggufI8, ggufBool:
		return 1, true
	case ggufU16, ggufI16:
		return 2, true
	case ggufU32, ggufI32, ggufF32:
		return 4, true
	case ggufU64, ggufI64, ggufF64:
		return 8, true
	}
	return 0, false
}

// kvValue is what the reader keeps of one metadata value.
type kvValue struct {
	isInt    bool
	n        uint64 // the integer, when isInt
	s        string // the string, when it was kept
	isArray  bool
	arrayLen uint64
}

// skipValue reads one value of type t. Integers and short strings are kept;
// arrays are measured and skipped.
func (g *ggufReader) value(t uint32, keepStr bool) (kvValue, error) {
	switch t {
	case ggufString:
		s, err := g.str(keepStr)
		return kvValue{s: s}, err
	case ggufArray:
		et, err := g.u32()
		if err != nil {
			return kvValue{}, err
		}
		n, err := g.u64()
		if err != nil {
			return kvValue{}, err
		}
		if _, err := sane(n, 1<<31, "array length"); err != nil {
			return kvValue{}, err
		}
		if sz, ok := scalarSize(et); ok {
			d, err := g.r.Discard(int(n) * sz)
			g.pos += int64(d)
			return kvValue{isArray: true, arrayLen: n}, err
		}
		if et != ggufString {
			return kvValue{}, fmt.Errorf("gguf: unsupported array element type %d", et)
		}
		for i := uint64(0); i < n; i++ {
			if _, err := g.str(false); err != nil {
				return kvValue{}, err
			}
		}
		return kvValue{isArray: true, arrayLen: n}, nil
	}
	sz, ok := scalarSize(t)
	if !ok {
		return kvValue{}, fmt.Errorf("gguf: unknown value type %d", t)
	}
	var buf [8]byte
	if err := g.read(buf[:sz]); err != nil {
		return kvValue{}, err
	}
	switch t {
	case ggufU8, ggufU16, ggufU32, ggufU64, ggufBool:
		var v uint64
		for i := sz - 1; i >= 0; i-- {
			v = v<<8 | uint64(buf[i])
		}
		return kvValue{isInt: true, n: v}, nil
	case ggufI8, ggufI16, ggufI32, ggufI64:
		var v uint64
		for i := sz - 1; i >= 0; i-- {
			v = v<<8 | uint64(buf[i])
		}
		if int64(v<<(64-8*uint(sz)))>>(64-8*uint(sz)) < 0 {
			return kvValue{}, nil // negative: not a size we use
		}
		return kvValue{isInt: true, n: v}, nil
	}
	return kvValue{}, nil // floats are not needed
}

// readGGUF parses path. It returns an error for anything unexpected.
func readGGUF(path string) (*ggufInfo, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	g := &ggufReader{r: bufio.NewReaderSize(f, 1<<20)}

	var magic [4]byte
	if err := g.read(magic[:]); err != nil || string(magic[:]) != "GGUF" {
		return nil, errors.New("gguf: not a GGUF file")
	}
	version, err := g.u32()
	if err != nil {
		return nil, err
	}
	if version < 2 || version > 3 {
		return nil, fmt.Errorf("gguf: unsupported version %d", version)
	}
	nTensors, err := g.u64()
	if err != nil {
		return nil, err
	}
	nKV, err := g.u64()
	if err != nil {
		return nil, err
	}
	if _, err := sane(nTensors, 1<<22, "tensor count"); err != nil {
		return nil, err
	}
	if _, err := sane(nKV, 1<<22, "metadata count"); err != nil {
		return nil, err
	}

	kv := make(map[string]kvValue)
	for i := uint64(0); i < nKV; i++ {
		key, err := g.str(true)
		if err != nil {
			return nil, err
		}
		t, err := g.u32()
		if err != nil {
			return nil, err
		}
		v, err := g.value(t, key == "general.architecture")
		if err != nil {
			return nil, fmt.Errorf("gguf: reading %q: %w", key, err)
		}
		kv[key] = v
	}

	type tensorRec struct {
		name   string
		offset uint64
	}
	tensors := make([]tensorRec, 0, nTensors)
	for i := uint64(0); i < nTensors; i++ {
		name, err := g.str(true)
		if err != nil {
			return nil, err
		}
		nd, err := g.u32()
		if err != nil {
			return nil, err
		}
		if nd > 8 {
			return nil, fmt.Errorf("gguf: tensor %q has %d dimensions", name, nd)
		}
		for d := uint32(0); d < nd; d++ {
			if _, err := g.u64(); err != nil {
				return nil, err
			}
		}
		if _, err := g.u32(); err != nil { // tensor type
			return nil, err
		}
		off, err := g.u64()
		if err != nil {
			return nil, err
		}
		tensors = append(tensors, tensorRec{name, off})
	}

	align := uint64(32)
	if v, ok := kv["general.alignment"]; ok && v.isInt && v.n > 0 {
		align = v.n
	}
	dataStart := (uint64(g.pos) + align - 1) / align * align
	if int64(dataStart) > st.Size() {
		return nil, errors.New("gguf: tensor data starts beyond the end of the file")
	}

	// A tensor spans from its offset to the next one's, the last to end of file.
	sort.Slice(tensors, func(i, j int) bool { return tensors[i].offset < tensors[j].offset })
	dataBytes := uint64(st.Size()) - dataStart

	arch := kv["general.architecture"].s
	if arch == "" {
		return nil, errors.New("gguf: no general.architecture")
	}
	num := func(suffix string) (int, bool) {
		v, ok := kv[arch+"."+suffix]
		if !ok || !v.isInt || v.n == 0 || v.n > 1<<31 {
			return 0, false
		}
		return int(v.n), true
	}
	info := &ggufInfo{Arch: arch, FileBytes: st.Size()}
	var ok bool
	if info.Layers, ok = num("block_count"); !ok {
		return nil, errors.New("gguf: no block_count")
	}
	if info.Embd, ok = num("embedding_length"); !ok {
		return nil, errors.New("gguf: no embedding_length")
	}
	heads, ok := num("attention.head_count")
	if !ok {
		return nil, errors.New("gguf: no attention.head_count (per-layer head counts are not supported)")
	}
	if info.HeadsKV, ok = num("attention.head_count_kv"); !ok {
		if _, isArr := kv[arch+".attention.head_count_kv"]; isArr && kv[arch+".attention.head_count_kv"].isArray {
			return nil, errors.New("gguf: per-layer head_count_kv is not supported")
		}
		info.HeadsKV = heads // no GQA key: one K/V head per attention head
	}
	if info.KeyLen, ok = num("attention.key_length"); !ok {
		info.KeyLen = info.Embd / heads
	}
	if info.ValueLen, ok = num("attention.value_length"); !ok {
		info.ValueLen = info.KeyLen
	}
	info.CtxTrain, _ = num("context_length")
	if v, ok := kv["tokenizer.ggml.tokens"]; ok && v.isArray {
		info.Vocab = int(v.arrayLen)
	} else if info.Vocab, ok = num("vocab_size"); !ok {
		return nil, errors.New("gguf: cannot determine the vocabulary size")
	}

	info.BlockBytes = make([]uint64, info.Layers)
	hasOutputWeight := false
	for i, t := range tensors {
		end := dataBytes
		if i+1 < len(tensors) {
			end = tensors[i+1].offset
		}
		if t.offset > end || end > dataBytes {
			return nil, fmt.Errorf("gguf: tensor %q has an impossible extent", t.name)
		}
		size := end - t.offset
		switch {
		case blkRe.MatchString(t.name):
			idx, _ := strconv.Atoi(blkRe.FindStringSubmatch(t.name)[1])
			if idx >= info.Layers {
				return nil, fmt.Errorf("gguf: tensor %q is beyond block_count %d", t.name, info.Layers)
			}
			info.BlockBytes[idx] += size
		case t.name == "token_embd.weight":
			info.EmbedBytes += size
		case t.name == "output.weight":
			hasOutputWeight = true
			info.OutputBytes += size
		case t.name == "output_norm.weight":
			info.OutputBytes += size
		default:
			info.OtherBytes += size
		}
	}
	info.TiedEmbeddings = !hasOutputWeight
	return info, nil
}
