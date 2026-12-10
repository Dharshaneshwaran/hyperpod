// HyperPod Controller — resume-from-point recovery (level 1: re-prefill).
//
// Before this, recovery was restart-and-retry: when a node died mid-answer the
// tokens already generated were thrown away and the whole request ran again.
//
// Now the controller streams every answer and keeps the text generated so far.
// When the pipeline dies, it is rebuilt as before, and the request is resent
// with that partial text as a trailing assistant message. llama-server's
// assistant prefill (on by default) then continues the answer from where it
// stopped instead of starting over.
//
// What this does NOT do, stated so it is not over-claimed:
//   - The KV cache is not preserved. The new pipeline re-processes the prompt
//     plus the partial answer as one batched prefill.
//   - Continuation is at text level. The partial text is re-tokenised, which
//     can differ from the original tokens at the join.
//   - The continued answer is not guaranteed to be token-identical to an
//     uninterrupted run: a different split changes floating-point rounding,
//     and sampling state is not carried across.
//   - Generated-token counts are streamed-chunk counts. llama-server normally
//     sends one token per chunk, so this is close to, not exactly, tokens.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// streamResult is what one streamed attempt produced before it ended.
type streamResult struct {
	Text   string // continuation text produced by this attempt only
	Chunks int    // number of content chunks received (~ tokens)
	Finish string // llama.cpp finish_reason; empty if the stream broke
}

// streamClient has no overall timeout, because a long answer on a slow split
// can legitimately take minutes. It only bounds the wait for response headers.
var streamClient = &http.Client{
	Transport: &http.Transport{ResponseHeaderTimeout: 180 * time.Second},
}

// streamCompletion sends prompt (plus an optional partial answer to continue)
// to llama-server with stream=true. It returns whatever arrived, even on error,
// so the caller can keep partial output when a node dies mid-stream.
func streamCompletion(ctx context.Context, base, prompt, partial string, maxTokens int) (streamResult, error) {
	var res streamResult
	msgs := []map[string]string{{"role": "user", "content": prompt}}
	if partial != "" {
		msgs = append(msgs, map[string]string{"role": "assistant", "content": partial})
	}
	body, _ := json.Marshal(map[string]any{
		"messages":   msgs,
		"max_tokens": maxTokens,
		"stream":     true,
	})
	req, _ := http.NewRequestWithContext(ctx, http.MethodPost, base+"/v1/chat/completions", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	resp, err := streamClient.Do(req)
	if err != nil {
		return res, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		return res, fmt.Errorf("llama-server status %d: %s", resp.StatusCode, string(raw))
	}

	var sb strings.Builder
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64*1024), 1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			res.Text = sb.String()
			return res, nil
		}
		var chunk struct {
			Choices []struct {
				Delta struct {
					Content *string `json:"content"`
				} `json:"delta"`
				FinishReason *string `json:"finish_reason"`
			} `json:"choices"`
		}
		if json.Unmarshal([]byte(data), &chunk) != nil || len(chunk.Choices) == 0 {
			continue
		}
		c := chunk.Choices[0]
		if c.Delta.Content != nil && *c.Delta.Content != "" {
			sb.WriteString(*c.Delta.Content)
			res.Chunks++
		}
		if c.FinishReason != nil && *c.FinishReason != "" {
			res.Finish = *c.FinishReason
		}
	}
	res.Text = sb.String()
	if err := sc.Err(); err != nil {
		return res, err
	}
	if res.Finish == "" {
		// The connection closed without [DONE] or a finish reason: the
		// server went away mid-answer.
		return res, io.ErrUnexpectedEOF
	}
	return res, nil
}

// resumeState accumulates one request's output across pipeline generations.
type resumeState struct {
	text      strings.Builder
	chunks    int
	resumedAt []int     // chunk counts at which a resume happened
	recovery  []float64 // seconds from detected failure to rebuilt pipeline ready
	failedAt  time.Time // zero unless a failure is awaiting recovery
}

func (r *resumeState) partial() string { return r.text.String() }

// add records one attempt's output.
func (r *resumeState) add(res streamResult) {
	r.text.WriteString(res.Text)
	r.chunks += res.Chunks
}

// markFailure records that the pipeline died after r.chunks chunks.
func (r *resumeState) markFailure() {
	r.resumedAt = append(r.resumedAt, r.chunks)
	r.failedAt = time.Now()
}

// markRecovered records how long the rebuild took, once the pipeline is ready.
func (r *resumeState) markRecovered() {
	if r.failedAt.IsZero() {
		return
	}
	r.recovery = append(r.recovery, time.Since(r.failedAt).Seconds())
	r.failedAt = time.Time{}
}

// remaining is how many tokens may still be generated under the caller's limit.
func (r *resumeState) remaining(limit int) int { return limit - r.chunks }
