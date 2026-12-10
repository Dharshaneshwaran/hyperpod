package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

// sseChunk renders one OpenAI-style streaming chunk.
func sseChunk(content string, finish string) string {
	c := map[string]any{"delta": map[string]any{"content": content}}
	if finish != "" {
		c["finish_reason"] = finish
	}
	b, _ := json.Marshal(map[string]any{"choices": []any{c}})
	return "data: " + string(b) + "\n\n"
}

// A complete stream returns all text, the chunk count and the finish reason.
func TestStreamCompletionComplete(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, sseChunk("Hello", ""), sseChunk(" world", ""), sseChunk("", "stop"), "data: [DONE]\n\n")
	}))
	defer srv.Close()

	res, err := streamCompletion(context.Background(), srv.URL, "p", "", 10)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if res.Text != "Hello world" || res.Chunks != 2 || res.Finish != "stop" {
		t.Fatalf("got %+v", res)
	}
}

// A stream that dies mid-answer must return the partial text with an error,
// so the caller can resume from it rather than discard it.
func TestStreamCompletionBrokenKeepsPartial(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, sseChunk("1. Mercury", ""), sseChunk("\n2. Venus", ""))
		w.(http.Flusher).Flush()
		// Simulate the server process dying: hijack and close the connection.
		conn, _, _ := w.(http.Hijacker).Hijack()
		conn.Close()
	}))
	defer srv.Close()

	res, err := streamCompletion(context.Background(), srv.URL, "p", "", 10)
	if err == nil {
		t.Fatal("expected an error for a broken stream")
	}
	if res.Text != "1. Mercury\n2. Venus" || res.Chunks != 2 {
		t.Fatalf("partial output lost: %+v", res)
	}
}

// A resume request must carry the partial answer as a trailing assistant
// message, which is what triggers llama-server's assistant prefill.
func TestStreamCompletionSendsPartialAsAssistant(t *testing.T) {
	var got struct {
		Messages  []map[string]string `json:"messages"`
		MaxTokens int                 `json:"max_tokens"`
		Stream    bool                `json:"stream"`
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&got)
		fmt.Fprint(w, sseChunk(" Earth", "stop"), "data: [DONE]\n\n")
	}))
	defer srv.Close()

	if _, err := streamCompletion(context.Background(), srv.URL, "planets?", "1. Mercury\n2. Venus\n3.", 7); err != nil {
		t.Fatal(err)
	}
	if len(got.Messages) != 2 || got.Messages[1]["role"] != "assistant" ||
		got.Messages[1]["content"] != "1. Mercury\n2. Venus\n3." || got.MaxTokens != 7 || !got.Stream {
		t.Fatalf("bad resume request: %+v", got)
	}
}

// Output accumulates across attempts and the token budget shrinks with it.
func TestResumeStateAccumulates(t *testing.T) {
	st := &resumeState{}
	st.add(streamResult{Text: "abc", Chunks: 3})
	st.markFailure()
	st.markRecovered()
	st.add(streamResult{Text: "def", Chunks: 3})
	if st.partial() != "abcdef" || st.remaining(10) != 4 {
		t.Fatalf("got %q remaining %d", st.partial(), st.remaining(10))
	}
	if len(st.resumedAt) != 1 || st.resumedAt[0] != 3 || len(st.recovery) != 1 {
		t.Fatalf("resume bookkeeping wrong: %+v %+v", st.resumedAt, st.recovery)
	}
}
