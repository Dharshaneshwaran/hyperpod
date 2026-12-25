// HyperPod Controller — bearer-token authentication for the HTTP API.
//
// When HYPERPOD_API_TOKEN is set, every endpoint requires
//
//	Authorization: Bearer <token>
//
// and a request without it gets HTTP 401. When it is unset the API stays open,
// exactly as before, and the controller logs a warning at startup so that is a
// visible choice rather than a silent one.
//
// What this does NOT protect, stated so it is not over-claimed:
//   - UDP discovery (port 50999) still auto-registers any worker that
//     broadcasts, because a broadcast cannot carry a token.
//   - The ggml-rpc-server port (50052) is llama.cpp's own and has no
//     authentication or encryption at all.
//   - The token travels in clear text over plain HTTP. It stops casual and
//     accidental access on a trusted LAN; it does not stop someone who can read
//     the network. Use a VPN or TLS terminator for anything more.

package main

import (
	"crypto/sha256"
	"crypto/subtle"
	"net/http"
	"os"
	"strings"
)

// apiTokenFromEnv returns the configured API token, or "" when none is set.
func apiTokenFromEnv() string {
	return strings.TrimSpace(os.Getenv("HYPERPOD_API_TOKEN"))
}

// bearerMatches reports whether an Authorization header carries token. The
// scheme name is case-insensitive (RFC 7235). Both sides are hashed first so
// the comparison takes the same time whatever the lengths.
func bearerMatches(header, token string) bool {
	scheme, credentials, found := strings.Cut(strings.TrimSpace(header), " ")
	if !found || !strings.EqualFold(scheme, "Bearer") {
		return false
	}
	got := sha256.Sum256([]byte(strings.TrimSpace(credentials)))
	want := sha256.Sum256([]byte(token))
	return subtle.ConstantTimeCompare(got[:], want[:]) == 1
}

// requireToken rejects requests that do not carry token. An empty token means
// authentication is off and every request passes.
//
// It is meant to sit inside withCORS, so the browser's preflight (OPTIONS) is
// answered before this runs and a 401 still carries the CORS headers the
// dashboard needs to read it.
func requireToken(token string, next http.Handler) http.Handler {
	if token == "" {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !bearerMatches(r.Header.Get("Authorization"), token) {
			w.Header().Set("WWW-Authenticate", `Bearer realm="hyperpod"`)
			writeJSON(w, http.StatusUnauthorized, map[string]any{"ok": false, "error": "unauthorized"})
			return
		}
		next.ServeHTTP(w, r)
	})
}
