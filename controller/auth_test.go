package main

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestBearerMatches(t *testing.T) {
	const token = "s3cret-token"
	for _, tc := range []struct {
		name, header string
		want         bool
	}{
		{"exact", "Bearer s3cret-token", true},
		{"scheme is case-insensitive", "bearer s3cret-token", true},
		{"surrounding spaces", "  Bearer   s3cret-token  ", true},
		{"wrong token", "Bearer nope", false},
		{"token is a prefix of the real one", "Bearer s3cret", false},
		{"real token with extra characters", "Bearer s3cret-token-extra", false},
		{"no header", "", false},
		{"scheme only", "Bearer", false},
		{"empty credentials", "Bearer ", false},
		{"wrong scheme", "Basic s3cret-token", false},
		{"bare token without a scheme", "s3cret-token", false},
	} {
		if got := bearerMatches(tc.header, token); got != tc.want {
			t.Errorf("%s: bearerMatches(%q) = %v, want %v", tc.name, tc.header, got, tc.want)
		}
	}
}

func okHandler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("reached"))
	})
}

func do(h http.Handler, method, path, authorization string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, path, strings.NewReader(""))
	if authorization != "" {
		req.Header.Set("Authorization", authorization)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func TestRequireTokenIsOffWhenNoTokenIsConfigured(t *testing.T) {
	h := requireToken("", okHandler())
	if rec := do(h, http.MethodGet, "/status", ""); rec.Code != http.StatusOK {
		t.Fatalf("with no token configured the API must stay open, got %d", rec.Code)
	}
}

func TestRequireTokenRejectsAndAccepts(t *testing.T) {
	h := requireToken("s3cret-token", okHandler())

	rec := do(h, http.MethodGet, "/status", "")
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("no header: got %d, want 401", rec.Code)
	}
	if got := rec.Header().Get("WWW-Authenticate"); !strings.HasPrefix(got, "Bearer") {
		t.Fatalf("WWW-Authenticate = %q", got)
	}
	if strings.Contains(rec.Body.String(), "reached") {
		t.Fatalf("handler ran for an unauthenticated request")
	}
	if !strings.Contains(rec.Body.String(), `"ok":false`) {
		t.Fatalf("401 body should be the controller's JSON error shape: %s", rec.Body.String())
	}

	if rec := do(h, http.MethodGet, "/status", "Bearer wrong"); rec.Code != http.StatusUnauthorized {
		t.Fatalf("wrong token: got %d, want 401", rec.Code)
	}
	if rec := do(h, http.MethodGet, "/status", "Bearer s3cret-token"); rec.Code != http.StatusOK {
		t.Fatalf("right token: got %d, want 200", rec.Code)
	}
}

// Every route the controller serves must be behind the token, including the
// ones the workers call. The paths mirror main()'s mux.
func TestRequireTokenCoversEveryRoute(t *testing.T) {
	h := requireToken("s3cret-token", okHandler())
	for _, route := range []struct{ method, path string }{
		{http.MethodPost, "/register"},
		{http.MethodPost, "/heartbeat"},
		{http.MethodPost, "/infer"},
		{http.MethodGet, "/status"},
		{http.MethodGet, "/pipeline"},
		{http.MethodGet, "/models"},
		{http.MethodPost, "/models/select"},
	} {
		if rec := do(h, route.method, route.path, ""); rec.Code != http.StatusUnauthorized {
			t.Errorf("%s %s without a token: got %d, want 401", route.method, route.path, rec.Code)
		}
		if rec := do(h, route.method, route.path, "Bearer s3cret-token"); rec.Code != http.StatusOK {
			t.Errorf("%s %s with the token: got %d, want 200", route.method, route.path, rec.Code)
		}
	}
}

// The wiring in main() is withCORS(requireToken(...)). The browser sends a
// preflight with no credentials, so it must pass, and a 401 must still carry
// the CORS headers or the dashboard cannot read it and tell the user why.
func TestCORSPreflightAndUnauthorizedResponsesUnderTheRealWiring(t *testing.T) {
	h := withCORS(requireToken("s3cret-token", okHandler()))

	pre := do(h, http.MethodOptions, "/infer", "")
	if pre.Code != http.StatusNoContent {
		t.Fatalf("preflight: got %d, want 204", pre.Code)
	}
	if allow := pre.Header().Get("Access-Control-Allow-Headers"); !strings.Contains(allow, "Authorization") {
		t.Fatalf("preflight must allow the Authorization header, got %q", allow)
	}

	denied := do(h, http.MethodGet, "/status", "")
	if denied.Code != http.StatusUnauthorized {
		t.Fatalf("got %d, want 401", denied.Code)
	}
	if denied.Header().Get("Access-Control-Allow-Origin") == "" {
		t.Fatalf("a 401 must carry CORS headers so the dashboard can read it")
	}
}

// The same check against the controller's real route table and handlers, not a
// stand-in. Without the token every route is refused, including an unknown path
// (so the token check cannot be used to probe which routes exist). With it, the
// request reaches the real handler, which may answer 400 or 503 for an empty
// body but must not answer 401.
func TestRealControllerStackIsBehindTheToken(t *testing.T) {
	s := &server{reg: newRegistry()}
	h := s.handler("s3cret-token")
	for _, route := range []struct{ method, path string }{
		{http.MethodPost, "/register"},
		{http.MethodPost, "/heartbeat"},
		{http.MethodPost, "/infer"},
		{http.MethodGet, "/status"},
		{http.MethodGet, "/pipeline"},
		{http.MethodGet, "/models"},
		{http.MethodPost, "/models/select"},
		{http.MethodGet, "/no-such-route"},
	} {
		if rec := do(h, route.method, route.path, ""); rec.Code != http.StatusUnauthorized {
			t.Errorf("%s %s without a token: got %d, want 401", route.method, route.path, rec.Code)
		}
		rec := do(h, route.method, route.path, "Bearer s3cret-token")
		if rec.Code == http.StatusUnauthorized {
			t.Errorf("%s %s with the token was refused", route.method, route.path)
		}
	}
	// With no token configured, the same stack answers /status normally.
	open := s.handler("")
	if rec := do(open, http.MethodGet, "/status", ""); rec.Code != http.StatusOK {
		t.Errorf("open API: GET /status = %d, want 200", rec.Code)
	}
}

func TestAPITokenFromEnv(t *testing.T) {
	t.Setenv("HYPERPOD_API_TOKEN", "  abc  ")
	if got := apiTokenFromEnv(); got != "abc" {
		t.Fatalf("got %q, want the trimmed token", got)
	}
	t.Setenv("HYPERPOD_API_TOKEN", "")
	if got := apiTokenFromEnv(); got != "" {
		t.Fatalf("got %q, want no token", got)
	}
}
