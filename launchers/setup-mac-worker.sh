#!/usr/bin/env bash
# ==========================================================================
#  HyperPod - macOS worker: set up everything, then run it.
#
#  What it does, in order:
#    1. checks the Mac has what it needs (and installs it only if you pass --install-deps)
#    2. clones the HyperPod repository (only the worker/ and launchers/ folders)
#    3. clones llama.cpp at the SAME release the controller uses and builds
#       the RPC server (Metal is on by default on Apple silicon) and llama-cli
#    4. builds the HyperPod worker (Rust)
#    5. shows which network path reaches the controller, measures its round-trip
#       time, and checks the controller answers
#    6. starts rpc-server and the worker, keeps the Mac awake, and waits until the
#       controller lists this Mac
#
#  Run it (nothing else is needed first):
#
#    curl -fsSL https://raw.githubusercontent.com/Dharshaneshwaran/hyperpod/main/launchers/setup-mac-worker.sh -o setup-mac-worker.sh
#    bash setup-mac-worker.sh up 192.168.1.19
#
#  Commands:
#    up CONTROLLER_IP   set up (first run only builds), then start     [default]
#    stop               stop rpc-server and the worker
#    status             show what is running and what the controller sees
#
#  Options (or set the environment variable shown):
#    --also IP          also measure the round trip to this second controller
#                       address, e.g. its Wi-Fi address, to compare with the cable
#    --token TOKEN      HYPERPOD_API_TOKEN, if the controller was started with one
#    --id NAME          WORKER_ID, the name shown in the dashboard (default mac-<hostname>)
#    --model FILE       MODEL, any .gguf; only needed by the worker's start-up check
#    --install-deps     install cmake (Homebrew) and Rust (rustup) if missing
#    --skip-build       reuse existing builds
#    --no-check         start even if the controller does not answer yet
#    --dry-run          print what would happen, change nothing
#  Environment: WORKDIR RPC_PORT RPC_BIND WORKER_PORT CONTROLLER_PORT LLAMA_TAG
#               REPO_URL REPO_BRANCH
#
#  Needs: macOS, git, curl, Xcode command line tools. Written for the bash that
#  ships with macOS (3.2), so it avoids newer bash features.
#
#  Not verified: this script has been exercised with stand-ins for the Mac tools
#  and its syntax checked, but not run on a real Mac.
# ==========================================================================
set -eu
set -o pipefail

# ---------------- configuration ----------------
WORKDIR="${WORKDIR:-$HOME/hyperpod-work}"
REPO_URL="${REPO_URL:-https://github.com/Dharshaneshwaran/hyperpod.git}"
REPO_BRANCH="${REPO_BRANCH:-main}"
# Must match the controller's llama.cpp. The controller laptop's build reports
# "version: 8986 (e82aaf258)", which is release tag b8986 upstream.
LLAMA_TAG="${LLAMA_TAG:-b8986}"
RPC_PORT="${RPC_PORT:-50052}"
# 0.0.0.0 accepts connections on every interface. llama.cpp's RPC port has no
# authentication or encryption, so on a shared network set RPC_BIND to this
# Mac's address on the cable instead.
RPC_BIND="${RPC_BIND:-0.0.0.0}"
WORKER_PORT="${WORKER_PORT:-9100}"
CONTROLLER_PORT="${CONTROLLER_PORT:-8080}"
WORKER_ID="${WORKER_ID:-mac-$(hostname -s 2>/dev/null || echo m4)}"
MODEL="${MODEL:-}"
API_TOKEN="${HYPERPOD_API_TOKEN:-}"

CMD="up"
CONTROLLER_IP=""
ALSO_IP=""
INSTALL_DEPS=0
SKIP_BUILD=0
NO_CHECK=0
DRY_RUN=0

# ---------------- helpers ----------------
say()  { printf '%s\n' "$*"; }
step() { printf '\n==> %s\n' "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# run: print the command; execute it unless --dry-run.
run() {
  printf '+ %s\n' "$*"
  if [ "$DRY_RUN" -eq 0 ]; then "$@"; fi
}

usage() { sed -n '2,50p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

# ---------------- arguments ----------------
while [ $# -gt 0 ]; do
  case "$1" in
    up|stop|status) CMD="$1" ;;
    --also)         shift; [ $# -gt 0 ] || die "--also needs an address"; ALSO_IP="$1" ;;
    --token)        shift; [ $# -gt 0 ] || die "--token needs a value"; API_TOKEN="$1" ;;
    --id)           shift; [ $# -gt 0 ] || die "--id needs a name"; WORKER_ID="$1" ;;
    --model)        shift; [ $# -gt 0 ] || die "--model needs a file"; MODEL="$1" ;;
    --install-deps) INSTALL_DEPS=1 ;;
    --skip-build)   SKIP_BUILD=1 ;;
    --no-check)     NO_CHECK=1 ;;
    --dry-run)      DRY_RUN=1 ;;
    -h|--help)      usage 0 ;;
    -*)             die "unknown option: $1 (try --help)" ;;
    *)              if [ -z "$CONTROLLER_IP" ]; then CONTROLLER_IP="$1"; else die "unexpected argument: $1"; fi ;;
  esac
  shift
done

LOGDIR="$WORKDIR/logs"
PIDDIR="$WORKDIR/run"
REPO_DIR="$WORKDIR/hyperpod"
LLAMA_DIR="$WORKDIR/llama.cpp"
RPC_PID="$PIDDIR/rpc-server.pid"
WORKER_PID="$PIDDIR/worker.pid"
BASE_URL="http://${CONTROLLER_IP}:${CONTROLLER_PORT}"

# curl against the controller, with the token when there is one. Prints the HTTP
# status code (000 when nothing answered) and leaves the body in $1.
controller_get() {
  local out="$1" path="$2"
  if [ -n "$API_TOKEN" ]; then
    curl -sS -m 5 -o "$out" -w '%{http_code}' -H "Authorization: Bearer $API_TOKEN" "$BASE_URL$path" 2>/dev/null || true
  else
    curl -sS -m 5 -o "$out" -w '%{http_code}' "$BASE_URL$path" 2>/dev/null || true
  fi
}

alive() { [ -f "$1" ] && kill -0 "$(cat "$1")" 2>/dev/null; }

stop_all() {
  step "Stopping"
  for f in "$WORKER_PID" "$RPC_PID"; do
    if [ -f "$f" ]; then
      if kill -0 "$(cat "$f")" 2>/dev/null; then run kill "$(cat "$f")" || true; fi
      [ "$DRY_RUN" -eq 1 ] || rm -f "$f"
    fi
  done
  # Anything started by an older run of this script or by hand.
  if [ "$DRY_RUN" -eq 0 ]; then
    pkill -f "hyperpod-worker" 2>/dev/null || true
    pkill -f "rpc-server -H" 2>/dev/null || true
  fi
  say "stopped."
}

# ---------------- commands that need no setup ----------------
if [ "$CMD" = "stop" ]; then stop_all; exit 0; fi

if [ "$CMD" = "status" ]; then
  [ -n "$CONTROLLER_IP" ] || die "usage: $0 status CONTROLLER_IP"
  step "Local processes"
  if alive "$RPC_PID";    then say "rpc-server : running (pid $(cat "$RPC_PID"))";    else say "rpc-server : not running"; fi
  if alive "$WORKER_PID"; then say "worker     : running (pid $(cat "$WORKER_PID"))"; else say "worker     : not running"; fi
  step "Controller at $BASE_URL"
  tmp="$(mktemp)"; code="$(controller_get "$tmp" /status)"
  case "$code" in
    200) tr '}' '\n' < "$tmp" | grep "\"worker_id\":\"$WORKER_ID\"" | grep -o '"rpc_addr":"[^"]*"' \
           && say "this Mac is registered as $WORKER_ID" || say "controller answers, but $WORKER_ID is not listed" ;;
    401) if [ -n "$API_TOKEN" ]; then say "controller rejected the token you gave"; else say "controller requires a token: pass --token"; fi ;;
    *)   say "controller did not answer (HTTP $code)" ;;
  esac
  rm -f "$tmp"
  step "Recent logs ($LOGDIR)"
  for f in rpc-server.log worker.log; do [ -f "$LOGDIR/$f" ] && { say "--- $f"; tail -n 6 "$LOGDIR/$f"; }; done
  exit 0
fi

# ---------------- up ----------------
[ -n "$CONTROLLER_IP" ] || die "usage: $0 up CONTROLLER_IP   (the controller laptop's address, e.g. 192.168.1.19)"

step "HyperPod Mac worker"
say "controller   : $BASE_URL"
say "worker id    : $WORKER_ID"
say "rpc-server   : $RPC_BIND:$RPC_PORT   (llama.cpp $LLAMA_TAG)"
say "work folder  : $WORKDIR"
[ "$DRY_RUN" -eq 1 ] && say "(dry run: nothing will be changed)"

# ---- 1. preflight ----
step "1/6 Checking this Mac"
OS="$(uname -s)"
if [ "$OS" != "Darwin" ]; then
  if [ "$DRY_RUN" -eq 1 ]; then warn "this is $OS, not macOS; continuing only because of --dry-run"; else die "this script is for macOS (found $OS)"; fi
fi
ARCH="$(uname -m)"
[ "$ARCH" = "arm64" ] || warn "CPU is $ARCH, not arm64: Metal speed assumptions do not apply"

if [ -f "$HOME/.cargo/env" ]; then . "$HOME/.cargo/env"; fi

MISSING=""
have git  || MISSING="$MISSING git"
have curl || MISSING="$MISSING curl"
if [ "$DRY_RUN" -eq 0 ] && [ "$OS" = "Darwin" ]; then
  xcode-select -p >/dev/null 2>&1 || MISSING="$MISSING xcode-command-line-tools"
fi
have cmake || MISSING="$MISSING cmake"
have cargo || MISSING="$MISSING rust"

if [ -n "$MISSING" ]; then
  say "missing:$MISSING"
  if [ "$INSTALL_DEPS" -eq 1 ]; then
    case "$MISSING" in *xcode-command-line-tools*) die "install Xcode command line tools first: xcode-select --install" ;; esac
    case "$MISSING" in
      *cmake*) have brew || die "Homebrew not found; install cmake yourself (https://cmake.org/download/) and re-run"
               run brew install cmake ;;
    esac
    case "$MISSING" in
      *rust*) run sh -c 'curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y'
              [ "$DRY_RUN" -eq 1 ] || . "$HOME/.cargo/env" ;;
    esac
  elif [ "$DRY_RUN" -eq 0 ]; then
    say "Install them, or re-run with --install-deps:"
    case "$MISSING" in *xcode-command-line-tools*) say "  xcode-select --install" ;; esac
    case "$MISSING" in *cmake*) say "  brew install cmake" ;; esac
    case "$MISSING" in *rust*)  say "  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh" ;; esac
    exit 1
  fi
else
  say "git, curl, cmake, cargo: present"
fi

run mkdir -p "$LOGDIR" "$PIDDIR"

# ---- 2. HyperPod repository ----
step "2/6 HyperPod repository ($REPO_BRANCH)"
if [ -d "$REPO_DIR/.git" ]; then
  say "already cloned; updating"
  run git -C "$REPO_DIR" pull --ff-only || warn "could not fast-forward; using what is there"
else
  run git clone --depth 1 --filter=blob:none --sparse --branch "$REPO_BRANCH" "$REPO_URL" "$REPO_DIR"
  run git -C "$REPO_DIR" sparse-checkout set worker launchers
fi

# ---- 3. llama.cpp ----
step "3/6 llama.cpp $LLAMA_TAG (RPC server with Metal)"
RPC_BIN="$LLAMA_DIR/build/bin/rpc-server"
CLI_BIN="$LLAMA_DIR/build/bin/llama-cli"
if [ ! -d "$LLAMA_DIR/.git" ]; then
  run git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
fi
if [ "$SKIP_BUILD" -eq 1 ] && [ -x "$RPC_BIN" ] && [ -x "$CLI_BIN" ]; then
  say "reusing existing build"
elif [ -x "$RPC_BIN" ] && [ -x "$CLI_BIN" ] && [ -f "$LLAMA_DIR/build/.hyperpod-tag" ] && [ "$(cat "$LLAMA_DIR/build/.hyperpod-tag")" = "$LLAMA_TAG" ]; then
  say "already built for $LLAMA_TAG"
else
  JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
  run cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_RPC=ON -DCMAKE_BUILD_TYPE=Release
  run cmake --build "$LLAMA_DIR/build" --config Release -j "$JOBS" --target rpc-server --target llama-cli
  [ "$DRY_RUN" -eq 1 ] || printf '%s\n' "$LLAMA_TAG" > "$LLAMA_DIR/build/.hyperpod-tag"
fi
if [ "$DRY_RUN" -eq 0 ]; then
  # Older llama.cpp builds called the server ggml-rpc-server.
  if [ ! -x "$RPC_BIN" ] && [ -x "$LLAMA_DIR/build/bin/ggml-rpc-server" ]; then RPC_BIN="$LLAMA_DIR/build/bin/ggml-rpc-server"; fi
  [ -x "$RPC_BIN" ] || die "rpc-server was not built (looked in $LLAMA_DIR/build/bin)"
  [ -x "$CLI_BIN" ] || die "llama-cli was not built (looked in $LLAMA_DIR/build/bin)"
fi

# ---- 4. worker ----
step "4/6 HyperPod worker"
WORKER_BIN="$REPO_DIR/worker/target/release/hyperpod-worker"
if [ "$SKIP_BUILD" -eq 1 ] && [ -x "$WORKER_BIN" ]; then
  say "reusing existing build"
else
  if [ "$DRY_RUN" -eq 1 ]; then say "+ (cd $REPO_DIR/worker && cargo build --release --locked)"; else (cd "$REPO_DIR/worker" && cargo build --release --locked); fi
fi
[ "$DRY_RUN" -eq 1 ] || [ -x "$WORKER_BIN" ] || die "worker was not built ($WORKER_BIN)"

# The worker refuses to start unless HYPERPOD_MODEL names a real file, even though
# a worker that only lends its GPU through rpc-server never reads it. An empty
# placeholder satisfies that check. It is only wrong if the controller runs in
# the old single-worker mode, where a worker answers prompts itself.
if [ -z "$MODEL" ]; then
  MODEL="$WORKDIR/placeholder.gguf"
  if [ "$DRY_RUN" -eq 0 ] && [ ! -f "$MODEL" ]; then : > "$MODEL"; fi
  say "no --model given: using an empty placeholder file ($MODEL)"
  say "  fine for pooling; use --model FILE if you want this Mac to answer prompts itself"
elif [ "$DRY_RUN" -eq 0 ] && [ ! -f "$MODEL" ]; then
  die "model file not found: $MODEL"
fi

# ---- 5. network path ----
step "5/6 Network path to the controller"
if [ "$DRY_RUN" -eq 1 ]; then
  say "(skipped in dry run: uses macOS tools)"
else
  IFACE="$(route -n get "$CONTROLLER_IP" 2>/dev/null | awk '/interface:/ {print $2}' | head -n 1)"
  if [ -n "$IFACE" ]; then
    LOCAL_IP="$(ipconfig getifaddr "$IFACE" 2>/dev/null || true)"
    PORTNAME="$(networksetup -listallhardwareports 2>/dev/null | awk -v dev="$IFACE" '/^Hardware Port:/ {p=$0; sub(/^Hardware Port: /, "", p)} /^Device:/ && $2==dev {print p}' | head -n 1)"
    say "controller $CONTROLLER_IP is reached through $IFACE (${PORTNAME:-unknown port}) from ${LOCAL_IP:-?}"
    case "$PORTNAME" in
      *Wi-Fi*|*WiFi*|*AirPort*) warn "that is the Wi-Fi path. If you meant the cable, use the controller's address ON the cable (find it with ipconfig on the controller)." ;;
    esac
  else
    warn "no route to $CONTROLLER_IP"
  fi
  say ""
  say "network services on this Mac with an IPv4 address:"
  for dev in $(ifconfig -l 2>/dev/null); do
    ip="$(ipconfig getifaddr "$dev" 2>/dev/null || true)"
    [ -n "$ip" ] && say "  $dev  $ip"
  done

  # rtt <host>: average round trip in ms from 8 pings, or "-".
  rtt() {
    ping -c 8 -q "$1" 2>/dev/null | awk -F'/' '/round-trip|rtt/ {print $5}' | head -n 1
  }
  R1="$(rtt "$CONTROLLER_IP")"; R1="${R1:--}"
  say ""
  say "round trip to $CONTROLLER_IP : ${R1} ms"
  if [ -n "$ALSO_IP" ]; then
    R2="$(rtt "$ALSO_IP")"; R2="${R2:--}"
    say "round trip to $ALSO_IP : ${R2} ms"
  fi
  if [ "$R1" != "-" ]; then
    # Measured on a 3B model with the real RPC code: ms/token = 14.1 + 3.16 x round trip ms.
    awk -v r="$R1" 'BEGIN { m = 14.1 + 3.16*r; printf("expected on a 3B split at that round trip: about %.0f ms/token (%.0f tok/s).\n  An estimate from one test machine, not a measurement of this Mac.\n", m, 1000/m) }'
    awk -v r="$R1" 'BEGIN { if (r+0 > 2.0) print "  That round trip is high for a direct cable (a cable is usually well under 1 ms). Check the path above." }'
  fi

  # Controller reachable?
  tmp="$(mktemp)"; code="$(controller_get "$tmp" /status)"; rm -f "$tmp"
  case "$code" in
    200) say "controller answered (HTTP 200)" ;;
    401) [ -n "$API_TOKEN" ] && die "controller rejected the token" || die "controller requires a token: re-run with --token TOKEN" ;;
    *)   say "controller did not answer on $BASE_URL (HTTP $code)"
         say "  - is the controller running on that laptop? (default port $CONTROLLER_PORT)"
         say "  - is its firewall allowing TCP $CONTROLLER_PORT and UDP 50999 from this Mac?"
         say "  - is the cable link up on both sides (see docs/CABLE_LINK.md)?"
         [ "$NO_CHECK" -eq 1 ] || die "stopping. Fix the above, or use --no-check to start anyway." ;;
  esac
fi

# ---- 6. start ----
step "6/6 Starting"
if [ "$DRY_RUN" -eq 0 ]; then
  pkill -f "hyperpod-worker" 2>/dev/null || true
  pkill -f "rpc-server -H" 2>/dev/null || true
  sleep 1
fi

if [ "$RPC_BIND" = "0.0.0.0" ]; then
  warn "rpc-server listens on every interface and has no authentication. On a shared network, re-run with RPC_BIND=<this Mac's cable address>."
fi

printf '+ nohup %s -H %s -p %s -c > %s/rpc-server.log\n' "$RPC_BIN" "$RPC_BIND" "$RPC_PORT" "$LOGDIR"
if [ "$DRY_RUN" -eq 0 ]; then
  nohup "$RPC_BIN" -H "$RPC_BIND" -p "$RPC_PORT" -c > "$LOGDIR/rpc-server.log" 2>&1 &
  echo $! > "$RPC_PID"
  sleep 2
  alive "$RPC_PID" || { tail -n 20 "$LOGDIR/rpc-server.log" >&2; die "rpc-server exited immediately (log above)"; }
  if grep -qi -E 'metal|mtl' "$LOGDIR/rpc-server.log" 2>/dev/null; then say "rpc-server: Metal GPU detected in its log"; else warn "no mention of Metal in rpc-server's log; it may be running on the CPU. See $LOGDIR/rpc-server.log"; fi
fi

printf '+ HYPERPOD_CONTROLLER=%s HYPERPOD_WORKER_ID=%s HYPERPOD_RPC_PORT=%s ... %s\n' "$BASE_URL" "$WORKER_ID" "$RPC_PORT" "$WORKER_BIN"
if [ "$DRY_RUN" -eq 0 ]; then
  # The token is passed only if set, and is never printed.
  if [ -n "$API_TOKEN" ]; then export HYPERPOD_API_TOKEN="$API_TOKEN"; fi
  HYPERPOD_CONTROLLER="$BASE_URL" \
  HYPERPOD_WORKER_ID="$WORKER_ID" \
  HYPERPOD_WORKER_PORT="$WORKER_PORT" \
  HYPERPOD_RPC_PORT="$RPC_PORT" \
  HYPERPOD_LLAMA_CLI="$CLI_BIN" \
  HYPERPOD_MODEL="$MODEL" \
  nohup "$WORKER_BIN" > "$LOGDIR/worker.log" 2>&1 &
  echo $! > "$WORKER_PID"
  sleep 2
  alive "$WORKER_PID" || { tail -n 20 "$LOGDIR/worker.log" >&2; die "worker exited immediately (log above)"; }
  # Thunderbolt and USB links drop when the Mac sleeps, and the worker would vanish from the pool.
  if have caffeinate; then nohup caffeinate -dimsu -w "$(cat "$WORKER_PID")" >/dev/null 2>&1 & fi
fi

# ---- wait for the controller to list this Mac ----
if [ "$DRY_RUN" -eq 0 ]; then
  step "Waiting for the controller to list $WORKER_ID"
  seen=0
  for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
    tmp="$(mktemp)"; code="$(controller_get "$tmp" /status)"
    if [ "$code" = "200" ] && grep -q "\"worker_id\":\"$WORKER_ID\"" "$tmp"; then
      seen=1
      say "registered. what the controller recorded for this Mac:"
      tr '}' '\n' < "$tmp" | grep "\"worker_id\":\"$WORKER_ID\"" | grep -o -E '"(address|rpc_addr)":"[^"]*"' | sed 's/^/  /'
      rm -f "$tmp"; break
    fi
    rm -f "$tmp"; sleep 2
  done
  if [ "$seen" -eq 0 ]; then
    warn "the controller does not list $WORKER_ID yet. Look at $LOGDIR/worker.log"
    tail -n 8 "$LOGDIR/worker.log" 2>/dev/null || true
  fi
fi

step "Done"
say "logs    : $LOGDIR/rpc-server.log  $LOGDIR/worker.log"
say "status  : bash $0 status $CONTROLLER_IP"
say "stop    : bash $0 stop"
say ""
say "On the controller laptop, use a model that does not fit its own GPU (for example the 8B)"
say "or this Mac will not be used: a model that fits on the controller alone runs there alone."
