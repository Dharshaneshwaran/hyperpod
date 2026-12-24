// HyperPod Worker (Phase 1)
//
// A worker agent that:
//   - registers with the controller         (POST {controller}/register)
//   - sends heartbeats every few seconds     (POST {controller}/heartbeat)
//   - serves inference requests              (POST /run  on its own port)
//   - runs inference by invoking the local llama-cli binary on the model
//
// Phase 1 scope: one worker, runs the WHOLE model locally (no split yet).
// Later phases replace the "run whole model" step with "run my layer slice".
//
// Configuration via environment variables:
//   HYPERPOD_WORKER_ID        default "worker-A"
//   HYPERPOD_WORKER_BIND      default "0.0.0.0:9100"   (where /run listens)
//   HYPERPOD_WORKER_ADVERTISE default "http://127.0.0.1:9100" (told to controller)
//   HYPERPOD_CONTROLLER       default "http://127.0.0.1:8080"
//   HYPERPOD_API_TOKEN        optional; sent as a Bearer token to the controller
//   HYPERPOD_LLAMA_CLI        path to llama-cli binary (required)
mod localaddr;
mod telemetry;
//   HYPERPOD_MODEL            path to .gguf model (required)
//   HYPERPOD_NGL              gpu layers, default "99"

use serde::{Deserialize, Serialize};
use std::process::Command;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

#[derive(Serialize)]
struct RegisterReq {
    worker_id: String,
    address: String,
    rpc_addr: String,
    gpu: String,
    os: String,
    telemetry: telemetry::Telemetry,
}

#[derive(Serialize)]
struct HeartbeatReq {
    worker_id: String,
    telemetry: telemetry::Telemetry,
}

// Broadcast payload for LAN auto-discovery (matches the controller's listener).
#[derive(Serialize)]
struct DiscoveryAnnounce {
    #[serde(rename = "type")]
    kind: String, // "hyperpod-worker"
    worker_id: String,
    address: String,  // http base, e.g. http://192.168.1.38:9100
    rpc_addr: String, // host:port of this worker's ggml-rpc-server
    /// The port alone, which this worker knows for certain because it is the
    /// one it was configured with. The host in rpc_addr can be wrong on a
    /// multi-homed machine; the port cannot. Sending it separately lets the
    /// controller pair its own observation of our address with our port,
    /// instead of assuming a default.
    rpc_port: String,
    gpu: String,
    os: String,
    telemetry: telemetry::Telemetry,
}

#[derive(Deserialize)]
struct RunReq {
    prompt: String,
    #[serde(default)]
    n_predict: i32,
}

#[derive(Serialize)]
struct RunResp {
    ok: bool,
    text: String,
    error: String,
}

#[derive(Clone)]
struct Config {
    worker_id: String,
    bind: String,
    advertise: String,
    rpc_advertise: String,
    rpc_port: String,
    controller: String,
    llama_cli: String,
    model: String,
    ngl: String,
    /// Bearer token for the controller's API, from HYPERPOD_API_TOKEN. None
    /// when unset, which matches a controller that has no token configured.
    api_token: Option<String>,
}

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

/// The token to send, or None when the variable is unset or blank.
fn api_token_from(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
}

/// Add `Authorization: Bearer <token>` when a token is configured.
fn authorized(req: ureq::Request, token: &Option<String>) -> ureq::Request {
    match token {
        Some(t) => req.set("Authorization", &format!("Bearer {t}")),
        None => req,
    }
}

/// One line explaining a failed call to the controller. A 401 gets its own
/// message, because retrying never fixes a wrong or missing token.
fn describe_controller_error(err: &ureq::Error, token: &Option<String>) -> String {
    match err {
        ureq::Error::Status(401, _) if token.is_some() => {
            "controller rejected the API token (check HYPERPOD_API_TOKEN matches the controller's)"
                .to_string()
        }
        ureq::Error::Status(401, _) => {
            "controller requires an API token (set HYPERPOD_API_TOKEN to the controller's value)"
                .to_string()
        }
        other => other.to_string(),
    }
}

fn load_config() -> Result<Config, String> {
    let llama_cli = std::env::var("HYPERPOD_LLAMA_CLI")
        .map_err(|_| "HYPERPOD_LLAMA_CLI not set (path to llama-cli)".to_string())?;
    let model = std::env::var("HYPERPOD_MODEL")
        .map_err(|_| "HYPERPOD_MODEL not set (path to .gguf model)".to_string())?;
    if !std::path::Path::new(&llama_cli).exists() {
        return Err(format!("llama-cli not found at {llama_cli}"));
    }
    if !std::path::Path::new(&model).exists() {
        return Err(format!("model not found at {model}"));
    }
    let controller = env_or("HYPERPOD_CONTROLLER", "http://127.0.0.1:8080");
    let rpc_port = env_or("HYPERPOD_RPC_PORT", "50052");
    let worker_port = env_or("HYPERPOD_WORKER_PORT", "9100");

    // Which of this machine's addresses the controller can reach. A laptop on
    // both Ethernet and Wi-Fi has two, and advertising the wrong one gives a
    // worker that heartbeats but whose RPC server is unreachable. An explicit
    // env override always wins; this only replaces the guess.
    let detected = localaddr::toward(&controller);
    let advertise = match std::env::var("HYPERPOD_WORKER_ADVERTISE") {
        Ok(v) if !v.trim().is_empty() => v,
        _ => match detected {
            Some(ip) => format!("http://{ip}:{worker_port}"),
            None => format!("http://127.0.0.1:{worker_port}"),
        },
    };
    let rpc_advertise = match std::env::var("HYPERPOD_RPC_ADVERTISE") {
        Ok(v) if !v.trim().is_empty() => v,
        _ => match detected {
            Some(ip) => format!("{ip}:{rpc_port}"),
            None => String::new(),
        },
    };
    if let Some(ip) = detected {
        println!("[worker] controller reachable from this machine's {ip}; advertising that");
    } else {
        println!("[worker] could not determine a route to {controller}; advertising loopback");
    }

    Ok(Config {
        worker_id: env_or("HYPERPOD_WORKER_ID", "worker-A"),
        bind: env_or("HYPERPOD_WORKER_BIND", "0.0.0.0:9100"),
        advertise,
        rpc_advertise,
        rpc_port,
        controller,
        llama_cli,
        model,
        ngl: env_or("HYPERPOD_NGL", "99"),
        api_token: api_token_from(std::env::var("HYPERPOD_API_TOKEN").ok().as_deref()),
    })
}

type SharedTelemetry = Arc<std::sync::RwLock<telemetry::Telemetry>>;

/// The controller's base URL, which the discovery reply can correct at runtime.
///
/// The address was previously fixed at startup, so moving the controller
/// between networks, or between Wi-Fi and Ethernet, meant editing a launcher on
/// every worker. A stale value surfaces as a connection timeout, which says
/// nothing about the cause.
type SharedController = Arc<std::sync::RwLock<String>>;

/// The controller address to use right now: the discovered one if we have it,
/// otherwise whatever was configured at startup.
fn current_controller(cfg: &Config, controller: &SharedController) -> String {
    match controller.read() {
        Ok(found) if !found.is_empty() => found.clone(),
        _ => cfg.controller.clone(),
    }
}

/// What the controller sends back when it hears our broadcast.
#[derive(Deserialize)]
struct ControllerHello {
    #[serde(rename = "type")]
    kind: String,
    controller: String,
}

/// Start one sampler shared by registration, heartbeats, and discovery. This
/// avoids launching duplicate nvidia-smi/PowerShell collectors on Windows.
fn start_telemetry_collector() -> SharedTelemetry {
    let shared = Arc::new(std::sync::RwLock::new(telemetry::collect()));
    let background = Arc::clone(&shared);
    thread::spawn(move || loop {
        thread::sleep(Duration::from_secs(5));
        let latest = telemetry::collect();
        if let Ok(mut current) = background.write() {
            *current = latest;
        }
    });
    shared
}

fn telemetry_snapshot(shared: &SharedTelemetry) -> telemetry::Telemetry {
    shared
        .read()
        .map(|value| value.clone())
        .unwrap_or_else(|_| telemetry::Telemetry::unavailable(0))
}

fn measured_gpu_name(snapshot: &telemetry::Telemetry) -> String {
    snapshot
        .gpu
        .as_ref()
        .and_then(|gpu| gpu.name.clone())
        .unwrap_or_else(|| "unknown".to_string())
}

fn detect_os() -> String {
    std::env::consts::OS.to_string()
}

/// Register with the controller (retries until it succeeds).
fn register(cfg: &Config, shared: &SharedTelemetry, controller: &SharedController) {
    loop {
        // Read the address each attempt: discovery may have corrected it while
        // we were failing against a stale one.
        let base = current_controller(cfg, controller);
        let telemetry = telemetry_snapshot(shared);
        let req = RegisterReq {
            worker_id: cfg.worker_id.clone(),
            address: cfg.advertise.clone(),
            rpc_addr: cfg.rpc_advertise.clone(),
            gpu: measured_gpu_name(&telemetry),
            os: detect_os(),
            telemetry,
        };
        match authorized(ureq::post(&format!("{base}/register")), &cfg.api_token).send_json(&req) {
            Ok(_) => {
                println!("[worker] registered with controller at {base}");
                return;
            }
            Err(e) => {
                eprintln!(
                    "[worker] register failed ({}); retrying in 2s",
                    describe_controller_error(&e, &cfg.api_token)
                );
                thread::sleep(Duration::from_secs(2));
            }
        }
    }
}

/// Background heartbeat loop.
fn start_heartbeat(cfg: Config, shared: SharedTelemetry, controller: SharedController) {
    thread::spawn(move || loop {
        let base = current_controller(&cfg, &controller);
        let req = HeartbeatReq {
            worker_id: cfg.worker_id.clone(),
            telemetry: telemetry_snapshot(&shared),
        };
        match authorized(ureq::post(&format!("{base}/heartbeat")), &cfg.api_token).send_json(&req) {
            Ok(_) => {}
            Err(e) => {
                eprintln!(
                    "[worker] heartbeat failed ({}); re-registering",
                    describe_controller_error(&e, &cfg.api_token)
                );
                register(&cfg, &shared, &controller);
            }
        }
        thread::sleep(Duration::from_secs(3));
    });
}

/// LAN auto-discovery: periodically UDP-broadcast this worker's presence so the
/// controller can auto-register it without any manual IP configuration.
fn start_discovery_broadcast(cfg: Config, shared: SharedTelemetry, controller: SharedController) {
    const DISCOVERY_PORT: u16 = 50999;
    thread::spawn(move || {
        let socket = match std::net::UdpSocket::bind("0.0.0.0:0") {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[worker] discovery: could not open UDP socket: {e}");
                return;
            }
        };
        if let Err(e) = socket.set_broadcast(true) {
            eprintln!("[worker] discovery: set_broadcast failed: {e}");
            return;
        }
        // A short timeout so a missing reply costs one tick, not the loop.
        let _ = socket.set_read_timeout(Some(Duration::from_millis(400)));
        let target = format!("255.255.255.255:{DISCOVERY_PORT}");
        println!("[worker] discovery: broadcasting presence to {target} every 3s");
        loop {
            let telemetry = telemetry_snapshot(&shared);
            let announce = DiscoveryAnnounce {
                kind: "hyperpod-worker".to_string(),
                worker_id: cfg.worker_id.clone(),
                address: cfg.advertise.clone(),
                rpc_addr: cfg.rpc_advertise.clone(),
                rpc_port: cfg.rpc_port.clone(),
                gpu: measured_gpu_name(&telemetry),
                os: detect_os(),
                telemetry,
            };
            match serde_json::to_vec(&announce) {
                Ok(payload) => {
                    if let Err(e) = socket.send_to(&payload, &target) {
                        eprintln!("[worker] discovery: broadcast failed: {e}");
                    }
                }
                Err(e) => eprintln!("[worker] discovery: serialize failed: {e}"),
            }
            // The controller answers with the address our packet arrived on,
            // which is an address that demonstrably reaches it from here.
            let mut buf = [0u8; 1024];
            if let Ok((n, _)) = socket.recv_from(&mut buf) {
                if let Ok(hello) = serde_json::from_slice::<ControllerHello>(&buf[..n]) {
                    if hello.kind == "hyperpod-controller" && !hello.controller.is_empty() {
                        let changed = match controller.read() {
                            Ok(current) => *current != hello.controller,
                            Err(_) => false,
                        };
                        if changed {
                            if let Ok(mut current) = controller.write() {
                                println!(
                                    "[worker] controller moved: now using {} (was {})",
                                    hello.controller, *current
                                );
                                *current = hello.controller;
                            }
                        }
                    }
                }
            }

            thread::sleep(Duration::from_secs(3));
        }
    });
}

/// Run llama-cli locally on the prompt and return the generated text.
/// Phase 1: run the whole model. `-st` = single-turn (no interactive chat).
fn run_inference(cfg: &Config, prompt: &str, n_predict: i32) -> Result<String, String> {
    let n = if n_predict > 0 { n_predict } else { 64 };
    let output = Command::new(&cfg.llama_cli)
        .arg("-m")
        .arg(&cfg.model)
        .arg("-ngl")
        .arg(&cfg.ngl)
        .arg("-n")
        .arg(n.to_string())
        .arg("--no-display-prompt")
        .arg("-st")
        .arg("-p")
        .arg(prompt)
        .output()
        .map_err(|e| format!("failed to launch llama-cli: {e}"))?;

    if !output.status.success() {
        return Err(format!(
            "llama-cli exited with status {:?}: {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let raw = String::from_utf8_lossy(&output.stdout).to_string();
    Ok(clean_llama_output(&raw, prompt))
}

/// llama-cli prints a banner, the echoed prompt (after "> "), the answer, then a
/// "[ Prompt: ... ]" stats line and "Exiting...". Extract just the answer.
fn clean_llama_output(raw: &str, prompt: &str) -> String {
    // Strip backspace artifacts from the loading spinner.
    let cleaned: String = raw.chars().filter(|&c| c != '\u{8}').collect();

    let mut text = cleaned.as_str();

    // Cut everything up to and including the echoed prompt line "> <prompt>".
    let marker = format!("> {prompt}");
    if let Some(idx) = text.find(&marker) {
        text = &text[idx + marker.len()..];
    } else if let Some(idx) = text.rfind("> ") {
        // Fallback: last "> " line is the prompt echo.
        if let Some(nl) = text[idx..].find('\n') {
            text = &text[idx + nl..];
        }
    }

    // Cut the trailing stats line "[ Prompt:" and anything after.
    if let Some(idx) = text.find("\n[ Prompt:") {
        text = &text[..idx];
    }
    // Also drop a trailing "Exiting..." if present.
    if let Some(idx) = text.find("Exiting...") {
        text = &text[..idx];
    }

    text.trim().to_string()
}

fn handle_run(cfg: &Config, body: &str) -> RunResp {
    let req: RunReq = match serde_json::from_str(body) {
        Ok(r) => r,
        Err(e) => {
            return RunResp {
                ok: false,
                text: String::new(),
                error: format!("bad /run payload: {e}"),
            }
        }
    };
    println!(
        "[worker] /run prompt=\"{}\" n_predict={}",
        req.prompt.chars().take(60).collect::<String>(),
        req.n_predict
    );
    match run_inference(cfg, &req.prompt, req.n_predict) {
        Ok(text) => RunResp {
            ok: true,
            text,
            error: String::new(),
        },
        Err(e) => RunResp {
            ok: false,
            text: String::new(),
            error: e,
        },
    }
}

fn main() {
    let cfg = match load_config() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[worker] config error: {e}");
            std::process::exit(1);
        }
    };

    println!(
        "[worker] id={} bind={} advertise={} controller={}",
        cfg.worker_id, cfg.bind, cfg.advertise, cfg.controller
    );
    println!("[worker] llama_cli={} model={}", cfg.llama_cli, cfg.model);

    let telemetry = start_telemetry_collector();
    let initial = telemetry_snapshot(&telemetry);
    println!(
        "[worker] telemetry={}",
        serde_json::to_string(&initial).unwrap_or_else(|_| "null".to_string())
    );

    // Register, then start heartbeats and LAN discovery with the same measured snapshot.
    // Starts empty: the configured address is used until discovery corrects it.
    let controller: SharedController = Arc::new(std::sync::RwLock::new(String::new()));
    // Broadcast first, so a reply can arrive before registration is attempted
    // against a possibly stale configured address.
    start_discovery_broadcast(cfg.clone(), Arc::clone(&telemetry), Arc::clone(&controller));
    register(&cfg, &telemetry, &controller);
    start_heartbeat(cfg.clone(), Arc::clone(&telemetry), Arc::clone(&controller));

    // Serve /run.
    let server = tiny_http::Server::http(&cfg.bind)
        .unwrap_or_else(|e| panic!("failed to bind {}: {e}", cfg.bind));
    println!("[worker] serving /run on {}", cfg.bind);

    let cfg = Arc::new(cfg);
    for mut request in server.incoming_requests() {
        let method = request.method().to_string();
        let url = request.url().to_string();

        if method == "POST" && url == "/run" {
            let mut body = String::new();
            if let Err(e) = request.as_reader().read_to_string(&mut body) {
                let resp = RunResp {
                    ok: false,
                    text: String::new(),
                    error: format!("read body failed: {e}"),
                };
                let _ = request.respond(json_response(&resp));
                continue;
            }
            let resp = handle_run(&cfg, &body);
            let _ = request.respond(json_response(&resp));
        } else {
            let resp = RunResp {
                ok: false,
                text: String::new(),
                error: "not found".to_string(),
            };
            let r = json_response(&resp).with_status_code(404);
            let _ = request.respond(r);
        }
    }
}

fn json_response(resp: &RunResp) -> tiny_http::Response<std::io::Cursor<Vec<u8>>> {
    let body = serde_json::to_vec(resp).unwrap_or_default();
    let header =
        tiny_http::Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
    tiny_http::Response::from_data(body).with_header(header)
}

#[cfg(test)]
mod auth_tests {
    use super::*;

    #[test]
    fn token_is_trimmed_and_blank_means_none() {
        assert_eq!(api_token_from(Some("  abc  ")), Some("abc".to_string()));
        assert_eq!(api_token_from(Some("")), None);
        assert_eq!(api_token_from(Some("   ")), None);
        assert_eq!(api_token_from(None), None);
    }

    #[test]
    fn authorized_sets_the_bearer_header_only_when_a_token_exists() {
        let with = authorized(ureq::post("http://127.0.0.1:1/x"), &Some("tok".to_string()));
        assert_eq!(with.header("Authorization"), Some("Bearer tok"));
        let without = authorized(ureq::post("http://127.0.0.1:1/x"), &None);
        assert_eq!(without.header("Authorization"), None);
    }

    #[test]
    fn a_401_gets_a_specific_message_in_each_case() {
        let rejected =
            || ureq::Error::Status(401, ureq::Response::new(401, "Unauthorized", "").unwrap());
        let wrong = describe_controller_error(&rejected(), &Some("tok".to_string()));
        assert!(wrong.contains("rejected the API token"), "{wrong}");
        let missing = describe_controller_error(&rejected(), &None);
        assert!(missing.contains("requires an API token"), "{missing}");
        // Neither message may contain the token itself.
        assert!(!wrong.contains("tok "), "{wrong}");
    }

    #[test]
    fn other_errors_keep_their_own_text() {
        let err = ureq::Error::Status(500, ureq::Response::new(500, "Server Error", "").unwrap());
        let text = describe_controller_error(&err, &Some("tok".to_string()));
        assert!(text.contains("500"), "{text}");
    }

    /// The header must reach the server on the wire, not just be set on a
    /// request object. A real local server records what it receives.
    #[test]
    fn the_token_is_sent_on_a_real_request() {
        let server = tiny_http::Server::http("127.0.0.1:0").expect("bind");
        let port = server.server_addr().to_ip().expect("ip").port();
        let handle = thread::spawn(move || {
            let request = server.recv().expect("request");
            let seen = request
                .headers()
                .iter()
                .find(|h| h.field.equiv("Authorization"))
                .map(|h| h.value.as_str().to_string());
            let _ = request.respond(tiny_http::Response::from_string("{}"));
            seen
        });

        let url = format!("http://127.0.0.1:{port}/heartbeat");
        let body = serde_json::json!({ "worker_id": "w" });
        authorized(ureq::post(&url), &Some("tok-123".to_string()))
            .send_json(&body)
            .expect("request succeeds");

        assert_eq!(handle.join().unwrap(), Some("Bearer tok-123".to_string()));
    }

    #[test]
    fn no_header_is_sent_without_a_token() {
        let server = tiny_http::Server::http("127.0.0.1:0").expect("bind");
        let port = server.server_addr().to_ip().expect("ip").port();
        let handle = thread::spawn(move || {
            let request = server.recv().expect("request");
            let seen = request
                .headers()
                .iter()
                .any(|h| h.field.equiv("Authorization"));
            let _ = request.respond(tiny_http::Response::from_string("{}"));
            seen
        });

        let url = format!("http://127.0.0.1:{port}/heartbeat");
        authorized(ureq::post(&url), &None)
            .send_json(&serde_json::json!({}))
            .expect("request succeeds");

        assert!(!handle.join().unwrap());
    }
}
