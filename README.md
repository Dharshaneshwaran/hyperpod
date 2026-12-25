<p align="center">
  <img src="docs/assets/hyperpod-logo-green-p-dark.png" alt="HyperPod" width="480">
</p>

<p align="center">
  <b>Built with Llama</b> · Meta open-weight models on hardware you already own.
</p>

<p align="center">
  <a href="https://origintech.live/products/hyperpod" target="_blank"><img src="https://origintech.live/badge.svg" alt="HyperPod — featured on Origin Tech" width="200" height="44"></a>
</p>

HyperPod is a local inference controller that discovers consumer laptops on the
same trusted network, measures their available GPU memory, distributes a Meta
Llama model across them through llama.cpp RPC, and restores service when a
remote inference process disappears.

HyperPod is a hackathon prototype for a problem experienced firsthand: a
builder may own several modest laptops but no single large GPU. Those laptops
can add useful memory, but Wi-Fi and user-owned devices are not reliable server
infrastructure. HyperPod makes the placement observable and treats failure as a
normal control-plane event.

## Demo video

<video src="hyperpod.mp4" controls muted width="100%"></video>

If the player does not load, open [`hyperpod.mp4`](hyperpod.mp4) directly.

## Links

- [Demo video on YouTube](https://youtu.be/brBIQ5y_VSQ)
- [Write-up on dev.to](https://dev.to/dharshaneshwaran/i-split-a-llama-model-across-three-laptops-over-wi-fi-it-ran-20x-slower-than-one-machine-3apk)
- [Post on X](https://x.com/Dharshanshwaran/status/2118014372811555259?a=dyRPmErkmFTa5YX21LM&s=20)
- [Post on LinkedIn](https://lnkd.in/p/dA_KmVQQ)

## What is proven

| Result | Measured evidence |
|---|---|
| Cross-platform pool | Linux ROG RTX 3050 controller + Windows TUF RTX 4050 + M4 Mac/Metal over Wi-Fi |
| Real 3B split | llama.cpp placed weights on ROG CUDA, TUF RPC and M4 RPC in the three-machine test |
| Measured scheduling | Weights `5331,3204` from free VRAM `5843,3716` minus 512 MiB/device; no GPU-name inference |
| Real 8B capacity run | Llama 3.1 8B Q4: 1,073 MiB on ROG GPU + 3,330 MiB on TUF GPU; 6.68 tok/s |
| Real worker-loss recovery | Killing TUF RPC caused llama-server to abort; HyperPod rebuilt 3B on ROG in about 3 seconds; the next request succeeded |
| Same-request retry | Physically verified for both M4 loss (three→two nodes) and TUF loss (two→local) |
| Live telemetry | GPU/VRAM/load/temperature/power, RAM, battery and AC state from `nvidia-smi` and OS interfaces |

Raw evidence is committed under [`test/*.log`](test/). The latest measured
telemetry and scheduler run is
[`test/phase5-telemetry-scheduler.log`](test/phase5-telemetry-scheduler.log).

### Where the model actually went

Per-device weights reported by llama.cpp after loading, for four measured
configurations. The first two bars are the same request before and after the Mac
accelerator was stopped.

![Per-device model weights across four configurations](docs/assets/hyperpod-placement.png)

### Latency and throughput

Five sequential requests per configuration against a warm model. The local
baseline is tightly clustered; both distributed configurations vary by several
seconds, which we attribute to the Wi-Fi link rather than the control plane.

![Five-run latency and decode throughput](docs/assets/hyperpod-benchmarks.png)

Distributing this model over this network cost roughly a factor of six in decode
throughput. HyperPod buys capacity and recovery, not speed.

### A third machine makes it slower, not faster

![Median decode rate against pool size](docs/assets/hyperpod-scaling.png)

Measured on a later all-NVIDIA pool, where every device reported free VRAM so
HyperPod's own scheduler ran: 3B local **75.61 tok/s**, two machines
**11.79**, three machines **3.62**. A layer split is a pipeline, so each device
added puts another network hop on every token and the devices take turns rather
than working at once. Pooling machines aggregates memory, not compute.

The 8.54 GB Q8_0 ran at **5.64 tok/s** on those same three machines — faster
than the 3B, which we measured but cannot explain. Full numbers in
[`test/phase8-three-machine-benchmark.log`](test/phase8-three-machine-benchmark.log).

### The three physical failure experiments

Each was produced by stopping a real `ggml-rpc-server` by hand during a live
request. Native llama.cpp never returned a response; both HyperPod runs returned
the original request without resubmission.

![Timeline of the three failure experiments](docs/assets/hyperpod-recovery-timeline.png)

Prompt lengths differed between runs, so the totals are not comparable to each
other. The comparison is outcome, not speed.

### Time to a ready model

![Measured time to a ready model](docs/assets/hyperpod-load-times.png)

Each bar is a single observation. The first-load bars include transferring the
remote worker's share of the weights over Wi-Fi; once a worker's local tensor
cache is populated, the same model reloads in a fraction of that time.

## Dashboard

Captured from the live three-machine cluster: a Linux ROG controller, a Windows
TUF worker and an M4 Mac worker.

Overview shows the topology and the placement llama.cpp actually loaded:

![HyperPod overview with three-machine model placement](docs/assets/dashboard-overview.png)

Nodes shows measured hardware. The Windows worker reports real VRAM, load and
temperature; the Mac reports its real Apple chip and unified-memory figures:

![HyperPod nodes with measured telemetry](docs/assets/dashboard-nodes.png)

The detail panel lists every measured field and names its collection source.
Windows via `nvidia-smi` and CIM/WMI:

![HyperPod measured node telemetry](docs/assets/dashboard-node-telemetry.png)

macOS via `system_profiler`, `sysctl`/`vm_stat` and `pmset`. Apple Silicon
shares one memory pool, so there is no separate free-VRAM value to measure and
those fields stay `Unavailable` instead of reusing system RAM:

![HyperPod measured macOS telemetry](docs/assets/dashboard-node-telemetry-mac.png)

The playground reports which devices served each answer:

![HyperPod playground answer with real placement](docs/assets/dashboard-playground.png)

## What HyperPod does

- Discovers worker agents through UDP broadcast on a local subnet.
- Registers workers and refreshes health/telemetry through HTTP heartbeats.
- Preserves unavailable measurements as JSON `null`; it never invents capacity.
- Calculates deterministic tensor weights from measured free VRAM minus a
  512 MiB runtime reserve per device.
- Uses only as many laptops as the model needs. If the model's weights, KV cache
  and compute buffers fit this laptop's measured free VRAM, no remote worker is
  used. This is unit-tested but has not been measured across several laptops.
- Predicts a model's GPU memory from its GGUF header (weights, KV cache at the
  configured context, compute buffers) instead of `file size x 1.15`. On the
  RTX 3050 the weights and KV cache matched llama.cpp's own figures exactly and
  the total was 0.2-2.1% above the driver's reading in 7 of 8 held-out
  configurations (+5.5% at the point where it starts to spill).
- On a single laptop, offloads only the layers that fit. Requesting every layer
  of a model that does not fit makes Windows spill it into shared memory:
  Llama 3.1 8B Q4 decoded at 9.4 tok/s that way and 18.7 tok/s with the 23 of
  33 layers that fit, with the same perplexity (19.4741).
- Falls back explicitly to llama.cpp's own device probing when measurements are
  unavailable.
- Launches and supervises a llama.cpp server over healthy RPC endpoints.
- Parses llama.cpp's own load log to show where model weights actually reside.
- Rebuilds the pipeline after the supervised llama-server exits.
- Offers a local 1B tier and a configurable distributed tier (3B by default;
  8B has also been demonstrated).
- Presents workers, telemetry, scheduling and model placement in a React UI.

## Architecture

![HyperPod architecture and recovery flow](docs/assets/hyperpod-architecture.png)

Detailed control flow, telemetry sources, recovery sequence and trust boundaries:
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

The controller does not implement transformer kernels. llama.cpp performs the
actual layer/device offload. HyperPod adds discovery, measured placement,
observability, process supervision and recovery around it.

Supporting material:

- [Technical report (PDF, 15 pages)](docs/report/main.pdf) — full method, figures and limitations
- [Benchmarks and physical failure results](BENCHMARKS.md)
- [Submission narrative](docs/SUBMISSION_DRAFT.md)
- [Demo script](docs/DEMO_SCRIPT.md)
- [Release checklist](docs/RELEASE_CHECKLIST.md)

## Repository layout

```text
controller/   Go control plane, registry, telemetry, scheduler and supervisor
worker/       Rust cross-platform worker and telemetry collectors
frontend/     Vite + React + TypeScript dashboard
launchers/    Windows/Linux demo launchers
PROTOCOL.md   Current controller/worker wire contract
test/         Committed evidence logs (models/builds are ignored)
docs/         Architecture, demo script, submission draft, release checklist, images
docs/report/  Measured technical report (PDF)
```

## Demo setup

The tested setup uses:

- Controller: Linux ROG, RTX 3050 Laptop GPU, 4,096 MiB VRAM
- Worker: Windows TUF, RTX 4050 Laptop GPU, 6,141 MiB VRAM
- llama.cpp release `b11909` / RPC protocol 8.0.1 on both machines
- Trusted 5 GHz Wi-Fi LAN
- Llama 3.2 1B/3B and Llama 3.1 8B Q4 GGUF files stored outside Git

The included launchers contain demo-specific paths and should be edited once for
your machines. See [`launchers/README.md`](launchers/README.md).

### Controller (Linux)

Build:

```bash
cd controller
go test ./...
go vet ./...
go build -o hyperpod-controller .

cd ../worker
cargo test --locked
cargo clippy --locked -- -D warnings
cargo build --release --locked

cd ../frontend
npm install
npm run build
```

Start the controller/dashboard using the documented launcher configuration:

```bash
bash launchers/start-controller.sh
cd frontend
VITE_CONTROLLER=http://CONTROLLER_IP:8080 npm run dev
```

### Worker (Windows)

The tested Windows launcher expects:

- llama.cpp CUDA binaries in `C:\llama-cuda`
- a local 1B GGUF at `C:\llama\models\Llama-3.2-1B-Instruct-Q4_K_M.gguf`
- the Rust worker at
  `D:\meta\hyperpod\worker\target\release\hyperpod-worker.exe`

Edit the configuration block in `launchers/start-worker.bat`, then run it. It
starts both `ggml-rpc-server` (with a local tensor cache) and the Rust worker.

## API summary

- `POST /register` — register a worker and telemetry snapshot
- `POST /heartbeat` — refresh liveness and measured telemetry
- `GET /status` — list workers, health and telemetry
- `GET /pipeline` — report load state, real placement and scheduler decision
- `POST /infer` — run `small` or `big` tier inference
- UDP `50999` — local worker discovery announcements

To require a token, set `HYPERPOD_API_TOKEN` to the same value on the controller
and on every worker, then enter it in the dashboard when asked. Without it the
API is open. What it covers and what it does not:
[`PROTOCOL.md`](PROTOCOL.md#authentication).

See [`PROTOCOL.md`](PROTOCOL.md) for schemas.

## Honest limitations

- **Trusted LAN only.** Upstream llama.cpp describes RPC as fragile and insecure.
  HyperPod adds no encryption. The controller API can require a bearer token
  (`HYPERPOD_API_TOKEN`, see [`PROTOCOL.md`](PROTOCOL.md#authentication)), but it
  is off by default, and neither the RPC port nor UDP discovery is
  authenticated. Never expose its RPC ports to the public Internet.
- **Not a speed-up system.** The measured 3B split across two laptops decoded
  at 11.79 tok/s versus 75.54 tok/s on the ROG alone
  ([`BENCHMARKS.md`](BENCHMARKS.md)), and a third laptop made it slower still
  (3.62 tok/s). Wi-Fi communication dominates. Pooling is useful for capacity
  and recovery, not acceleration on this network.
- **Recovery rebuilds the pipeline; it does not keep the KV cache.** The
  underlying llama-server aborts when an RPC peer dies, so HyperPod launches a
  new topology. The controller keeps the text generated so far and, after the
  rebuild, sends it back as a partial assistant message. The model reads the
  prompt and that text again and continues. None of the recorded recovery runs
  in [`test/`](test/) used this path. It has unit tests
  (`controller/resume_test.go`) but has not been run against a real node
  failure.
- **Two-node 8B is capacity-only.** The 8B Q4 model does not fit wholly in the
  ROG's VRAM, so losing the TUF cannot currently preserve that placement.
- **Verified same-request recovery re-ran the request from the start.** The
  physical M4 and TUF failures were verified that way. The newer resume path
  keeps generated text but not the KV cache or sampling state, so a continued
  answer is not guaranteed to match an uninterrupted one.
- **Scheduler scope:** weights use measured usable VRAM. Compute throughput and
  network bandwidth are displayed/researched but are not yet scheduler inputs.
- **The memory estimate is validated narrowly.** It was checked on Llama-family
  dense models with an f16 KV cache, on one RTX 3050 and one llama.cpp build
  (8986). Other architectures, a quantised KV cache, other GPUs and the memory
  of remote devices in a split have not been measured. When the model file
  cannot be read, HyperPod falls back to the older rule or to llama.cpp's own
  placement.
- **A cable between laptops is worth having, but needs matching ports.** A split
  needs about three round trips per token and moves about 96 KB, so speed follows
  round-trip time, not bandwidth (3B: `ms/token = 14.1 + 3.16 x round-trip ms`,
  measured with the real RPC code through a delay proxy on one machine). The
  controller now uses a faster reachable address for RPC when a worker has more
  than one. It has not been measured on a real cable. The supported options are
  Wi-Fi and Ethernet (the controller's 2.5 GbE port plus a USB-C Ethernet adapter
  on the Mac; not yet measured with HyperPod). A direct USB-C cable to a Windows
  controller is not supported: a Mac's USB-C network function did not work with
  Windows here (issue #5), and there is no reviewed, production-signed Windows
  driver for it. Thunderbolt/USB4 needs both ends to have it. See [`docs/CABLE_LINK.md`](docs/CABLE_LINK.md).
- **Discovery is one local broadcast domain.** Routed networks require manual
  endpoints or a future discovery mechanism.
- **macOS/Metal RPC was validated in one heterogeneous three-machine run.**
  HyperPod reports the Apple chip name and unified-memory figures, but Apple
  Silicon has no separate free-VRAM value to measure, so mixed CUDA/Metal
  placement explicitly uses llama.cpp's own device probing.

## Why Meta open weights matter

HyperPod does more than call a model endpoint: it schedules, moves, observes and
recovers Meta model weights on physical devices. The open-weight Llama family
makes it possible to demonstrate three deployment profiles locally:

- Llama 3.2 1B — fast local tier
- Llama 3.2 3B — recoverable distributed profile
- Llama 3.1 8B — pooled-capacity profile

No model weights are committed to this repository.

## Attribution and licensing

HyperPod's own source code is licensed under the Apache License 2.0. See
[`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

**Built with Llama.** The models are not part of this repository and carry
Meta's own terms. Llama 3.1 and Llama 3.2 are licensed under their respective
Community License Agreements; llama.cpp is MIT. Source links and acceptable-use
policies are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Acknowledgements

Special thanks to [Krishneshwaran](https://github.com/Krishneshwaran) for the
idea behind HyperPod and for giving permission to build it.
