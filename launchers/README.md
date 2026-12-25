# HyperPod Launchers (no-typing demo start)

Double-click / one-command launchers so laptops join the pool without typing
commands. Auto-discovery means workers appear in the dashboard automatically.

## On the ROG (Linux) — the demo / controller machine

1. **Start the controller:**
   ```
   bash launchers/start-controller.sh
   ```
   Prints the controller URL (e.g. http://192.168.1.20:8080) and the dashboard
   command. Discovery (UDP :50999) is ON; big tier splits over auto-discovered
   workers (no manual IPs).

2. **Start the dashboard** (another terminal; use the IP it printed):
   ```
   cd frontend
   VITE_CONTROLLER=http://192.168.1.20:8080 npm run dev
   ```
   Open the printed http://localhost:5173 in a browser.

3. **(Optional) make the ROG also a worker:**
   ```
   CONTROLLER_IP=192.168.1.20 bash launchers/start-worker.sh
   ```

## On a Mac (Apple silicon) — a pool laptop

One script does everything: it clones HyperPod and llama.cpp (the same release the
controller uses), builds the RPC server and the worker, shows which network path
reaches the controller and its round-trip time, starts both, and waits until the
controller lists the Mac.

```
curl -fsSL https://raw.githubusercontent.com/Dharshaneshwaran/hyperpod/main/launchers/setup-mac-worker.sh -o setup-mac-worker.sh
bash setup-mac-worker.sh up CONTROLLER_IP --install-deps
```

Use the controller's address **on the cable** if you have one. `--also IP` measures a second
address (for example its Wi-Fi address) so the two can be compared. See `--help` for the
rest, and [`docs/CABLE_LINK.md`](../docs/CABLE_LINK.md) for the link. The script has been
checked in a dry run and against a real controller, but **not on a real Mac**.

## On the TUF (Windows) — a pool laptop

1. Edit `launchers/start-worker.bat` CONFIG block once (CONTROLLER_IP, paths).
2. **Double-click `start-worker.bat`.** It opens two windows:
   - `ggml-rpc-server` (lends compute)
   - `hyperpod-worker` (broadcasts presence -> auto-appears in dashboard)
3. First time only, allow UDP 50999 + TCP 50052/9100 through Windows Firewall:
   ```
   netsh advfirewall firewall add rule name="HyperPod Discovery 50999" dir=in action=allow protocol=UDP localport=50999
   netsh advfirewall firewall add rule name="HyperPod RPC 50052" dir=in action=allow protocol=TCP localport=50052
   netsh advfirewall firewall add rule name="HyperPod Worker 9100" dir=in action=allow protocol=TCP localport=9100
   ```

## Optional: require an API token

The controller API is open by default. To require a token, choose a secret and
give the same value to the controller and to every worker, **before** starting
them. The dashboard then asks for it in the browser.

- **Controller (Linux):** export it, then run the launcher. The launcher passes
  its environment on to the controller.
  ```
  export HYPERPOD_API_TOKEN='choose-a-long-random-value'
  bash launchers/start-controller.sh
  ```
- **Worker (Linux):** same variable, in the shell that runs the launcher.
  ```
  export HYPERPOD_API_TOKEN='choose-a-long-random-value'
  CONTROLLER_IP=192.168.1.20 bash launchers/start-worker.sh
  ```
- **Worker (Windows):** add a line to the CONFIG block of `start-worker.bat`,
  next to the other `set` lines, or set it as a user environment variable:
  ```
  set "HYPERPOD_API_TOKEN=choose-a-long-random-value"
  ```

A worker with a missing or wrong token prints, for example, `controller
requires an API token` or `controller rejected the API token` and keeps
retrying. A controller with no token set logs a warning that the API is open.

The token covers the controller's HTTP API only. Discovery (UDP 50999) and the
RPC port (50052) are not authenticated, and the token is sent unencrypted. See
[`PROTOCOL.md`](../PROTOCOL.md#authentication).

## The demo flow
1. Run controller + dashboard on the ROG.
2. Double-click the launcher on each pool laptop -> they appear as cards.
3. Ask a question (small tier = fast 1B; big tier = 3B split across the pool).
4. Kill a laptop (close its windows / Wi-Fi) -> dashboard shows it go red; the
   big-tier pipeline rebuilds over survivors and keeps serving.

## Stop
- Linux: `pkill -f ggml-rpc-server ; pkill -f hyperpod-worker ; pkill -f hyperpod-controller`
- Windows: close the opened windows.
