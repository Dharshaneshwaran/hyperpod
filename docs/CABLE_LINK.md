# Connecting two laptops with a cable

This guide is for putting HyperPod's split traffic on a direct cable instead of
Wi-Fi, for example a MacBook (M-series) and a PC joined by Thunderbolt or USB4.

It separates what was **measured**, what was **read from documentation**, and
what **has not been tried on real hardware**. The last list is the one to check
first.

## Why the link matters

Measured with the real llama.cpp RPC code on both ends, a delay proxy between
them, and Llama 3.2 3B Q4_K_M (`test/rpc_latency_probe.py`,
`test/phase11-link-latency.log`):

- A token needs about **three sequential network round trips** (counted two ways:
  5.4 message flights per token, and the slope of a latency sweep).
- A token moves about **96 KB** (24 KB out, 72 KB back). Bandwidth is irrelevant:
  at 10 Gbps those bytes take under 0.1 ms.
- So the cost is set by **round-trip time**:

  `ms/token = 14.1 + 3.16 x round-trip ms`   (R^2 0.988, round trips 0.3 to 16.5 ms)

  The 14.1 ms is the compute of that test, so use the number as an estimate and
  the slope as the finding: each millisecond of round trip costs about 3 ms per
  token.
- Each extra **remote device** adds its own round trips, so a second remote
  laptop costs more as latency rises (at 2.3 ms round trip: 31 ms/token with one
  remote device, 52 with two).
- Speculative decoding made a latency-bound split **worse** (29.8 to 7.7 tok/s at
  8 ms round trip) and is not used.

Wi-Fi round trips are typically several milliseconds and vary; a direct cable is
typically well under one. `test/link_check.py` measures yours.

## What you need

Both ends must support the link. **Two ordinary USB ports joined by a USB-C cable
do not form a network by default**: USB needs one host and one device. That is
not a HyperPod limit.

There is one exception worth knowing about, and it did not work here. An Apple
silicon Mac connected host-to-host over USB-C presents itself as a USB device
named "Mac" (`05AC:1905`) with a *private* network function (CDC-NCM, the same
kind iPhones and iPads use). A Linux kernel patch discussion (April to May 2026)
says it lacks the status endpoint that generic NCM drivers expect, so they fail
to bind. On the Windows controller used for these measurements the device was
seen with its network interfaces failing to start (problem codes 10 and 28), and
no adapter appeared (issue #5). The `apple-ncm` project lists a Windows driver as
"coming soon"; its Windows folder held only a `.gitignore` when checked. Treat
this path as unavailable on Windows until a working driver exists.

| Link | Needs | Notes |
|---|---|---|
| Thunderbolt / USB4 networking | Thunderbolt 3, 4 or USB4 on **both** machines, and a Thunderbolt or USB4 cable | Appears as a network adapter on each side. The speed is the cable's and ports' rating. |
| Ethernet | An Ethernet port on each side (or a USB-C Ethernet adapter), and a cable | Works with any laptop. A 2.5 GbE link is far more than the 96 KB per token needs. |

On the development laptop used for these measurements (ROG Strix G713RC),
Windows lists only an AMD USB 2.0 and a USB 3.10 host controller and no USB4 or
Thunderbolt device, and the maker lists its Type-C port as USB 3.2 Gen 2
(10 Gbps). **It cannot form a Thunderbolt link with a Mac.** Its 2.5 GbE port can
form an Ethernet link to a Mac with a USB-C Ethernet adapter. Check your own
machine: in Windows, *Device Manager > Network adapters* should show
"Thunderbolt(TM) Networking" when a Thunderbolt link is connected.

### What does not apply

Apple's RDMA over Thunderbolt (llama.cpp has a transport for it) needs macOS 26.2
or later **and Thunderbolt 5**, and Apple describes it as peer-to-peer between
Mac computers (Apple TN3205). A Mac to a PC cannot use it. What you get is IP
over Thunderbolt, which Apple says has higher latency and CPU cost than RDMA.

## If no network adapter appears

Read-only checks that separate "bad cable" from "driver problem". None of them
change a setting.

- **Windows:** `Get-PnpDevice | Where-Object InstanceId -like 'USB\VID_05AC&PID_1905*'`
  lists the Mac. If it is listed, with network interfaces showing problem codes
  10 or 28, the cable and port work at the USB level and the failure is driver
  binding. If nothing is listed, check the cable and port first. Also look in
  Device Manager > Network adapters; a Thunderbolt link shows as
  "Thunderbolt(TM) Networking".
- **Mac:** `system_profiler SPThunderboltDataType` says "No device connected" when
  the other end has no Thunderbolt or USB4 controller. `networksetup
  -listallhardwareports` and `ifconfig` show whether any new interface became
  active and has a `169.254.x.x` address.
- **Either side:** `ping` the other machine's address on that interface. A link
  that shows an address but does not answer is a firewall or routing problem, not
  a cable problem.

If the cable link does not come up, Wi-Fi works (it is what the measurements in
this guide describe), and so does Ethernet: the ROG's 2.5 GbE port with a USB-C
Ethernet adapter on the Mac. Neither Ethernet nor the Thunderbolt case has been
measured here.
## Steps

1. **Join the machines** with the cable. On macOS the link shows as
   *Thunderbolt Bridge* in *System Settings > Network*; on Windows as
   "Thunderbolt(TM) Networking". Both sides usually self-assign `169.254.x.x`
   addresses. Note the address each side got (`ifconfig` on macOS, `ipconfig` on
   Windows).
2. **Check it is a different path from Wi-Fi.** From the controller laptop, run
   `python test/link_check.py <wifi-address> <cable-address> --port 9100`. The
   cable should answer and be faster. If the cable does not answer, the machines
   are not linked yet (wrong cable or port, or a Thunderbolt Bridge that is
   inactive).
3. **Start the worker so it advertises the cable.** Point it at the controller's
   *cable* address. The worker asks the operating system which of its own
   addresses routes to that controller address and advertises that one, so with
   the cable address it advertises its cable address:

   ```
   HYPERPOD_CONTROLLER=http://<controller-cable-address>:8080 ./hyperpod-worker
   ```

   This chooses what the worker *advertises*. Its heartbeats and registrations
   may still be redirected to whichever controller address its discovery
   broadcast was answered on (the worker follows the controller's reply). That
   is control traffic, a few small messages every three seconds, and does not
   carry the RPC data. The RPC path is chosen by step 4.

4. **Let the controller choose.** If a worker is reachable at more than one
   address, the controller times a TCP connect to each and uses the fastest for
   RPC traffic. It logs the decision:

   ```
   link: worker "mac" reached at 169.254.10.2 310µs, 192.168.1.19 3.2ms; using 169.254.10.2:50052 for RPC
   ```

   It re-measures every five minutes, so a cable plugged in later is noticed.
5. **Keep the firewall open for the cable.** Allow TCP 9100 and 50052 and UDP
   50999 on the cable interface on both machines (the same rules as in
   `launchers/README.md`).

## What was verified, and what was not

**Verified on the development laptop (no cable):**

- The cost model above, with the real RPC code and a delay proxy.
- The controller really did replace a worker's advertised RPC address with the
  Wi-Fi address its broadcast came from, every three seconds. That is the bug this
  change fixes.
- With the change, a worker that advertises a cable address that is **not
  reachable** falls back to Wi-Fi and stays there (real controller process).
- The decision logic with injected latencies, in `controller/linkselect_test.go`.

**Not verified, because it needs a real second link and a Mac:**

- That the controller picks the cable when a real cable is faster. The unit tests
  cover the decision; no real cable has been measured.
- Whether `255.255.255.255` discovery broadcasts reach the controller over a
  point-to-point link on macOS and Windows. Forum posts say Windows sends such
  broadcasts out of one interface only and Apple's developer forum advises
  broadcasting per interface; neither was tested. If discovery does not find the
  Mac over the cable, the worker still registers by HTTP directly to the
  controller address you gave it.
- Any speed figure for an actual Mac. The Mac's Metal speed, its memory, and how
  llama.cpp splits layers between a CUDA GPU and Metal were not measured here.
- That a Thunderbolt IP link has the latency the articles claim. Measure it with
  `test/link_check.py` and substitute your number into the formula.
