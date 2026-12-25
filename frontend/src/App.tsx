import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  IconAffiliate,
  IconBolt,
  IconBrandApple,
  IconBrandUbuntu,
  IconBrandWindows,
  IconCircleCheck,
  IconCircleX,
  IconCopy,
  IconCheck,
  IconCpu,
  IconEye,
  IconLayoutDashboard,
  IconMessageChatbot,
  IconSearch,
  IconSelector,
  IconServer,
  IconX,
} from "@tabler/icons-react";
import { settle } from "@lucasmarkes/hairline";
import {
  AuthError, CONTROLLER, fetchModels, fetchPipeline, fetchStatus, infer, selectModel, setToken,
  type ModelsResp, type Pipeline, type Worker,
} from "./api";
import "./App.css";

type Page = "overview" | "nodes" | "playground";
type Filter = "all" | "healthy" | "down";

/**
 * Shown when the controller answers 401. The token is kept for this tab only
 * (see api.ts) and is never printed back into the page.
 */
function TokenGate({ rejected, onSubmit }: { rejected: boolean; onSubmit: (token: string) => void }) {
  const [value, setValue] = useState("");
  return (
    <form
      className="card token-gate"
      onSubmit={(e) => {
        e.preventDefault();
        if (value.trim()) onSubmit(value);
      }}
    >
      <div className="card-head">
        <h2>{rejected ? "API token rejected" : "API token required"}</h2>
      </div>
      <p className="token-gate-msg">
        {rejected
          ? "The controller refused the token. Check it matches HYPERPOD_API_TOKEN on the controller."
          : "This controller was started with HYPERPOD_API_TOKEN. Enter it to view the cluster."}
      </p>
      <div className="token-gate-row">
        <input
          type="password"
          autoComplete="off"
          spellCheck={false}
          aria-label="API token"
          placeholder="API token"
          value={value}
          onChange={(e) => setValue(e.target.value)}
        />
        <button className="btn-primary" type="submit" disabled={!value.trim()}>
          Connect
        </button>
      </div>
    </form>
  );
}

function OsIcon({ os }: { os: string }) {
  const o = os.toLowerCase();
  if (o.includes("win")) return <IconBrandWindows size={16} />;
  if (o.includes("darwin") || o.includes("mac")) return <IconBrandApple size={16} />;
  return <IconBrandUbuntu size={16} />;
}

function StatusPill({ healthy }: { healthy: boolean }) {
  return healthy ? (
    <span className="pill pill-ok">
      <IconCircleCheck size={13} /> Healthy
    </span>
  ) : (
    <span className="pill pill-down">
      <IconCircleX size={13} /> Down
    </span>
  );
}

function measured(value: number | null | undefined, suffix = "", digits = 0) {
  return value == null ? "Unavailable" : `${value.toFixed(digits)}${suffix}`;
}

function memoryPair(available: number | null | undefined, total: number | null | undefined) {
  if (available == null && total == null) return "Unavailable";
  return `${available == null ? "?" : available.toFixed(0)} / ${total == null ? "?" : total.toFixed(0)} MiB`;
}

/**
 * A short, readable label from a GGUF file name. The tier labels used to be
 * hardcoded ("3B"), which became wrong as soon as the model could be changed,
 * so they are derived from the file actually loaded.
 */
function modelLabel(name: string | null | undefined, fallback: string) {
  if (!name) return fallback;
  const m = name.replace(/\.gguf$/i, "").match(/^(?:Meta-)?(Llama)-?([\d.]+)-(\d+B)/i);
  if (m) return `${m[1]} ${m[2]} ${m[3].toUpperCase()}`;
  return name.replace(/\.gguf$/i, "");
}

/** Bytes to GB, decimal, matching how model files are advertised. */
function modelSize(bytes: number | null | undefined) {
  if (!bytes) return null;
  return `${(bytes / 1e9).toFixed(2)} GB`;
}

function powerState(online: boolean | null | undefined) {
  return online == null ? "Unavailable" : online ? "AC online" : "On battery";
}

export default function App() {
  const [page, setPage] = useState<Page>(() => {
    const h = window.location.hash.slice(1);
    return h === "nodes" || h === "playground" ? h : "overview";
  });
  const [workers, setWorkers] = useState<Worker[]>([]);
  const [online, setOnline] = useState(false);
  // Set when the controller answers 401. `rejected` is true if a token was sent.
  const [auth, setAuth] = useState<{ rejected: boolean } | null>(null);
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [sortAsc, setSortAsc] = useState(true);
  const [selected, setSelected] = useState<Worker | null>(null);
  const [copied, setCopied] = useState("");
  const [joined, setJoined] = useState<Set<string>>(new Set());
  const seen = useRef<Set<string>>(new Set());
  const searchRef = useRef<HTMLInputElement>(null);
  const waitingRef = useRef<HTMLDivElement | null>(null);

  // playground
  const [prompt, setPrompt] = useState("In one sentence, what is teamwork?");
  const [tier, setTier] = useState<"small" | "big">("big");
  // Output length is the user's call: more tokens means a longer wait,
  // and over Wi-Fi that difference is measured in tens of seconds.
  const [maxTokens, setMaxTokens] = useState(320);
  const [answer, setAnswer] = useState("");
  const [servedBy, setServedBy] = useState("");
  const [truncated, setTruncated] = useState(false);
  const [placement, setPlacement] = useState("");
  const [pipeline, setPipeline] = useState<Pipeline | null>(null);
  const [models, setModels] = useState<ModelsResp | null>(null);
  const [switching, setSwitching] = useState("");
  const [elapsed, setElapsed] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);

  // The waiting figure exists only while the cluster is empty; mount it on the
  // placeholder and destroy it as soon as a node arrives.
  const clusterEmpty = workers.length === 0;
  useEffect(() => {
    const el = waitingRef.current;
    if (!el) return;
    const fig = settle(el, { intensity: 0.7, label: "Scattered laptops assembling into a cluster" });
    return () => fig.destroy();
  }, [clusterEmpty, page]);

  const refresh = useCallback(async () => {
    try {
      const list = await fetchStatus();
      fetchModels().then(setModels).catch(() => setModels(null));
      for (const w of list) {
        if (!seen.current.has(w.worker_id)) {
          seen.current.add(w.worker_id);
          setJoined((p) => new Set(p).add(w.worker_id));
          setTimeout(
            () =>
              setJoined((p) => {
                const n = new Set(p);
                n.delete(w.worker_id);
                return n;
              }),
            900,
          );
        }
      }
      setWorkers(list);
      setPipeline(await fetchPipeline().catch(() => null));
      setOnline(true);
      setAuth(null);
      setSelected((cur) => (cur ? (list.find((w) => w.worker_id === cur.worker_id) ?? cur) : cur));
    } catch (e) {
      if (e instanceof AuthError) {
        // The controller is reachable but refused us: say so, instead of
        // reporting it as offline.
        setOnline(true);
        setAuth({ rejected: e.hadToken });
        setWorkers([]);
      } else {
        setOnline(false);
      }
    }
  }, []);

  const submitToken = (token: string) => {
    setToken(token);
    setAuth(null);
    void refresh();
  };

  useEffect(() => {
    window.history.replaceState(null, "", `#${page}`);
  }, [page]);

  useEffect(() => {
    const initial = window.setTimeout(() => void refresh(), 0);
    const id = window.setInterval(refresh, 1500);
    return () => {
      window.clearTimeout(initial);
      window.clearInterval(id);
    };
  }, [refresh]);

  // keyboard: Ctrl/Cmd+K search, 1/2/3 switch pages, Esc closes panel
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing = (e.target as HTMLElement)?.tagName.match(/INPUT|TEXTAREA/);
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPage("nodes");
        setTimeout(() => searchRef.current?.focus(), 0);
      } else if (e.key === "Escape") {
        setSelected(null);
      } else if (!typing && ["1", "2", "3"].includes(e.key)) {
        setPage((["overview", "nodes", "playground"] as Page[])[Number(e.key) - 1]);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const healthy = workers.filter((w) => w.healthy).length;
  const down = workers.length - healthy;

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return workers
      .filter((w) => (filter === "all" ? true : filter === "healthy" ? w.healthy : !w.healthy))
      .filter((w) =>
        !q
          ? true
          : [w.worker_id, w.gpu, w.os, w.address, w.rpc_addr].some((v) => v.toLowerCase().includes(q)),
      )
      .sort((a, b) =>
        sortAsc ? a.worker_id.localeCompare(b.worker_id) : b.worker_id.localeCompare(a.worker_id),
      );
  }, [workers, filter, query, sortAsc]);

  const copy = async (text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(text);
      setTimeout(() => setCopied(""), 1200);
    } catch {
      /* clipboard unavailable */
    }
  };

  const ask = async () => {
    if (!prompt.trim() || busy) return;
    setBusy(true);
    setAnswer("");
    setServedBy("");
    setTruncated(false);
    setPlacement("");
    setElapsed(null);
    const t0 = performance.now();
    try {
      const d = await infer(prompt, tier, maxTokens);
      setElapsed((performance.now() - t0) / 1000);
      if (d.ok) {
        setAnswer(d.text ?? "");
        setServedBy(d.worker_id ?? "");
        setTruncated(d.truncated === true);
        setPlacement(d.placement ?? "");
      } else setAnswer(d.loading ? `⏳ ${d.error}` : `Error: ${d.error ?? "unknown"}`);
    } catch (e) {
      if (e instanceof AuthError) {
        setAuth({ rejected: e.hadToken });
        setAnswer(e.message);
      } else {
        setAnswer(`Request failed: ${String(e)}`);
      }
    } finally {
      setBusy(false);
    }
  };

  // topology geometry. R leaves room for the labels drawn below each node.
  const V = 460;
  const C = V / 2;
  const R = 128;
  const remote = workers.filter((w) => !w.local);
  const localNode = workers.find((w) => w.local);
  const pos = remote.map((_, i) => {
    const a = ((-90 + (360 / Math.max(remote.length, 1)) * i) * Math.PI) / 180;
    return { x: C + R * Math.cos(a), y: C + R * Math.sin(a) };
  });

  const nav: { id: Page; label: string; icon: React.ReactNode }[] = [
    { id: "overview", label: "Overview", icon: <IconLayoutDashboard size={18} /> },
    { id: "nodes", label: "Nodes", icon: <IconServer size={18} /> },
    { id: "playground", label: "Playground", icon: <IconMessageChatbot size={18} /> },
  ];

  return (
    <div className="shell">
      {/* icon rail */}
      <aside className="rail">
        <div className="rail-logo" title="HyperPod">
          <IconAffiliate size={20} />
        </div>
        {nav.map((n) => (
          <button
            key={n.id}
            className={`rail-btn ${page === n.id ? "active" : ""}`}
            onClick={() => setPage(n.id)}
            aria-label={n.label}
          >
            {n.icon}
            <span>{n.label}</span>
          </button>
        ))}
      </aside>

      {/* section sidebar */}
      <aside className="side">
        <div className="side-title">HyperPod</div>
        <div className="side-group">Cluster</div>
        {nav.map((n) => (
          <button
            key={n.id}
            className={`side-item ${page === n.id ? "active" : ""}`}
            onClick={() => setPage(n.id)}
          >
            {n.icon}
            {n.label}
            {n.id === "nodes" && <span className="side-count">{workers.length}</span>}
          </button>
        ))}
        <div className="side-foot">
          <span className={`dot ${online ? "dot-ok" : "dot-down"}`} />
          <div>
            <div className="side-foot-t">
              {auth ? (auth.rejected ? "Token rejected" : "Token required") : online ? "Controller online" : "Controller offline"}
            </div>
            <div className="side-foot-s">{CONTROLLER.replace("http://", "")}</div>
          </div>
        </div>
      </aside>

      {/* main */}
      <div className="main">
        <header className="topbar">
          <label className="search">
            <IconSearch size={15} />
            <input
              ref={searchRef}
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setPage("nodes");
              }}
              placeholder="Search nodes…"
            />
            <kbd>Ctrl K</kbd>
          </label>
          <span className={`conn ${online && !auth ? "conn-ok" : "conn-down"}`}>
            {online && !auth ? <IconCircleCheck size={14} /> : <IconCircleX size={14} />}
            {auth ? "Locked" : online ? "Connected" : "Disconnected"}
          </span>
        </header>

        <main className="content">
          {auth && <TokenGate rejected={auth.rejected} onSubmit={submitToken} />}
          {page === "overview" && (
            <>
              <div className="page-head">
                <IconLayoutDashboard size={18} />
                <h1>Overview</h1>
                <span className="page-sub">
                  · {workers.length} nodes · {healthy} healthy
                </span>
              </div>

              <div className="stats">
                <div className="stat">
                  <div className="stat-l">Nodes</div>
                  <div className="stat-v">{workers.length}</div>
                </div>
                <div className="stat">
                  <div className="stat-l">Healthy</div>
                  <div className="stat-v ok">{healthy}</div>
                </div>
                <div className="stat">
                  <div className="stat-l">Down</div>
                  <div className={`stat-v ${down ? "down" : ""}`}>{down}</div>
                </div>
                <div className="stat">
                  <div className="stat-l">
                    Big tier · {modelLabel(pipeline?.model_name, "not set")}
                    {modelSize(pipeline?.model_bytes) && (
                      <> · {modelSize(pipeline?.model_bytes)}</>
                    )}
                  </div>
                  <div className={`stat-v sm ${pipeline?.split ? "ok" : ""}`}>
                    {!pipeline || pipeline.state === "down"
                      ? "Not loaded"
                      : pipeline.state === "loading"
                        ? "Loading…"
                        : pipeline.split
                          ? "Split"
                          : "Local only"}
                  </div>
                </div>
              </div>

              <section className="card">
                <div className="card-head">
                  <h2>Topology</h2>
                  <span className="muted">Controller at center · nodes join automatically</span>
                </div>
                {clusterEmpty ? (
                  <div className="waiting">
                    <div
                      ref={waitingRef}
                      className="waiting-fig"
                      aria-label="Scattered laptops assembling into a cluster"
                    />
                    <p className="empty">
                      Waiting for laptops on this Wi-Fi. Start a worker and it appears here.
                    </p>
                  </div>
                ) : (
                  <svg className="topo" viewBox={`0 0 ${V} ${V}`} role="img" aria-label="Cluster topology">
                    {pos.map((p, i) => (
                    <line
                      key={`l${remote[i].worker_id}`}
                      x1={C}
                      y1={C}
                      x2={p.x}
                      y2={p.y}
                      className={`link ${remote[i].healthy ? "link-ok" : "link-down"}`}
                    />
                  ))}
                  <g className="hub">
                    <circle cx={C} cy={C} r={42} />
                    <text x={C} y={C - 3} className="hub-t">Controller</text>
                    <text x={C} y={C + 13} className="hub-s">{localNode ? `this laptop · ${localNode.gpu}` : "this laptop"}</text>
                  </g>
                  {pos.map((p, i) => {
                    const w = remote[i];
                    return (
                      <g
                        key={`n${w.worker_id}`}
                        transform={`translate(${p.x} ${p.y})`}
                        className={`tnode ${w.healthy ? "tn-ok" : "tn-down"} ${joined.has(w.worker_id) ? "tn-join" : ""}`}
                        onClick={() => setSelected(w)}
                      >
                        <circle r={32} />
                        <text y={52} className="tn-id">{w.worker_id.replace("worker-", "")}</text>
                        <text y={70} className="tn-s">{w.healthy ? w.gpu : "DOWN"}</text>
                      </g>
                      );
                    })}
                  </svg>
                )}
              </section>

              <section className="card models-card">
                <div className="card-head">
                  <h2>Big-tier model</h2>
                  <span className="muted">
                    {models?.measured_capacity_mib != null
                      ? `${models.measured_capacity_mib.toLocaleString()} MiB measured free across the pool`
                      : "capacity not measured"}
                  </span>
                </div>

                {!models?.ok ? (
                  <p className="empty">{models?.error ?? "Loading the catalogue…"}</p>
                ) : (
                  <>
                    <div className="model-list">
                      {(models.models ?? []).map((m) => (
                        <button
                          key={m.path}
                          className={`model-row ${m.selected ? "on" : ""}`}
                          onClick={async () => {
                            if (m.selected || switching) return;
                            setSwitching(m.path);
                            try {
                              await selectModel(m.path);
                              setModels(await fetchModels());
                              setPipeline(await fetchPipeline());
                            } catch (e) {
                              if (e instanceof AuthError) setAuth({ rejected: e.hadToken });
                              else throw e;
                            } finally {
                              setSwitching("");
                            }
                          }}
                          disabled={switching !== ""}
                          aria-pressed={m.selected}
                        >
                          <span className="model-pick">
                            {m.selected ? <IconCircleCheck size={15} /> : <span className="model-dot" />}
                          </span>
                          <span className="model-name mono">{m.name}</span>
                          <span className="model-size num">{(m.bytes / 1e9).toFixed(2)} GB</span>
                          <span className={`fit fit-${m.fit.replace(" ", "-")}`}>{m.fit}</span>
                          <span className="model-reason">
                            {switching === m.path ? "switching…" : m.reason}
                          </span>
                        </button>
                      ))}
                    </div>

                    <p className="models-foot muted">
                      Counted: {models.contributors?.length ? models.contributors.join(" · ") : "nothing"}.
                      {" "}Reserve {models.reserve_mib} MiB per device.
                      {models.reclaimed_mib ? (
                        <>
                          {" "}Includes {models.reclaimed_mib.toLocaleString()} MiB the loaded model
                          releases when you switch away from it.
                        </>
                      ) : null}
                      {models.unmeasured?.length ? (
                        <>
                          {" "}Not counted: {models.unmeasured.join(" · ")} — so these verdicts are a
                          lower bound.
                        </>
                      ) : null}
                    </p>
                  </>
                )}
              </section>

              <section className="card place-card">
                <div className="card-head">
                  <h2>Big-tier model placement</h2>
                  <span className="muted">
                    {pipeline?.model_name && (
                      <>
                        {pipeline.model_name}
                        {modelSize(pipeline.model_bytes) && <> · {modelSize(pipeline.model_bytes)}</>}
                        {" · "}
                      </>
                    )}
                    Reported by llama.cpp while loading
                    {pipeline && pipeline.generation > 0 && <> · build {pipeline.generation}</>}
                  </span>
                </div>
                {!pipeline || !pipeline.devices || pipeline.devices.length === 0 ? (
                  <p className="empty">
                    {pipeline?.state === "loading" ? "Loading the model…" : "Not loaded yet. Send a Big-tier prompt to load it."}
                  </p>
                ) : (
                  <div className="place-list">
                    {(() => {
                      const total = pipeline.devices.reduce((a, d) => a + d.mib, 0) || 1;
                      return pipeline.devices.map((d) => {
                        const remoteDev = d.device.startsWith("RPC");
                        return (
                          <div key={d.device} className="place-row">
                            <span className="place-dev mono">{d.device}</span>
                            <span className="place-where">{remoteDev ? "remote laptop" : d.device.startsWith("CPU") ? "this laptop · RAM" : "this laptop · GPU"}</span>
                            <div className="place-bar">
                              <span className={remoteDev ? "remote" : ""} style={{ width: `${(d.mib / total) * 100}%` }} />
                            </div>
                            <span className="num place-mib">{d.mib.toFixed(0)} MiB</span>
                          </div>
                        );
                      });
                    })()}
                    <div className="place-foot muted">
                      <div>
                        {pipeline.split
                          ? "Split: part of the model runs on a remote laptop."
                          : "Not split: the whole model is on this laptop."}
                      </div>
                      <div className="mono">
                        Scheduler: {pipeline.scheduler_strategy || "Unavailable"}
                        {pipeline.tensor_split
                          ? ` · weights ${pipeline.tensor_split} MiB · ${pipeline.vram_reserve_mib} MiB reserve/device`
                          : " · custom weights unavailable; llama.cpp probes devices"}
                      </div>
                    </div>
                  </div>
                )}
              </section>
            </>
          )}

          {page === "nodes" && (
            <>
              <div className="page-head">
                <IconServer size={18} />
                <h1>Nodes</h1>
                <span className="page-sub">
                  · {workers.length} nodes · {healthy} healthy
                </span>
              </div>

              <div className="tabs-row">
                <div className="tabs">
                  {(
                    [
                      ["all", "All", workers.length],
                      ["healthy", "Healthy", healthy],
                      ["down", "Down", down],
                    ] as [Filter, string, number][]
                  ).map(([id, label, n]) => (
                    <button
                      key={id}
                      className={`tab ${filter === id ? "active" : ""}`}
                      onClick={() => setFilter(id)}
                    >
                      {label} <span className="tab-n">{n}</span>
                    </button>
                  ))}
                </div>
              </div>

              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>
                        <button className="th-sort" onClick={() => setSortAsc((s) => !s)}>
                          Node <IconSelector size={13} />
                        </button>
                      </th>
                      <th>GPU</th>
                      <th>Free / total VRAM</th>
                      <th>Load / temperature</th>
                      <th>Last seen</th>
                      <th>Status</th>
                      <th className="th-r">Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((w) => (
                      <tr key={w.worker_id} className={selected?.worker_id === w.worker_id ? "sel" : ""}>
                        <td>
                          <div className="node-cell">
                            <span className="avatar">
                              <OsIcon os={w.os} />
                            </span>
                            <div>
                              <div className="node-name">
                                {w.worker_id}
                                {w.local && <span className="tag tag-inline">This laptop</span>}
                              </div>
                              <div className="node-sub">{w.address.replace("http://", "")}</div>
                            </div>
                          </div>
                        </td>
                        <td>
                          <div className="cell-main">
                            <IconCpu size={14} /> {w.gpu}
                          </div>
                          <div className="node-sub">{w.os}</div>
                        </td>
                        <td className="num">
                          {memoryPair(
                            w.telemetry?.gpu?.vram_free_mib,
                            w.telemetry?.gpu?.vram_total_mib,
                          )}
                        </td>
                        <td>
                          <div className="cell-main num">
                            {measured(w.telemetry?.gpu?.utilization_percent, "%")}
                          </div>
                          <div className="node-sub num">
                            {measured(w.telemetry?.gpu?.temperature_celsius, "°C")}
                          </div>
                        </td>
                        <td className="num">{w.last_seen_secs.toFixed(1)}s ago</td>
                        <td>
                          <StatusPill healthy={w.healthy} />
                        </td>
                        <td className="td-r">
                          <button className="icon-btn" onClick={() => setSelected(w)} aria-label="View details">
                            <IconEye size={16} />
                          </button>
                          <button
                            className="icon-btn"
                            onClick={() => copy(w.rpc_addr)}
                            disabled={!w.rpc_addr}
                            aria-label="Copy RPC endpoint"
                          >
                            {copied === w.rpc_addr && w.rpc_addr ? <IconCheck size={16} /> : <IconCopy size={16} />}
                          </button>
                        </td>
                      </tr>
                    ))}
                    {rows.length === 0 && (
                      <tr>
                        <td colSpan={7} className="empty-row">
                          {workers.length === 0 ? "No nodes have joined yet." : "No nodes match this filter."}
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
              <div className="table-foot">
                Showing <b>{rows.length}</b> of <b>{workers.length}</b>
              </div>
            </>
          )}

          {page === "playground" && (
            <>
              <div className="page-head">
                <IconMessageChatbot size={18} />
                <h1>Playground</h1>
                <span className="page-sub">· send a prompt to the cluster</span>
              </div>
              <section className="card">
                <label className="field-l" htmlFor="prompt">
                  Prompt
                </label>
                <textarea id="prompt" value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={4} />
                <div className="pg-controls">
                  <div className="seg" role="radiogroup" aria-label="Model tier">
                    <button className={tier === "small" ? "on" : ""} onClick={() => setTier("small")}>
                      <IconBolt size={14} /> Small · {modelLabel(pipeline?.small_model_name, "1B")}
                    </button>
                    <button className={tier === "big" ? "on" : ""} onClick={() => setTier("big")}>
                      <IconAffiliate size={14} /> Big · {modelLabel(pipeline?.model_name, "big")}
                      {modelSize(pipeline?.model_bytes) && (
                        <span className="seg-size">{modelSize(pipeline?.model_bytes)}</span>
                      )}
                    </button>
                  </div>
                  <div className="seg" role="radiogroup" aria-label="Response length">
                    {[
                      { n: 128, label: "Short" },
                      { n: 320, label: "Medium" },
                      { n: 1024, label: "Long" },
                    ].map((o) => (
                      <button
                        key={o.n}
                        className={maxTokens === o.n ? "on" : ""}
                        onClick={() => setMaxTokens(o.n)}
                        aria-pressed={maxTokens === o.n}
                        title={`${o.n} output tokens`}
                      >
                        {o.label}
                      </button>
                    ))}
                  </div>
                  <button className="btn-primary" onClick={ask} disabled={busy || !online}>
                    {busy ? "Generating…" : "Send"}
                  </button>
                </div>
                {(answer || busy) && (
                  <div className="answer" aria-live="polite">
                    {servedBy && (
                      <div className="served">
                        <span className="tag">{servedBy}</span>
                        {elapsed !== null && <span className="muted num">{elapsed.toFixed(1)}s</span>}
                      </div>
                    )}
                    {placement && (
                      <div className="placement">
                        <span className="muted">Weights on:</span> <span className="mono">{placement}</span>
                      </div>
                    )}
                    <p>{busy ? "Generating…" : answer}</p>
                    {!busy && truncated && (
                      <p className="truncated-note">
                        Cut off at {maxTokens} output tokens, so this answer is incomplete.
                        {maxTokens < 1024 && " Choose a longer response length and send again."}
                      </p>
                    )}
                  </div>
                )}
              </section>
            </>
          )}
        </main>

        <footer className="hints">
          <kbd>Ctrl</kbd>
          <kbd>K</kbd> search
          <span className="sep" />
          <kbd>1</kbd>
          <kbd>2</kbd>
          <kbd>3</kbd> switch page
          <span className="sep" />
          <kbd>Esc</kbd> close panel
          <span className="built-with">Built with Llama</span>
        </footer>
      </div>

      {/* nonmodal side panel (Sheet) */}
      {selected && (
        <aside className="sheet" aria-label="Node details">
          <div className="sheet-head">
            <span className="avatar">
              <OsIcon os={selected.os} />
            </span>
            <div className="sheet-title">
              <div className="node-name">{selected.worker_id}</div>
              <StatusPill healthy={selected.healthy} />
            </div>
            <button className="icon-btn" onClick={() => setSelected(null)} aria-label="Close">
              <IconX size={16} />
            </button>
          </div>
          <dl className="kv">
            <dt>GPU (measured)</dt>
            <dd>{selected.telemetry?.gpu?.name ?? "Unavailable"}</dd>
            <dt>Free / total VRAM</dt>
            <dd className="num">
              {memoryPair(
                selected.telemetry?.gpu?.vram_free_mib,
                selected.telemetry?.gpu?.vram_total_mib,
              )}
            </dd>
            <dt>GPU utilization</dt>
            <dd className="num">{measured(selected.telemetry?.gpu?.utilization_percent, "%")}</dd>
            <dt>GPU temperature</dt>
            <dd className="num">{measured(selected.telemetry?.gpu?.temperature_celsius, "°C")}</dd>
            <dt>GPU power draw / limit</dt>
            <dd className="num">
              {measured(selected.telemetry?.gpu?.power_draw_watts, " W", 1)} / {measured(selected.telemetry?.gpu?.power_limit_watts, " W", 1)}
            </dd>
            <dt>Available / total system RAM</dt>
            <dd className="num">
              {memoryPair(
                selected.telemetry?.memory?.available_mib,
                selected.telemetry?.memory?.total_mib,
              )}
            </dd>
            <dt>Battery / AC</dt>
            <dd className="num">
              {measured(selected.telemetry?.power?.battery_percent, "%")} · {powerState(selected.telemetry?.power?.ac_online)}
            </dd>
            <dt>Telemetry source</dt>
            <dd className="mono">
              {selected.telemetry
                ? [
                    selected.telemetry.gpu?.source,
                    selected.telemetry.memory?.source,
                    selected.telemetry.power?.source,
                  ]
                    .filter(Boolean)
                    .join(" · ") || "Unavailable"
                : "Unavailable"}
            </dd>
            <dt>Operating system</dt>
            <dd>{selected.os}</dd>
            <dt>Worker address</dt>
            <dd className="mono">{selected.address}</dd>
            <dt>RPC endpoint</dt>
            <dd className="mono">{selected.rpc_addr || "Unavailable"}</dd>
            <dt>Last heartbeat</dt>
            <dd className="num">{selected.last_seen_secs.toFixed(1)}s ago</dd>
          </dl>
        </aside>
      )}
    </div>
  );
}
