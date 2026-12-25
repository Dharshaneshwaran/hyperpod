// API client for the HyperPod Go controller.
export const CONTROLLER: string =
  (import.meta.env.VITE_CONTROLLER as string) || "http://127.0.0.1:8080";

// ---- API token ---------------------------------------------------------
// The controller can require `Authorization: Bearer <token>` (it does when
// HYPERPOD_API_TOKEN is set on it). The token is typed into the dashboard and
// kept in sessionStorage, so it is gone when the tab closes. It is never read
// from a build-time variable: anything in a Vite bundle is public.
const TOKEN_KEY = "hyperpod_api_token";

function storage(): Storage | null {
  try {
    return window.sessionStorage;
  } catch {
    return null; // storage can be blocked; the token then lives only in memory
  }
}

let memoryToken = "";

export function getToken(): string {
  return storage()?.getItem(TOKEN_KEY) ?? memoryToken;
}

export function setToken(token: string): void {
  const value = token.trim();
  memoryToken = value;
  const s = storage();
  if (!s) return;
  if (value) s.setItem(TOKEN_KEY, value);
  else s.removeItem(TOKEN_KEY);
}

/** The controller answered 401: it needs a token, or rejected the one sent. */
export class AuthError extends Error {
  /** True if a token was sent and refused; false if none was set. */
  hadToken: boolean;
  constructor(hadToken: boolean) {
    super(
      hadToken
        ? "The controller rejected the API token."
        : "The controller requires an API token.",
    );
    this.name = "AuthError";
    this.hadToken = hadToken;
  }
}

/** fetch against the controller, with the token attached when one is set. */
async function apiFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const token = getToken();
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const r = await fetch(`${CONTROLLER}${path}`, { ...init, headers });
  if (r.status === 401) throw new AuthError(token !== "");
  return r;
}

export type Telemetry = {
  schema_version: number;
  collected_at_unix_ms: number;
  gpu: {
    source: string;
    name: string | null;
    vram_total_mib: number | null;
    vram_free_mib: number | null;
    utilization_percent: number | null;
    temperature_celsius: number | null;
    power_draw_watts: number | null;
    power_limit_watts: number | null;
  } | null;
  memory: {
    source: string;
    total_mib: number | null;
    available_mib: number | null;
  } | null;
  power: {
    source: string;
    battery_percent: number | null;
    ac_online: boolean | null;
  } | null;
};

export type Worker = {
  worker_id: string;
  address: string;
  rpc_addr: string;
  gpu: string;
  os: string;
  healthy: boolean;
  last_seen_secs: number;
  local: boolean; // runs on the controller's own laptop
  telemetry: Telemetry | null;
};

export type InferResp = {
  ok: boolean;
  worker_id?: string;
  text?: string;
  error?: string;
  placement?: string;
  split?: boolean;
  loading?: boolean;
  /** True when llama.cpp stopped at the token limit, so the answer is incomplete. */
  truncated?: boolean;
};

export type DevicePlacement = { device: string; mib: number };
export type Pipeline = {
  generation: number;
  /** GGUF file name and its size on disk, from the controller. */
  model_name?: string;
  model_bytes?: number;
  small_model_name?: string;
  state: "down" | "loading" | "ready";
  rpc_workers: string[] | null;
  devices: DevicePlacement[] | null;
  offloaded: string;
  split: boolean;
  scheduler_strategy: string;
  tensor_split: string;
  split_weights_mib: number[] | null;
  vram_reserve_mib: number;
};

export async function fetchPipeline(): Promise<Pipeline | null> {
  const r = await apiFetch(`/pipeline`);
  const d = (await r.json()) as { enabled: boolean; pipeline?: Pipeline };
  return d.enabled && d.pipeline ? d.pipeline : null;
}

export async function fetchStatus(): Promise<Worker[]> {
  const r = await apiFetch(`/status`);
  const d = (await r.json()) as { ok: boolean; workers?: Worker[] };
  return d.workers ?? [];
}

export async function infer(
  prompt: string,
  tier: "small" | "big",
  nPredict = 320,
): Promise<InferResp> {
  const r = await apiFetch(`/infer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, tier, n_predict: nPredict }),
  });
  return (await r.json()) as InferResp;
}

export type ModelFit = "fits" | "tight" | "too large" | "unknown";

export type ModelEntry = {
  name: string;
  path: string;
  bytes: number;
  mib: number;
  fit: ModelFit;
  reason: string;
  selected: boolean;
};

export type ModelsResp = {
  ok: boolean;
  models?: ModelEntry[];
  /** Sum of free VRAM over devices that actually reported a figure. */
  measured_capacity_mib?: number;
  /** What was counted, and which healthy devices could not be. */
  contributors?: string[];
  unmeasured?: string[];
  reserve_mib?: number;
  /** VRAM counted because the loaded model is about to release it. */
  reclaimed_mib?: number;
  error?: string;
};

export async function fetchModels(): Promise<ModelsResp> {
  const r = await apiFetch(`/models`);
  if (!r.ok) throw new Error(`models ${r.status}`);
  return r.json();
}

export async function selectModel(path: string): Promise<{ ok: boolean; error?: string; note?: string }> {
  const r = await apiFetch(`/models/select`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
  return r.json();
}
