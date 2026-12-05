// Shared by every page of the console. Plain JavaScript, no framework and no build step.
//
// Everything that comes back from the gateway is written with textContent, never as
// markup, so an answer from a model can never inject anything into a page. Charts are
// SVG built element by element for the same reason. Nothing is loaded from outside.

export const $ = (id) => document.getElementById(id);

export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

const SVG = "http://www.w3.org/2000/svg";
export function svg(tag, attributes, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes || {})) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

export function pair(label, value, valueClass = "num") {
  const row = el("div", "kv");
  row.append(el("dt", "", label), el("dd", valueClass, value));
  return row;
}

export const number = (n) => (n === null || n === undefined ? "-" : Number(n).toLocaleString());
export const pct = (v) => (v === null || v === undefined ? "-" : `${Math.round(v * 100)}%`);
export const ms = (v) => (v === null || v === undefined ? "-" : `${Math.round(v)} ms`);

// The gateway's own gpt-4o-mini rates, used to price tokens that no provider billed.
export const RATES = { input: 0.15 / 1e6, output: 0.6 / 1e6 };
export const dollars = (usd) => `$${usd < 0.01 ? usd.toFixed(5) : usd.toFixed(3)}`;

export const LABELS = {
  exact_hit: "Exact hit", semantic_hit: "Semantic hit", miss: "Miss",
  bypass: "Provider directly", throttled: "Rate limited", error: "Error",
};
export const COLOURS = {
  exact_hit: "var(--green)", semantic_hit: "var(--blue)", miss: "var(--red)",
  bypass: "var(--violet)", throttled: "var(--amber)", error: "var(--faint)",
};

// --- talking to the gateway -------------------------------------------------

const KEY = { Authorization: "Bearer demo" };

export async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(String(response.status));
  return response.json();
}

/* One chat request, described: where the answer came from or why there was none.
   A 429 carries the wait in its Retry-After header. */
// A reply is capped so a small model cannot ramble: it finishes sooner, burns fewer tokens,
// and the gateway's estimate (which prices the reply by this cap) is closer to the truth.
const REPLY_LIMIT = 300;

// Small local models ramble, and on two CPUs every extra sentence is seconds of waiting and
// tokens burned. The console asks for short answers; API callers are not affected.
const BREVITY = { role: "system", content: "Answer concisely, in at most four sentences." };

export async function send(
  question,
  { bypass = false, attachments = [], model = chosenModel(), history = [], maxTokens = REPLY_LIMIT, brief = true } = {},
) {
  const started = performance.now();
  const result = { question, model, answeredBy: null, status: "error", answer: "", similarity: null, tokens: null,
                   left: null, wait: null, ms: 0, files: attachments.length, check: null };
  const headers = { "Content-Type": "application/json", ...KEY };
  if (bypass) headers["Cache-Control"] = "no-cache";
  const messages = [...(brief ? [BREVITY] : []), ...history, { role: "user", content: question }];
  const request = { model, max_tokens: maxTokens, messages };
  if (attachments.length) request.attachments = attachments;
  try {
    const response = await fetch("/v1/chat/completions", {
      method: "POST", headers, body: JSON.stringify(request),
    });
    const body = await response.json();
    result.left = response.headers.get("x-ratelimit-remaining-tokens");
    if (response.ok) {
      result.status = body.semcache_status;
      result.answer = body.choices[0].message.content;
      result.similarity = body.semcache_similarity;
      result.tokens = body.semcache_tokens;
      result.answeredBy = body.semcache_answered_by;
      result.check = body.semcache_check;
    } else if (response.status === 429) {
      result.status = "throttled";
      result.wait = response.headers.get("retry-after");
      result.answer = `Over the token budget. Try again in ${result.wait} s.`;
    } else {
      result.answer = body.error ? body.error.message : `HTTP ${response.status}`;
    }
  } catch (error) {
    result.answer = "No response from the gateway.";
  }
  result.ms = Math.round(performance.now() - started);
  return result;
}

/* Upload one file. Resolves to {ok: true, file} or {ok: false, message}. */
export async function upload(file) {
  try {
    const response = await fetch("/v1/attachments", {
      method: "POST",
      headers: { ...KEY, "X-Filename": encodeURIComponent(file.name),
                 "Content-Type": "application/octet-stream" },
      body: file,
    });
    const body = await response.json();
    if (!response.ok) return { ok: false, message: body.error ? body.error.message : `HTTP ${response.status}` };
    return { ok: true, file: body };
  } catch (error) {
    return { ok: false, message: "The upload did not reach the gateway." };
  }
}

// --- this browser session's requests ----------------------------------------

const STORE = "semcache.session";

export function readLog() {
  try {
    return JSON.parse(sessionStorage.getItem(STORE) || "[]");
  } catch (error) {
    return [];
  }
}

export function addToLog(result) {
  const record = {
    time: Date.now(), question: result.question.slice(0, 160), status: result.status, ms: result.ms,
    model: result.model,
    similarity: result.similarity, files: result.files,
    tokens: result.tokens ? {
      prompt: result.tokens.prompt, completion: result.tokens.completion, images: result.tokens.images,
      total: result.tokens.total, billed: result.tokens.billed, saved: result.tokens.saved,
      estimated: result.tokens.estimated,
    } : null,
  };
  try {
    sessionStorage.setItem(STORE, JSON.stringify([...readLog(), record].slice(-60)));
  } catch (error) { /* storage can be blocked; the page works without it */ }
  return record;
}

export function clearLog() {
  try { sessionStorage.removeItem(STORE); } catch (error) { /* ignored */ }
}

/* What a record's tokens would have cost at the gateway's rates: the saved ones, or the billed ones. */
export function priceOf(record, which) {
  if (!record.tokens || !record.tokens[which]) return 0;
  const t = record.tokens;
  const share = t[which] / (t.total || 1);
  return share * ((t.prompt + t.images) * RATES.input + t.completion * RATES.output);
}

// --- the header every page shares ------------------------------------------

const PAGES = [
  ["/", "Chat", "try"], ["/demo", "Guided demo", "demo"], ["/savings", "Savings", "savings"],
  ["/how-it-works", "How it works", "how"], ["/risks", "Risks", "risks"], ["/evidence", "Evidence", "evidence"],
];

export function mountHeader(active) {
  const bar = $("bar");
  const inner = el("div", "bar-inner");
  const brand = el("a", "brand", "Sem-Cache");
  brand.append(el("b", "", "/"), document.createTextNode("Router"));
  brand.href = "/";
  const tabs = el("nav", "tabs");
  tabs.setAttribute("aria-label", "Pages");
  for (const [href, label, id] of PAGES) {
    const link = el("a", "", label);
    link.href = href;
    if (id === active) link.setAttribute("aria-current", "page");
    tabs.append(link);
  }
  const status = el("div", "status");
  status.append(el("span", "chip", "Redis"), el("span", "chip", "Chroma"));
  status.children[0].id = "chip-redis";
  status.children[1].id = "chip-chroma";
  const theme = el("button", "icon-btn");
  theme.type = "button";
  theme.title = "Switch between light and dark";
  theme.setAttribute("aria-label", "Switch between light and dark");
  theme.addEventListener("click", toggleTheme);
  status.append(theme);
  inner.append(brand, tabs, status);
  bar.append(inner);
  refreshStatus();
  setInterval(refreshStatus, 5000);
}

export async function refreshStatus() {
  try {
    const health = await getJSON("/health");
    for (const name of ["redis", "chroma"]) {
      const state = health.dependencies[name];
      const chip = $(`chip-${name}`);
      chip.className = `chip ${state}`;
      chip.textContent = `${name === "redis" ? "Redis" : "Chroma"} ${state}`;
    }
    return health.dependencies;
  } catch (error) {
    const chip = $("chip-redis");
    chip.className = "chip unreachable";
    chip.textContent = "Gateway unreachable";
    return null;
  }
}

export function footer(text) {
  const node = $("footer");
  if (node) node.textContent = text;
}

// --- theme -------------------------------------------------------------------

function applyTheme(name) {
  if (name) document.documentElement.dataset.theme = name;
  else delete document.documentElement.dataset.theme;
}

try { applyTheme(localStorage.getItem("semcache.theme")); } catch (error) { /* follows the system */ }

function toggleTheme() {
  const dark = document.documentElement.dataset.theme === "dark"
    || (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
  const next = dark ? "light" : "dark";
  applyTheme(next);
  try { localStorage.setItem("semcache.theme", next); } catch (error) { /* not remembered */ }
}

// --- models ------------------------------------------------------------------

let model = "gpt-4o-mini";
export const chosenModel = () => model;

/* The models the gateway offers. Resolves to the list, and remembers the choice per browser. */
// Models that cannot look at a picture, so the picker can say so.
export const textOnly = new Set();

export async function loadModels() {
  let listed = { models: [{ id: model }], default: model };
  try { listed = await getJSON("/models"); } catch (error) { /* keep the fallback */ }
  let saved = null;
  try { saved = localStorage.getItem("semcache.model"); } catch (error) { /* ignored */ }
  const ids = listed.models.map((m) => m.id);
  textOnly.clear();
  for (const entry of listed.models) if (entry.vision === false) textOnly.add(entry.id);
  model = ids.includes(saved) ? saved : (listed.default || ids[0] || model);
  return ids;
}

export function chooseModel(id) {
  model = id;
  try { localStorage.setItem("semcache.model", id); } catch (error) { /* not remembered */ }
}

// --- the receipt: estimated, burned, saved ------------------------------------

/* What a request cost, as a printed slip: the guess before the call, the tokens actually
   used, and what the cache kept out of the provider's bill. */
export function receipt(tokens, status) {
  const slip = el("div", "receipt");
  const head = el("h4");
  head.append(el("span", "", "Token receipt"), el("span", "", LABELS[status] || status));
  slip.append(head);
  const line = (label, value, klass = "") => {
    const row = el("div", `line ${klass}`);
    row.append(el("span", "", label), el("b", "", value));
    return row;
  };
  if (tokens.estimated !== null && tokens.estimated !== undefined) {
    slip.append(line("Estimated before sending", number(tokens.estimated)));
  }
  slip.append(line(tokens.pictures ? "Your prompt and pictures" : "Your prompt", number(tokens.prompt)));
  if (tokens.images) slip.append(line("Images (estimated)", number(tokens.images)));
  slip.append(line("The reply", number(tokens.completion)));
  slip.append(el("div", "rule"));
  slip.append(line("Total tokens", number(tokens.total), "total"));
  slip.append(line("Burned (billed)", number(tokens.billed), "burned"));
  slip.append(line("Saved by the cache", number(tokens.saved), "saved"));
  if (tokens.verification) {
    slip.append(el("div", "rule"));
    slip.append(line("Checking the match", number(tokens.verification)));
    if (tokens.saved) {
      const net = tokens.saved - tokens.verification;
      slip.append(line("Net saved", `${net < 0 ? "-" : ""}${number(Math.abs(net))}`, "saved"));
    }
  }
  if (tokens.estimated && tokens.billed) {
    const gap = tokens.billed - tokens.estimated;
    const note = gap === 0 ? "The estimate was exact."
      : `The estimate was ${Math.abs(gap)} ${gap > 0 ? "under" : "over"}.`;
    slip.append(el("div", "skew", note));
  }
  return slip;
}

// --- small helpers -------------------------------------------------------------

export function toast(message) {
  const node = el("div", "toast", message);
  document.body.append(node);
  setTimeout(() => node.remove(), 2200);
}

export function download(name, text, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = el("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
