"""Interactive SVG Flowchart Studio UI for Hermes Harness Tree.

Served at GET / and GET /studio with zero external CDN dependencies.
UI follows strict minimal labels-only styling (explanations on hover / '?' only).
"""

from __future__ import annotations

STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>JAVY Agent Tree</title>
<style>
  :root {
    --bg: #0b0c10;
    --panel: #13151b;
    --card: #171a22;
    --card-hover: #1d212c;
    --border: #262b36;
    --border-hi: #4f6ef7;
    --text: #eef1f6;
    --dim: #8c95a6;
    --accent: #4f6ef7;
    --ok: #22c55e;
    --warn: #f59e0b;
    --bad: #ef4444;
    --codex: #10b981;
    --agy: #3b82f6;
    --claude: #f97316;
    --radius: 10px;
    --font: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", system-ui, sans-serif;
    --mono: ui-monospace, "JetBrains Mono", Menlo, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%; background: var(--bg); color: var(--text);
    font-family: var(--font); font-size: 13px; overflow: hidden;
  }
  button, input, select {
    font-family: inherit; font-size: 12px; color: var(--text);
  }
  button {
    background: var(--card); border: 1px solid var(--border); border-radius: 7px;
    padding: 5px 10px; cursor: pointer; transition: border-color .12s, background .12s;
  }
  button:hover { background: var(--card-hover); border-color: #3a4152; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  button.primary:hover { filter: brightness(1.08); }
  button.danger { border-color: #4a2025; color: #fca5a5; }
  button.danger:hover { background: #2d1417; border-color: var(--bad); }
  button.active { background: #222940; border-color: var(--accent); color: #fff; }
  button.icon-btn { padding: 4px 7px; line-height: 1; }
  input, select {
    background: #0e1015; border: 1px solid var(--border); border-radius: 7px;
    padding: 6px 8px; outline: none; width: 100%;
  }
  input:focus, select:focus { border-color: var(--accent); }

  .app { display: flex; flex-direction: column; height: 100%; }

  /* Top bar */
  .topbar {
    height: 48px; padding: 0 14px; background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex; align-items: center; gap: 10px; flex-shrink: 0;
  }
  .brand { font-weight: 700; letter-spacing: -.01em; font-size: 14px; white-space: nowrap; }
  .sep { width: 1px; height: 22px; background: var(--border); flex-shrink: 0; }
  .presets { display: flex; align-items: center; gap: 6px; overflow-x: auto; max-width: 42vw; }
  .preset-pill { display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }
  .preset-pill .x { opacity: .6; font-size: 11px; padding: 0 2px; }
  .preset-pill .x:hover { opacity: 1; color: var(--bad); }
  .spacer { flex: 1; }
  .acct-strip { display: flex; align-items: center; gap: 6px; position: relative; }
  .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
  .dot.ok { background: var(--ok); }
  .dot.off { background: #64748b; }
  .dot.codex { background: var(--codex); }
  .dot.agy { background: var(--agy); }
  .dot.claude { background: var(--claude); }
  .save-btn.dirty { box-shadow: 0 0 0 2px rgba(79,110,247,.35); }
  .help-q {
    width: 24px; height: 24px; border-radius: 50%; padding: 0;
    display: inline-flex; align-items: center; justify-content: center;
    color: var(--dim); font-weight: 700;
  }

  /* Main split */
  .main { flex: 1; display: flex; min-height: 0; position: relative; }

  /* Canvas */
  .canvas-wrap {
    flex: 1; position: relative; overflow: auto;
    background-image: radial-gradient(#1f2430 1px, transparent 1px);
    background-size: 20px 20px;
    padding: 28px 24px 64px;
  }
  .flow-stage-host {
    position: relative; width: max-content; min-width: 100%;
    display: flex; flex-direction: column; align-items: center;
  }
  svg.edges {
    position: absolute; top: 0; left: 0; width: 100%; height: 100%;
    pointer-events: none; overflow: visible; z-index: 1;
  }
  .flow {
    position: relative; z-index: 2;
    display: flex; flex-direction: column; align-items: center; gap: 0;
  }
  .term-node {
    padding: 6px 16px; border-radius: 999px; background: var(--panel);
    border: 1px solid var(--border); font-weight: 600; font-size: 12px;
    color: var(--dim); letter-spacing: .04em; text-transform: uppercase;
  }
  .insert-gap {
    height: 44px; display: flex; align-items: center; justify-content: center;
  }
  .insert-btn {
    width: 24px; height: 24px; border-radius: 50%; padding: 0;
    display: inline-flex; align-items: center; justify-content: center;
    background: var(--panel); border: 1px solid var(--border); color: var(--dim);
    font-size: 14px; line-height: 1; opacity: .75;
  }
  .insert-btn:hover { opacity: 1; border-color: var(--accent); color: #fff; background: #1d2440; }

  .stage-group {
    display: flex; flex-direction: column; align-items: center; gap: 10px;
    padding: 10px 14px; border-radius: 14px;
  }
  .stage-group.parallel {
    border: 1px dashed #2f384b; background: rgba(19,21,27,.62);
  }
  .group-head {
    display: flex; align-items: center; gap: 8px; width: 100%; justify-content: space-between;
  }
  .group-title { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; color: var(--dim); }
  .branch-row { display: flex; align-items: stretch; justify-content: center; gap: 18px; flex-wrap: nowrap; }

  .node-card {
    width: 268px; background: var(--card); border: 1px solid var(--border);
    border-radius: var(--radius); padding: 11px 12px; cursor: pointer;
    display: flex; flex-direction: column; gap: 8px;
    box-shadow: 0 6px 20px rgba(0,0,0,.32);
    transition: border-color .12s, transform .12s, background .12s;
  }
  .node-card:hover { background: var(--card-hover); border-color: #3c465c; }
  .node-card.selected { border-color: var(--border-hi); box-shadow: 0 0 0 2px rgba(79,110,247,.32); }
  .node-top { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .node-title-wrap { display: flex; align-items: center; gap: 7px; min-width: 0; }
  .node-name { font-weight: 600; font-size: 13px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .badge {
    font-size: 10px; font-weight: 700; letter-spacing: .05em; text-transform: uppercase;
    padding: 2px 6px; border-radius: 5px; background: #1e2330; color: var(--dim);
    flex-shrink: 0;
  }
  .badge.plan { background: #16263a; color: #7dd3fc; }
  .badge.exec { background: #182b24; color: #6ee7b7; }
  .badge.review { background: #331f16; color: #fdba74; }
  .badge.gate { background: #261b3d; color: #c4b5fd; }
  .node-meta { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  .pill {
    font-family: var(--mono); font-size: 11px; padding: 2px 6px; border-radius: 5px;
    background: #0e1016; border: 1px solid var(--border); color: #cfd6e4;
  }
  .pill.fb { color: var(--dim); }
  .node-actions {
    display: flex; align-items: center; justify-content: space-between; gap: 4px;
    padding-top: 4px; border-top: 1px solid #1f2430;
  }
  .node-actions .grp { display: flex; gap: 4px; }
  .mini-btn { padding: 3px 6px; font-size: 11px; color: var(--dim); }
  .mini-btn:hover { color: var(--text); }

  /* Right Inspector */
  .inspector {
    width: 312px; background: var(--panel); border-left: 1px solid var(--border);
    padding: 14px; overflow-y: auto; flex-shrink: 0;
    display: flex; flex-direction: column; gap: 12px;
  }
  .inspector.hidden { display: none; }
  .insp-head { display: flex; align-items: center; justify-content: space-between; }
  .insp-title { font-weight: 700; font-size: 13px; }
  .field { display: flex; flex-direction: column; gap: 5px; }
  .label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .05em; color: var(--dim); }
  .seg { display: flex; gap: 4px; flex-wrap: wrap; }
  .seg button { flex: 1; min-width: 52px; padding: 5px 6px; text-align: center; }
  .chips { display: flex; gap: 4px; flex-wrap: wrap; }
  .chips button { font-family: var(--mono); font-size: 11px; padding: 3px 7px; }
  .fb-list { display: flex; flex-direction: column; gap: 6px; }
  .fb-row { display: grid; grid-template-columns: 76px 1fr 66px 26px; gap: 4px; align-items: center; }
  .fb-row select, .fb-row input { padding: 4px 5px; font-size: 11px; }

  /* Popover / Modal */
  .popover {
    position: absolute; top: 44px; right: 14px; width: 340px;
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 12px; box-shadow: 0 14px 36px rgba(0,0,0,.55); z-index: 30;
    display: none; flex-direction: column; gap: 8px;
  }
  .popover.open { display: flex; }
  .acct-row {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 6px 8px; background: var(--card); border: 1px solid var(--border); border-radius: 7px;
  }
  .acct-id { font-family: var(--mono); font-size: 11px; display: flex; align-items: center; gap: 6px; }
  .modal-bg {
    position: fixed; inset: 0; background: rgba(0,0,0,.62); z-index: 40;
    display: none; align-items: center; justify-content: center;
  }
  .modal-bg.open { display: flex; }
  .modal {
    width: 380px; max-width: 92vw; background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px; display: flex; flex-direction: column; gap: 12px;
  }
  .modal-foot { display: flex; justify-content: flex-end; gap: 8px; }
  .single-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
    gap: 14px; width: 100%; max-width: 960px; margin: 0 auto;
  }
  .toast {
    position: fixed; bottom: 16px; left: 50%; transform: translateX(-50%);
    background: #1a2133; border: 1px solid var(--accent); color: #fff;
    padding: 7px 14px; border-radius: 8px; font-size: 12px; font-weight: 600;
    opacity: 0; pointer-events: none; transition: opacity .18s; z-index: 50;
  }
  .toast.show { opacity: 1; }
</style>
</head>
<body>
<div class="app">
  <div class="topbar">
    <div class="brand">JAVY Agent Tree</div>
    <div class="sep"></div>
    <div class="presets" id="presetsBar"></div>
    <button id="addPresetBtn" title="New pipeline preset">+ Tree</button>
    <button id="viewModeBtn" title="Toggle Pipelines / Single Models">Single Models</button>
    <div class="spacer"></div>
    <button id="acctBtn" title="CLI account slots">Accounts</button>
    <button id="keyBtn" title="API Key">Key</button>
    <button id="saveBtn" class="primary save-btn" title="Save &amp; hot-reload config.yaml">Save</button>
    <button class="help-q" title="Click node to edit · + Branch splits stage into parallel workers · Save hot-reloads Hermes immediately">?</button>
  </div>

  <div class="popover" id="acctPopover"></div>

  <div class="main">
    <div class="canvas-wrap" id="canvasWrap">
      <div class="flow-stage-host" id="flowHost">
        <svg class="edges" id="edgesSvg"></svg>
        <div class="flow" id="flowRoot"></div>
      </div>
    </div>

    <div class="inspector hidden" id="inspector"></div>
  </div>
</div>

<div class="modal-bg" id="keyModal">
  <div class="modal">
    <div class="insp-title">API Key</div>
    <input type="password" id="keyInput" placeholder="HARNESS_TREE_API_KEY" />
    <div class="modal-foot">
      <button id="keyCancelBtn">Cancel</button>
      <button id="keySaveBtn" class="primary">Connect</button>
    </div>
  </div>
</div>

<div class="modal-bg" id="presetModal">
  <div class="modal">
    <div class="insp-title">New Tree</div>
    <input type="text" id="presetNameInput" placeholder="fast-tree" />
    <div class="modal-foot">
      <button id="presetCancelBtn">Cancel</button>
      <button id="presetCreateBtn" class="primary">Create</button>
    </div>
  </div>
</div>

<div class="toast" id="toast"></div>

<script>
(() => {
  const MODEL_PRESETS = {
    codex: ["gpt-6.3-astra"],
    agy: ["gemini-4-carbon-medium", "gemini-4-neon-xhigh", "gemini-4-carbon-high", "gemini-pro-orchestrator"],
    claude: ["opus", "sonnet"],
  };
  const PROVIDERS = ["codex", "agy", "claude"];
  const EFFORTS = ["low", "medium", "high", "xhigh", "max"];
  const MODES = ["gate", "plan", "exec", "review"];

  let state = {
    pipelines: {},
    single_models: {},
    accounts: [],
    activePipeline: "",
    viewMode: "pipelines", // "pipelines" | "single"
    selected: null, // { type: "stage", stageIdx, branchIdx } | { type: "single", modelId }
    dirty: false,
  };

  function ingestHashKey() {
    const h = window.location.hash || "";
    const m = h.match(/(?:^|[#&])key=([^&]+)/);
    if (m && m[1]) {
      localStorage.setItem("ht_api_key", decodeURIComponent(m[1]));
      history.replaceState(null, "", window.location.pathname + window.location.search);
    }
  }

  function getApiKey() {
    return localStorage.getItem("ht_api_key") || "";
  }

  function authHeaders() {
    const h = { "Content-Type": "application/json", "Accept": "application/json" };
    const k = getApiKey();
    if (k) h["Authorization"] = "Bearer " + k;
    return h;
  }

  let toastTimer = null;
  function toast(msg) {
    const el = document.getElementById("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), 2200);
  }

  function markDirty(v = true) {
    state.dirty = v;
    const btn = document.getElementById("saveBtn");
    btn.classList.toggle("dirty", v);
    btn.textContent = v ? "Save *" : "Save";
  }

  async function api(path, method = "GET", body = null) {
    const opts = { method, headers: authHeaders() };
    if (body !== null) opts.body = JSON.stringify(body);
    const res = await fetch(path, opts);
    if (res.status === 401) {
      openKeyModal();
      throw new Error("Unauthorized");
    }
    const data = await res.json();
    if (!res.ok) throw new Error((data.error && data.error.message) || ("HTTP " + res.status));
    return data;
  }

  async function loadTree() {
    try {
      const data = await api("/v1/tree");
      state.pipelines = data.pipelines || {};
      state.single_models = data.single_models || {};
      state.accounts = data.accounts || [];
      const names = Object.keys(state.pipelines);
      if (!state.activePipeline || !state.pipelines[state.activePipeline]) {
        state.activePipeline = names[0] || "harness-tree";
      }
      markDirty(false);
      render();
    } catch (e) {
      if (e.message !== "Unauthorized") toast(e.message);
    }
  }

  async function saveTree() {
    try {
      const data = await api("/v1/tree", "POST", {
        pipelines: state.pipelines,
        single_models: state.single_models,
      });
      state.pipelines = data.pipelines || state.pipelines;
      state.single_models = data.single_models || state.single_models;
      markDirty(false);
      toast("✓ Saved");
      render();
    } catch (e) {
      toast("Save failed: " + e.message);
    }
  }

  function makeStage(role = "exec") {
    if (role === "plan") {
      return { name: "Planner", provider: "codex", model: "gpt-6.3-astra", effort: "xhigh", mode: "plan", sandbox: "read-only", fallback_providers: [{ provider: "agy", model: "gemini-pro-orchestrator", effort: "high" }] };
    }
    if (role === "review") {
      return { name: "Reviewer", provider: "claude", model: "opus", effort: "max", mode: "review", sandbox: "workspace-write", fallback_providers: [{ provider: "agy", model: "gemini-pro-orchestrator", effort: "high" }] };
    }
    return { name: "Executor", provider: "agy", model: "gemini-4-neon-xhigh", effort: "xhigh", mode: "exec", sandbox: "workspace-write", fallback_providers: [] };
  }

  function getSelectedObj() {
    if (!state.selected) return null;
    if (state.selected.type === "single") {
      return state.single_models[state.selected.modelId] || null;
    }
    const list = state.pipelines[state.activePipeline] || [];
    const st = list[state.selected.stageIdx];
    if (!st) return null;
    if (state.selected.branchIdx !== null && state.selected.branchIdx !== undefined) {
      return (st.branches || [])[state.selected.branchIdx] || null;
    }
    return st;
  }

  function renderPresets() {
    const bar = document.getElementById("presetsBar");
    bar.innerHTML = "";
    const names = Object.keys(state.pipelines);
    names.forEach((name) => {
      const btn = document.createElement("button");
      btn.className = "preset-pill" + (state.viewMode === "pipelines" && state.activePipeline === name ? " active" : "");
      const lbl = document.createElement("span");
      lbl.textContent = name;
      btn.appendChild(lbl);
      btn.onclick = () => {
        state.viewMode = "pipelines";
        state.activePipeline = name;
        state.selected = null;
        render();
      };
      if (names.length > 1) {
        const x = document.createElement("span");
        x.className = "x";
        x.textContent = "×";
        x.title = "Delete preset";
        x.onclick = (ev) => {
          ev.stopPropagation();
          delete state.pipelines[name];
          if (state.activePipeline === name) state.activePipeline = Object.keys(state.pipelines)[0] || "";
          state.selected = null;
          markDirty(true);
          render();
        };
        btn.appendChild(x);
      }
      bar.appendChild(btn);
    });
    const vmBtn = document.getElementById("viewModeBtn");
    vmBtn.classList.toggle("active", state.viewMode === "single");
  }

  function renderAccounts() {
    const pop = document.getElementById("acctPopover");
    // "selectable"/"status" come from the pool (login files checked, benches, rejected logins).
    const isReady = (a) => (a.selectable !== undefined ? !!a.selectable : !(a.benched_until > Date.now() / 1000));
    const readyCount = state.accounts.filter(isReady).length;
    document.getElementById("acctBtn").textContent = "Accounts (" + readyCount + "/" + state.accounts.length + ")";
    pop.innerHTML = "";
    const head = document.createElement("div");
    head.className = "insp-head";
    head.innerHTML = '<div class="insp-title">Accounts</div>';
    pop.appendChild(head);
    if (!state.accounts.length) {
      const empty = document.createElement("div");
      empty.className = "label";
      empty.textContent = "None";
      pop.appendChild(empty);
      return;
    }
    const now = Date.now() / 1000;
    state.accounts.forEach((acc) => {
      const benched = Number(acc.benched_until || 0) > now;
      const ready = isReady(acc);
      const row = document.createElement("div");
      row.className = "acct-row";
      const left = document.createElement("div");
      left.className = "acct-id";
      left.title = String(acc.status_detail || acc.status || "");
      const dot = document.createElement("span");
      dot.className = "dot " + (ready ? "ok" : "off");
      const name = document.createElement("span");
      name.textContent = acc.provider + " · " + acc.id + (acc.status && acc.status !== "ready" ? " (" + acc.status + ")" : "");
      left.appendChild(dot);
      left.appendChild(name);
      const right = document.createElement("div");
      right.style.display = "flex";
      right.style.gap = "4px";
      const sw = document.createElement("button");
      sw.className = "mini-btn";
      sw.textContent = "Primary";
      sw.onclick = async () => {
        await api("/v1/accounts/switch", "POST", { provider: acc.provider, slot_id: acc.id });
        toast("Primary: " + acc.id);
        loadTree();
      };
      const tg = document.createElement("button");
      tg.className = "mini-btn";
      tg.textContent = benched ? "Unbench" : "Bench";
      tg.onclick = async () => {
        if (benched) {
          await api("/v1/accounts/unbench", "POST", { provider: acc.provider, slot_id: acc.id });
        } else {
          await api("/v1/accounts/bench", "POST", { provider: acc.provider, slot_id: acc.id, cooldown_s: 3600, reason: "studio" });
        }
        loadTree();
      };
      right.appendChild(sw);
      right.appendChild(tg);
      row.appendChild(left);
      row.appendChild(right);
      pop.appendChild(row);
    });
  }

  function buildNodeCard(node, stageIdx, branchIdx, totalStages, isParallel) {
    const card = document.createElement("div");
    const isSel = state.selected && state.selected.type === "stage" &&
      state.selected.stageIdx === stageIdx && state.selected.branchIdx === branchIdx;
    card.className = "node-card" + (isSel ? " selected" : "");
    card.dataset.stage = String(stageIdx);
    if (branchIdx !== null) card.dataset.branch = String(branchIdx);
    card.onclick = () => {
      state.selected = { type: "stage", stageIdx, branchIdx };
      render();
    };

    const top = document.createElement("div");
    top.className = "node-top";
    const titleWrap = document.createElement("div");
    titleWrap.className = "node-title-wrap";
    const dot = document.createElement("span");
    dot.className = "dot " + (node.provider || "agy");
    const nm = document.createElement("div");
    nm.className = "node-name";
    nm.textContent = node.name || ("Stage " + (stageIdx + 1));
    titleWrap.appendChild(dot);
    titleWrap.appendChild(nm);

    const badge = document.createElement("span");
    badge.className = "badge " + (node.mode || "exec");
    badge.textContent = (node.mode || "exec").toUpperCase();
    top.appendChild(titleWrap);
    top.appendChild(badge);
    card.appendChild(top);

    const meta = document.createElement("div");
    meta.className = "node-meta";
    const p1 = document.createElement("span");
    p1.className = "pill";
    p1.textContent = node.provider + " · " + node.model;
    const p2 = document.createElement("span");
    p2.className = "pill";
    p2.textContent = node.effort || "high";
    meta.appendChild(p1);
    meta.appendChild(p2);
    const fbCount = (node.fallback_providers || []).length;
    if (fbCount > 0) {
      const p3 = document.createElement("span");
      p3.className = "pill fb";
      p3.textContent = "+" + fbCount + " fb";
      meta.appendChild(p3);
    }
    card.appendChild(meta);

    const acts = document.createElement("div");
    acts.className = "node-actions";
    const leftG = document.createElement("div");
    leftG.className = "grp";

    if (!isParallel) {
      const splitBtn = document.createElement("button");
      splitBtn.className = "mini-btn";
      splitBtn.textContent = "+ Branch";
      splitBtn.title = "Split into parallel fan-out branches";
      splitBtn.onclick = (ev) => {
        ev.stopPropagation();
        const st = state.pipelines[state.activePipeline][stageIdx];
        const first = { ...st };
        delete first.branches;
        const second = { ...makeStage(st.mode || "exec"), name: (st.name || "Branch") + " 2" };
        st.branches = [first, second];
        state.selected = { type: "stage", stageIdx, branchIdx: 1 };
        markDirty(true);
        render();
      };
      leftG.appendChild(splitBtn);
    }

    const rightG = document.createElement("div");
    rightG.className = "grp";
    if (!isParallel) {
      if (stageIdx > 0) {
        const up = document.createElement("button");
        up.className = "mini-btn";
        up.textContent = "↑";
        up.title = "Move up";
        up.onclick = (ev) => {
          ev.stopPropagation();
          const arr = state.pipelines[state.activePipeline];
          [arr[stageIdx - 1], arr[stageIdx]] = [arr[stageIdx], arr[stageIdx - 1]];
          state.selected = { type: "stage", stageIdx: stageIdx - 1, branchIdx: null };
          markDirty(true);
          render();
        };
        rightG.appendChild(up);
      }
      if (stageIdx < totalStages - 1) {
        const dn = document.createElement("button");
        dn.className = "mini-btn";
        dn.textContent = "↓";
        dn.title = "Move down";
        dn.onclick = (ev) => {
          ev.stopPropagation();
          const arr = state.pipelines[state.activePipeline];
          [arr[stageIdx + 1], arr[stageIdx]] = [arr[stageIdx], arr[stageIdx + 1]];
          state.selected = { type: "stage", stageIdx: stageIdx + 1, branchIdx: null };
          markDirty(true);
          render();
        };
        rightG.appendChild(dn);
      }
    }

    const del = document.createElement("button");
    del.className = "mini-btn";
    del.textContent = "×";
    del.title = "Delete";
    del.onclick = (ev) => {
      ev.stopPropagation();
      const arr = state.pipelines[state.activePipeline];
      if (isParallel) {
        const st = arr[stageIdx];
        st.branches.splice(branchIdx, 1);
        if (st.branches.length === 1) {
          const solo = st.branches[0];
          arr[stageIdx] = solo;
        }
      } else if (arr.length > 1) {
        arr.splice(stageIdx, 1);
      }
      state.selected = null;
      markDirty(true);
      render();
    };
    rightG.appendChild(del);

    acts.appendChild(leftG);
    acts.appendChild(rightG);
    card.appendChild(acts);
    return card;
  }

  function makeInsertGap(insertAt) {
    const gap = document.createElement("div");
    gap.className = "insert-gap";
    const btn = document.createElement("button");
    btn.className = "insert-btn";
    btn.textContent = "+";
    btn.title = "Insert stage";
    btn.onclick = () => {
      const arr = state.pipelines[state.activePipeline];
      const role = insertAt === 0 ? "plan" : (insertAt === arr.length ? "review" : "exec");
      arr.splice(insertAt, 0, makeStage(role));
      state.selected = { type: "stage", stageIdx: insertAt, branchIdx: null };
      markDirty(true);
      render();
    };
    gap.appendChild(btn);
    return gap;
  }

  function renderFlow() {
    const root = document.getElementById("flowRoot");
    const svg = document.getElementById("edgesSvg");
    root.innerHTML = "";
    svg.innerHTML = "";

    if (state.viewMode === "single") {
      const grid = document.createElement("div");
      grid.className = "single-grid";
      Object.entries(state.single_models).forEach(([modelId, st]) => {
        const card = document.createElement("div");
        const isSel = state.selected && state.selected.type === "single" && state.selected.modelId === modelId;
        card.className = "node-card" + (isSel ? " selected" : "");
        card.style.width = "100%";
        card.onclick = () => {
          state.selected = { type: "single", modelId };
          render();
        };
        card.innerHTML =
          '<div class="node-top"><div class="node-title-wrap"><span class="dot ' + (st.provider || "agy") + '"></span><div class="node-name">' + modelId + '</div></div><span class="badge ' + (st.mode || "exec") + '">' + (st.mode || "exec").toUpperCase() + '</span></div>' +
          '<div class="node-meta"><span class="pill">' + st.provider + " · " + st.model + '</span><span class="pill">' + (st.effort || "high") + '</span></div>';
        grid.appendChild(card);
      });
      root.appendChild(grid);
      return;
    }

    const stages = state.pipelines[state.activePipeline] || [];
    const startNode = document.createElement("div");
    startNode.className = "term-node";
    startNode.id = "termStart";
    startNode.textContent = "Prompt";
    root.appendChild(startNode);
    root.appendChild(makeInsertGap(0));

    stages.forEach((st, idx) => {
      const isParallel = Array.isArray(st.branches) && st.branches.length > 1;
      const group = document.createElement("div");
      group.className = "stage-group" + (isParallel ? " parallel" : "");
      group.dataset.stageRow = String(idx);

      if (isParallel) {
        const head = document.createElement("div");
        head.className = "group-head";
        const gt = document.createElement("span");
        gt.className = "group-title";
        gt.textContent = (idx + 1) + " · " + (st.name || "Parallel") + " (" + st.branches.length + ")";
        const gActs = document.createElement("div");
        gActs.style.display = "flex";
        gActs.style.gap = "4px";
        const addB = document.createElement("button");
        addB.className = "mini-btn";
        addB.textContent = "+ Branch";
        addB.onclick = () => {
          st.branches.push({ ...makeStage(st.mode || "exec"), name: (st.name || "Branch") + " " + (st.branches.length + 1) });
          state.selected = { type: "stage", stageIdx: idx, branchIdx: st.branches.length - 1 };
          markDirty(true);
          render();
        };
        gActs.appendChild(addB);
        if (idx > 0) {
          const up = document.createElement("button");
          up.className = "mini-btn"; up.textContent = "↑";
          up.onclick = () => { [stages[idx - 1], stages[idx]] = [stages[idx], stages[idx - 1]]; markDirty(true); render(); };
          gActs.appendChild(up);
        }
        if (idx < stages.length - 1) {
          const dn = document.createElement("button");
          dn.className = "mini-btn"; dn.textContent = "↓";
          dn.onclick = () => { [stages[idx + 1], stages[idx]] = [stages[idx], stages[idx + 1]]; markDirty(true); render(); };
          gActs.appendChild(dn);
        }
        head.appendChild(gt);
        head.appendChild(gActs);
        group.appendChild(head);

        const row = document.createElement("div");
        row.className = "branch-row";
        st.branches.forEach((b, bIdx) => {
          row.appendChild(buildNodeCard(b, idx, bIdx, stages.length, true));
        });
        group.appendChild(row);
      } else {
        group.appendChild(buildNodeCard(st, idx, null, stages.length, false));
      }

      root.appendChild(group);
      root.appendChild(makeInsertGap(idx + 1));
    });

    const endNode = document.createElement("div");
    endNode.className = "term-node";
    endNode.id = "termEnd";
    endNode.textContent = "Output";
    root.appendChild(endNode);

    requestAnimationFrame(drawEdges);
  }

  function drawEdges() {
    if (state.viewMode !== "pipelines") return;
    const host = document.getElementById("flowHost");
    const svg = document.getElementById("edgesSvg");
    svg.innerHTML = "";
    const hostRect = host.getBoundingClientRect();
    svg.setAttribute("width", String(host.scrollWidth));
    svg.setAttribute("height", String(host.scrollHeight));

    const layers = [];
    const startEl = document.getElementById("termStart");
    if (startEl) layers.push([startEl]);
    const rows = document.querySelectorAll("[data-stage-row]");
    rows.forEach((r) => {
      const cards = Array.from(r.querySelectorAll(".node-card"));
      if (cards.length) layers.push(cards);
    });
    const endEl = document.getElementById("termEnd");
    if (endEl) layers.push([endEl]);

    for (let i = 0; i < layers.length - 1; i++) {
      const froms = layers[i];
      const tos = layers[i + 1];
      froms.forEach((f) => {
        const fr = f.getBoundingClientRect();
        const x1 = fr.left - hostRect.left + fr.width / 2;
        const y1 = fr.bottom - hostRect.top;
        tos.forEach((t) => {
          const tr = t.getBoundingClientRect();
          const x2 = tr.left - hostRect.left + tr.width / 2;
          const y2 = tr.top - hostRect.top;
          const midY = (y1 + y2) / 2;
          const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
          path.setAttribute("d", `M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}`);
          path.setAttribute("fill", "none");
          path.setAttribute("stroke", "#39445b");
          path.setAttribute("stroke-width", "1.75");
          svg.appendChild(path);
        });
      });
    }
  }

  function renderInspector() {
    const el = document.getElementById("inspector");
    const obj = getSelectedObj();
    if (!obj) {
      el.classList.add("hidden");
      el.innerHTML = "";
      return;
    }
    el.classList.remove("hidden");
    el.innerHTML = "";

    const head = document.createElement("div");
    head.className = "insp-head";
    const title = document.createElement("div");
    title.className = "insp-title";
    title.textContent = state.selected.type === "single" ? state.selected.modelId : "Node";
    const close = document.createElement("button");
    close.className = "icon-btn";
    close.textContent = "×";
    close.onclick = () => { state.selected = null; render(); };
    head.appendChild(title);
    head.appendChild(close);
    el.appendChild(head);

    // Name
    const nameField = document.createElement("div");
    nameField.className = "field";
    nameField.innerHTML = '<div class="label">Name</div>';
    const nameIn = document.createElement("input");
    nameIn.value = obj.name || "";
    nameIn.oninput = () => { obj.name = nameIn.value; markDirty(true); renderFlow(); };
    nameField.appendChild(nameIn);
    el.appendChild(nameField);

    // Provider
    const provField = document.createElement("div");
    provField.className = "field";
    provField.innerHTML = '<div class="label">Provider</div>';
    const provSeg = document.createElement("div");
    provSeg.className = "seg";
    PROVIDERS.forEach((p) => {
      const b = document.createElement("button");
      b.className = obj.provider === p ? "active" : "";
      b.textContent = p;
      b.onclick = () => {
        obj.provider = p;
        const presets = MODEL_PRESETS[p] || [];
        if (presets.length && !presets.includes(obj.model)) obj.model = presets[0];
        markDirty(true);
        render();
      };
      provSeg.appendChild(b);
    });
    provField.appendChild(provSeg);
    el.appendChild(provField);

    // Model
    const modField = document.createElement("div");
    modField.className = "field";
    modField.innerHTML = '<div class="label">Model</div>';
    const chips = document.createElement("div");
    chips.className = "chips";
    (MODEL_PRESETS[obj.provider] || []).forEach((m) => {
      const b = document.createElement("button");
      b.className = obj.model === m ? "active" : "";
      b.textContent = m;
      b.onclick = () => { obj.model = m; markDirty(true); render(); };
      chips.appendChild(b);
    });
    const modIn = document.createElement("input");
    modIn.value = obj.model || "";
    modIn.oninput = () => { obj.model = modIn.value.trim(); markDirty(true); renderFlow(); };
    modField.appendChild(chips);
    modField.appendChild(modIn);
    el.appendChild(modField);

    // Effort
    const effField = document.createElement("div");
    effField.className = "field";
    effField.innerHTML = '<div class="label">Effort</div>';
    const effSeg = document.createElement("div");
    effSeg.className = "seg";
    EFFORTS.forEach((ef) => {
      const b = document.createElement("button");
      b.className = (obj.effort || "high") === ef ? "active" : "";
      b.textContent = ef;
      b.onclick = () => { obj.effort = ef; markDirty(true); render(); };
      effSeg.appendChild(b);
    });
    effField.appendChild(effSeg);
    el.appendChild(effField);

    // Role
    const roleField = document.createElement("div");
    roleField.className = "field";
    roleField.innerHTML = '<div class="label">Role</div>';
    const roleSeg = document.createElement("div");
    roleSeg.className = "seg";
    MODES.forEach((m) => {
      const b = document.createElement("button");
      b.className = (obj.mode || "exec") === m ? "active" : "";
      b.textContent = m;
      b.onclick = () => {
        obj.mode = m;
        obj.sandbox = (m === "plan" || m === "gate") ? "read-only" : "workspace-write";
        markDirty(true);
        render();
      };
      roleSeg.appendChild(b);
    });
    roleField.appendChild(roleSeg);
    el.appendChild(roleField);

    // Sandbox
    const sbField = document.createElement("div");
    sbField.className = "field";
    sbField.innerHTML = '<div class="label">Sandbox</div>';
    const sbSeg = document.createElement("div");
    sbSeg.className = "seg";
    ["read-only", "workspace-write"].forEach((sb) => {
      const b = document.createElement("button");
      b.className = (obj.sandbox || "workspace-write") === sb ? "active" : "";
      b.textContent = sb;
      b.onclick = () => { obj.sandbox = sb; markDirty(true); render(); };
      sbSeg.appendChild(b);
    });
    sbField.appendChild(sbSeg);
    el.appendChild(sbField);

    // Fallbacks
    if (!Array.isArray(obj.fallback_providers)) obj.fallback_providers = [];
    const fbField = document.createElement("div");
    fbField.className = "field";
    const fbHead = document.createElement("div");
    fbHead.className = "insp-head";
    fbHead.innerHTML = '<div class="label">Fallbacks</div>';
    const addFb = document.createElement("button");
    addFb.className = "mini-btn";
    addFb.textContent = "+ Fallback";
    addFb.onclick = () => {
      obj.fallback_providers.push({ provider: "agy", model: "gemini-pro-orchestrator", effort: "high" });
      markDirty(true);
      render();
    };
    fbHead.appendChild(addFb);
    fbField.appendChild(fbHead);

    const fbList = document.createElement("div");
    fbList.className = "fb-list";
    obj.fallback_providers.forEach((fb, fIdx) => {
      const row = document.createElement("div");
      row.className = "fb-row";
      const ps = document.createElement("select");
      PROVIDERS.forEach((p) => {
        const o = document.createElement("option");
        o.value = p; o.textContent = p; o.selected = fb.provider === p;
        ps.appendChild(o);
      });
      ps.onchange = () => {
        fb.provider = ps.value;
        fb.model = (MODEL_PRESETS[ps.value] || [""])[0];
        markDirty(true);
        render();
      };
      const mi = document.createElement("input");
      mi.value = fb.model || "";
      mi.oninput = () => { fb.model = mi.value.trim(); markDirty(true); renderFlow(); };
      const es = document.createElement("select");
      EFFORTS.forEach((ef) => {
        const o = document.createElement("option");
        o.value = ef; o.textContent = ef; o.selected = (fb.effort || "high") === ef;
        es.appendChild(o);
      });
      es.onchange = () => { fb.effort = es.value; markDirty(true); };
      const rm = document.createElement("button");
      rm.className = "icon-btn";
      rm.textContent = "×";
      rm.onclick = () => { obj.fallback_providers.splice(fIdx, 1); markDirty(true); render(); };
      row.appendChild(ps); row.appendChild(mi); row.appendChild(es); row.appendChild(rm);
      fbList.appendChild(row);
    });
    fbField.appendChild(fbList);
    el.appendChild(fbField);
  }

  function render() {
    renderPresets();
    renderAccounts();
    renderFlow();
    renderInspector();
  }

  function openKeyModal() {
    document.getElementById("keyInput").value = getApiKey();
    document.getElementById("keyModal").classList.add("open");
    document.getElementById("keyInput").focus();
  }

  document.getElementById("keyBtn").onclick = openKeyModal;
  document.getElementById("keyCancelBtn").onclick = () => document.getElementById("keyModal").classList.remove("open");
  document.getElementById("keySaveBtn").onclick = () => {
    localStorage.setItem("ht_api_key", document.getElementById("keyInput").value.trim());
    document.getElementById("keyModal").classList.remove("open");
    loadTree();
  };

  document.getElementById("addPresetBtn").onclick = () => {
    document.getElementById("presetNameInput").value = "";
    document.getElementById("presetModal").classList.add("open");
    document.getElementById("presetNameInput").focus();
  };
  document.getElementById("presetCancelBtn").onclick = () => document.getElementById("presetModal").classList.remove("open");
  document.getElementById("presetCreateBtn").onclick = () => {
    const raw = document.getElementById("presetNameInput").value.trim().replace(/[^a-zA-Z0-9._-]+/g, "-");
    if (!raw) return;
    if (!state.pipelines[raw]) {
      state.pipelines[raw] = [makeStage("plan"), makeStage("exec"), makeStage("review")];
    }
    state.activePipeline = raw;
    state.viewMode = "pipelines";
    state.selected = null;
    document.getElementById("presetModal").classList.remove("open");
    markDirty(true);
    render();
  };

  document.getElementById("viewModeBtn").onclick = () => {
    state.viewMode = state.viewMode === "pipelines" ? "single" : "pipelines";
    state.selected = null;
    render();
  };

  document.getElementById("acctBtn").onclick = (ev) => {
    ev.stopPropagation();
    document.getElementById("acctPopover").classList.toggle("open");
  };
  document.addEventListener("click", (ev) => {
    const pop = document.getElementById("acctPopover");
    if (pop.classList.contains("open") && !pop.contains(ev.target)) pop.classList.remove("open");
  });

  document.getElementById("saveBtn").onclick = saveTree;
  window.addEventListener("resize", () => requestAnimationFrame(drawEdges));

  ingestHashKey();
  loadTree();
})();
</script>
</body>
</html>
"""


def render_studio_html() -> bytes:
    """Return UTF-8 HTML bytes for the visual Flowchart Agent Tree Studio."""
    return STUDIO_HTML.encode("utf-8")
