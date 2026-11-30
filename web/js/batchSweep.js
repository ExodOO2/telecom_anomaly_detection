/**
 * Sub-Dashboard 04: BATCH SWEEP — Unbiased Random Unseen Holdout Test Audit
 *   Step 1: DRAW RANDOM TEST BATCH (samples 8 / 16 / 24 / 32 real windows from all 5 unseen
 *           holdout test towers with optional +-2% sensor jitter; Ground Truth stays LOCKED)
 *   Step 2: RUN PREDICTION (executes live POST /predict/batch, unmasks true Ground Truth,
 *           stamps TP / TN / FP / FN per row, and computes live Batch Accuracy / Recall / Precision)
 */

import { postBatchPredict } from "./api.js";
import { computeGasfAll, renderGasfCanvas } from "./gasf.js";

let appCtx = null;
let pool = [];
let activeBatch = [];
let batchSize = 16;
let drawMode = "natural";   // 'natural' | 'balanced' | 'peak'
let jitterMode = "exact";   // 'exact' | 'jitter2'
let batchThreshold = 0.50;
let isScored = false;
let lastBatchPayload = null;
let lastBatchResponse = null;

function shuffleCopy(arr) {
  const a = arr.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function applyOptionalJitter(window16) {
  if (jitterMode !== "jitter2") {
    return window16.map((s) => ({ ...s }));
  }
  return window16.map((s) => {
    const j1 = 1 + (Math.random() * 2 - 1) * 0.02;
    const j2 = 1 + (Math.random() * 2 - 1) * 0.02;
    const j3 = 1 + (Math.random() * 2 - 1) * 0.01;
    return {
      time: s.time,
      PRBUsageDL: Math.max(0.01, Math.min(100, Number((s.PRBUsageDL * j1).toFixed(3)))),
      meanThr_DL: Math.max(0.001, Number((s.meanThr_DL * j2).toFixed(3))),
      meanUE_DL: Math.max(0.1, Number((s.meanUE_DL * j3).toFixed(3))),
    };
  });
}

function drawRandomBatch(container) {
  if (pool.length === 0) return;

  let chosen = [];
  if (drawMode === "balanced") {
    const half = Math.floor(batchSize / 2);
    const anoms = shuffleCopy(pool.filter((w) => w.true_label === 1)).slice(0, half);
    const norms = shuffleCopy(pool.filter((w) => w.true_label === 0)).slice(0, batchSize - anoms.length);
    chosen = shuffleCopy([...anoms, ...norms]);
  } else if (drawMode === "peak") {
    // Sort by highest peak PRB and randomly sample from top 50% busiest windows
    const sorted = pool.slice().sort((a, b) => (b.peak_prb || 0) - (a.peak_prb || 0));
    const topHalf = sorted.slice(0, Math.max(batchSize, Math.floor(sorted.length * 0.5)));
    chosen = shuffleCopy(topHalf).slice(0, batchSize);
  } else {
    chosen = shuffleCopy(pool).slice(0, batchSize);
  }

  activeBatch = chosen.map((item, idx) => ({
    idx: idx + 1,
    cell_name: item.cell_name,
    time_range: `${item.start_time}–${item.end_time}`,
    true_label: item.true_label,
    peak_prb: item.peak_prb,
    window: applyOptionalJitter(item.window),
    result: null,
  }));

  isScored = false;
  lastBatchPayload = null;
  lastBatchResponse = null;

  // Reset KPI strip to clearly show Ground Truth is locked until ResNet-18 runs
  container.querySelector("#batch-kpi-acc").textContent = "--.-%";
  container.querySelector("#batch-kpi-acc-sub").textContent = `${activeBatch.length} FENÊTRES ALÉATOIRES · VÉRITÉ MASQUÉE`;
  container.querySelector("#batch-kpi-rec").textContent = "--.-%";
  container.querySelector("#batch-kpi-rec-sub").textContent = "EN ATTENTE DE PRÉDICTION";
  container.querySelector("#batch-kpi-prec").textContent = "--.-%";
  container.querySelector("#batch-kpi-prec-sub").textContent = "EN ATTENTE DE PRÉDICTION";
  container.querySelector("#batch-kpi-time").textContent = "-- ms";
  container.querySelector("#batch-kpi-time-sub").textContent =
    jitterMode === "jitter2" ? "BRUIT : ±2% CAPTEUR" : "BRUIT : 0% HOLDOUT EXACT";

  container.querySelector("#batch-status-msg").innerHTML =
    `<span class="text-amber">ÉTAPE 1 PRÊTE :</span> ${activeBatch.length} FENÊTRES TIRÉES DU POOL HOLDOUT (${pool.length}) · CLIQUEZ <span style="color:#ECEAE4">2. LANCER PRÉDICTION</span>`;

  const runBtn = container.querySelector("#batch-run-btn");
  runBtn.disabled = false;
  runBtn.classList.add("is-ready-pulse");

  renderTable(container);
}

export function mount(container, ctx) {
  appCtx = ctx;
  const presets = ctx.data?.eda?.holdout_presets || {};
  pool = presets.test_window_pool?.length ? presets.test_window_pool : (presets.batch_fleet || []);

  container.innerHTML = `
    <div class="stack">
      <!-- TWO-STEP WORKFLOW RAIL -->
      <div class="well">
        <div class="well-header gasf-toolbar">
          <div class="btn-row">
            <span class="step-pill mono">ÉTAPE 1</span>
            <select id="batch-mode-select" class="select-dark" aria-label="Stratégie d'échantillonnage">
              <option value="natural" selected>TIRAGE ALÉATOIRE NATUREL (${pool.length} FENÊTRES INÉDITES)</option>
              <option value="balanced">ÉQUILIBRÉ 50/50 (NORMAL + PANNE)</option>
              <option value="peak">HEURES DE POINTE (FORT TRAFIC)</option>
            </select>

            <select id="batch-size-select" class="select-dark" aria-label="Taille du batch">
              <option value="8">8 FENÊTRES</option>
              <option value="16" selected>16 FENÊTRES</option>
              <option value="24">24 FENÊTRES</option>
              <option value="32">32 FENÊTRES</option>
            </select>

            <div class="segmented" id="batch-jitter-seg" title="Bruit capteur simulé">
              <button type="button" data-j="exact" class="is-active">0% EXACT</button>
              <button type="button" data-j="jitter2">&plusmn;2% BRUIT</button>
            </div>

            <button type="button" class="btn-outline" id="batch-draw-btn">1. TIRER UN BATCH</button>
          </div>

          <div class="btn-row">
            <span class="step-pill mono">ÉTAPE 2</span>
            <div class="segmented" id="batch-thresh-seg">
              <button type="button" data-t="0.50" class="is-active">T=0.50 SÉCURITÉ</button>
              <button type="button" data-t="0.66">T=0.66 ÉQUILIBRÉ</button>
            </div>
            <button type="button" class="btn-solid" id="batch-run-btn">2. LANCER PRÉDICTION &rarr;</button>
            <button type="button" class="btn-outline btn-xs" id="batch-json-btn">JSON BRUT</button>
          </div>
        </div>
      </div>

      <!-- 4-CELL LIVE GROUND-TRUTH AUDIT STRIP -->
      <div class="kpi-strip">
        <div class="kpi-cell">
          <span class="micro-label">EXACTITUDE DU BATCH (ACCURACY)</span>
          <span class="kpi-num" id="batch-kpi-acc">--.-%</span>
          <span class="kpi-sub" id="batch-kpi-acc-sub">VÉRITÉ TERRAIN MASQUÉE</span>
        </div>
        <div class="kpi-cell">
          <span class="micro-label">RAPPEL ANOMALIES (DÉTECTÉES)</span>
          <span class="kpi-num text-green" id="batch-kpi-rec">--.-%</span>
          <span class="kpi-sub" id="batch-kpi-rec-sub">TP / PANNES RÉELLES</span>
        </div>
        <div class="kpi-cell">
          <span class="micro-label">PRÉCISION ANOMALIES</span>
          <span class="kpi-num text-blue" id="batch-kpi-prec">--.-%</span>
          <span class="kpi-sub" id="batch-kpi-prec-sub">TP / ALERTES · FAUSSES ALERTES</span>
        </div>
        <div class="kpi-cell">
          <span class="micro-label">TEMPS D'INFÉRENCE BATCH</span>
          <span class="kpi-num" id="batch-kpi-time">-- ms</span>
          <span class="kpi-sub" id="batch-kpi-time-sub">POST /predict/batch</span>
        </div>
      </div>

      <!-- MULTI-CELL HAIRLINE AUDIT LEDGER -->
      <section class="well">
        <div class="well-header">
          <span class="well-title">BATCH HOLDOUT INÉDIT — PRÉDICTION EN DIRECT VS VÉRITÉ TERRAIN</span>
          <span class="mono muted" id="batch-status-msg" style="font-size:10px;">PRÊT</span>
        </div>
        <div class="well-body no-pad">
          <div class="table-wrap" style="max-height: 460px; overflow-y: auto;">
            <table class="ledger">
              <thead>
                <tr>
                  <th>#</th>
                  <th>CELLULE INÉDITE</th>
                  <th>GASF 16&times;16</th>
                  <th>FENÊTRE HORAIRE</th>
                  <th class="num-col">PRB%</th>
                  <th class="num-col">THR (MBPS)</th>
                  <th class="num-col">UE</th>
                  <th>P(ANOMALIE)</th>
                  <th>VERDICT IA</th>
                  <th>VÉRITÉ RÉELLE</th>
                  <th>BILAN</th>
                  <th class="num-col">MS</th>
                  <th></th>
                </tr>
              </thead>
              <tbody id="batch-tbody"></tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  `;

  bindEvents(container);
  drawRandomBatch(container);
}

export function onShow() {
  // Preserve drawn / scored random batch state across tab switches
}

async function runSweep(container) {
  if (activeBatch.length === 0) return;

  const runBtn = container.querySelector("#batch-run-btn");
  const statusEl = container.querySelector("#batch-status-msg");
  runBtn.disabled = true;
  runBtn.classList.remove("is-ready-pulse");
  statusEl.innerHTML =
    `<span class="text-blue">ÉTAPE 2 EN COURS :</span> ÉVALUATION DE ${activeBatch.length} FENÊTRES INÉDITES VIA POST /predict/batch...`;

  try {
    const requests = activeBatch.map((item) => ({
      cell_name: item.cell_name,
      threshold: batchThreshold,
      window: item.window,
    }));
    lastBatchPayload = { requests };

    const { data, serverMs } = await postBatchPredict(requests);
    lastBatchResponse = data;
    isScored = true;

    appCtx.updateTopLatency(serverMs ?? data.total_batch_time_ms);

    let tp = 0, tn = 0, fp = 0, fn = 0;
    data.results.forEach((res, idx) => {
      const item = activeBatch[idx];
      if (!item) return;
      item.result = res;
      const pred = res.anomaly_label;
      const actual = item.true_label;
      if (actual === 1 && pred === 1) tp++;
      else if (actual === 0 && pred === 0) tn++;
      else if (actual === 0 && pred === 1) fp++;
      else if (actual === 1 && pred === 0) fn++;
    });

    const total = activeBatch.length;
    const correct = tp + tn;
    const acc = total > 0 ? (correct / total) * 100 : 0;
    const actualAnoms = tp + fn;
    const predAnoms = tp + fp;
    const recall = actualAnoms > 0 ? (tp / actualAnoms) * 100 : null;
    const precision = predAnoms > 0 ? (tp / predAnoms) * 100 : null;
    const avgMs = total > 0 ? data.total_batch_time_ms / total : 0;

    container.querySelector("#batch-kpi-acc").textContent = `${acc.toFixed(1)}%`;
    container.querySelector("#batch-kpi-acc-sub").textContent =
      `${correct}/${total} CORRECTS (TP:${tp} TN:${tn} FP:${fp} FN:${fn})`;

    container.querySelector("#batch-kpi-rec").textContent =
      recall !== null ? `${recall.toFixed(1)}%` : "N/A";
    container.querySelector("#batch-kpi-rec-sub").textContent =
      `${tp} / ${actualAnoms} PANNES DÉTECTÉES (${fn} MANQUÉES)`;

    container.querySelector("#batch-kpi-prec").textContent =
      precision !== null ? `${precision.toFixed(1)}%` : "N/A";
    container.querySelector("#batch-kpi-prec-sub").textContent =
      `${tp} / ${predAnoms} ALERTES VRAIES (${fp} FAUSSES ALERTES)`;

    container.querySelector("#batch-kpi-time").textContent = `${data.total_batch_time_ms.toFixed(1)} ms`;
    container.querySelector("#batch-kpi-time-sub").textContent =
      `${avgMs.toFixed(2)} ms/CELL · T=${batchThreshold.toFixed(2)} · ${jitterMode === "jitter2" ? "±2% BRUIT" : "EXACT"}`;

    statusEl.innerHTML =
      `<span class="text-green">AUDIT TERMINÉ :</span> ${correct}/${total} CONFORMES À LA VÉRITÉ TERRAIN · ` +
      `TP=${tp} TN=${tn} <span class="text-red">FP=${fp}</span> <span class="text-amber">FN=${fn}</span>`;

    renderTable(container);
  } catch (err) {
    statusEl.innerHTML = `<span class="text-red">ERREUR :</span> ${err.message}`;
  } finally {
    runBtn.disabled = false;
  }
}

function renderTable(container) {
  const tbody = container.querySelector("#batch-tbody");
  tbody.innerHTML = activeBatch.map((item, idx) => {
    const last = item.window[item.window.length - 1];
    const res = item.result;
    const pAnom = res
      ? (res.anomaly_label === 1 ? res.confidence : 1.0 - res.confidence)
      : null;
    const isAnom = res?.anomaly_label === 1;
    const gtAnom = item.true_label === 1;

    const probCell = pAnom !== null
      ? `
        <div class="prob-mini-wrap">
          <div class="prob-mini-rail">
            <div class="prob-mini-fill" style="width:${(pAnom * 100).toFixed(1)}%; background:${isAnom ? "#EF5B5B" : "#10B981"}"></div>
            <div class="prob-mini-tick" style="left:${(batchThreshold * 100).toFixed(1)}%"></div>
          </div>
          <span>${(pAnom * 100).toFixed(1)}%</span>
        </div>
      `
      : `<span class="awaiting-badge">NON ÉVALUÉ</span>`;

    const verdictCell = res
      ? `<td class="${isAnom ? "verdict-anomaly" : "verdict-normal"}">${isAnom ? "ANOMALIE" : "NORMAL"}</td>`
      : `<td class="muted">EN ATTENTE</td>`;

    const truthCell = isScored
      ? `<td class="${gtAnom ? "text-red" : "text-green"}">${gtAnom ? "PANNE (1)" : "NORMAL (0)"}</td>`
      : `<td class="muted">MASQUÉ</td>`;

    let outcomeBadge = `<span class="muted">--</span>`;
    if (res) {
      if (gtAnom && isAnom) outcomeBadge = `<span class="outcome-pill outcome-tp">TP &check;</span>`;
      else if (!gtAnom && !isAnom) outcomeBadge = `<span class="outcome-pill outcome-tn">TN &check;</span>`;
      else if (!gtAnom && isAnom) outcomeBadge = `<span class="outcome-pill outcome-fp">FP &times;</span>`;
      else outcomeBadge = `<span class="outcome-pill outcome-fn">FN &times;</span>`;
    }

    return `
      <tr class="is-clickable" data-row-idx="${idx}">
        <td class="muted">${String(item.idx).padStart(2, "0")}</td>
        <td style="font-weight:600;">${item.cell_name}</td>
        <td><canvas class="batch-thumb" data-thumb-idx="${idx}" width="32" height="32"></canvas></td>
        <td class="muted">${item.time_range}</td>
        <td class="num-col">${Number(last.PRBUsageDL).toFixed(2)}%</td>
        <td class="num-col">${Number(last.meanThr_DL).toFixed(3)}</td>
        <td class="num-col">${Number(last.meanUE_DL).toFixed(2)}</td>
        <td>${probCell}</td>
        ${verdictCell}
        ${truthCell}
        <td>${outcomeBadge}</td>
        <td class="num-col muted">${res ? `${res.inference_time_ms.toFixed(1)}` : "--"}</td>
        <td><button type="button" class="btn-outline btn-xs" data-row-idx="${idx}">INSPECTER &rarr;</button></td>
      </tr>
    `;
  }).join("");

  tbody.querySelectorAll("canvas.batch-thumb").forEach((cv) => {
    const idx = Number(cv.dataset.thumbIdx);
    const gasf = computeGasfAll(activeBatch[idx].window, appCtx.data.scaler);
    renderGasfCanvas(cv, gasf, { mode: "rgb", smooth: false });
  });
}

function bindEvents(container) {
  container.querySelector("#batch-mode-select").addEventListener("change", (e) => {
    drawMode = e.target.value;
    drawRandomBatch(container);
  });

  container.querySelector("#batch-size-select").addEventListener("change", (e) => {
    batchSize = Number(e.target.value);
    drawRandomBatch(container);
  });

  const jitterSeg = container.querySelector("#batch-jitter-seg");
  jitterSeg.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    jitterMode = btn.dataset.j;
    jitterSeg.querySelectorAll("button").forEach((b) => b.classList.toggle("is-active", b === btn));
    drawRandomBatch(container);
  });

  container.querySelector("#batch-draw-btn").addEventListener("click", () => {
    drawRandomBatch(container);
  });

  const threshSeg = container.querySelector("#batch-thresh-seg");
  threshSeg.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    batchThreshold = Number(btn.dataset.t);
    threshSeg.querySelectorAll("button").forEach((b) => b.classList.toggle("is-active", b === btn));
    if (isScored) {
      runSweep(container);
    }
  });

  container.querySelector("#batch-run-btn").addEventListener("click", () => runSweep(container));

  container.querySelector("#batch-json-btn").addEventListener("click", () => {
    const pre = document.createElement("pre");
    pre.textContent = JSON.stringify(
      {
        endpoint: "POST /predict/batch",
        batch_size: activeBatch.length,
        draw_mode: drawMode,
        noise_mode: jitterMode,
        threshold: batchThreshold,
        scored: isScored,
        response: lastBatchResponse,
        sample_window_0: activeBatch[0]
          ? { cell_name: activeBatch[0].cell_name, time_range: activeBatch[0].time_range, window: activeBatch[0].window }
          : null,
      },
      null,
      2
    );
    appCtx.openModal("BATCH HOLDOUT ALÉATOIRE — REQUÊTE & RÉPONSE API", pre);
  });

  container.querySelector("#batch-tbody").addEventListener("click", (e) => {
    const tr = e.target.closest("tr[data-row-idx]");
    if (!tr) return;
    const item = activeBatch[Number(tr.dataset.rowIdx)];
    if (item) {
      appCtx.switchView("live", {
        cell_name: item.cell_name,
        window: item.window,
      });
    }
  });
}
