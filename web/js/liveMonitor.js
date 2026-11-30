/**
 * Sub-Dashboard 03: LIVE MONITOR — Two-Step Simulate -> Predict + Continuous Stream
 *   Step 1: SIMULATE TELEMETRY (generates/loads a fresh 16-step cellular window + live GASF preview)
 *   Step 2: RUN PREDICTION (sends the active 16-step window to FastAPI POST /predict)
 *   Also supports continuous real-time streaming (PLAY STREAM) and manual 16x3 editing.
 */

import { postPredict } from "./api.js";
import { computeGasfAll, renderGasfCanvas } from "./gasf.js";
import { animateKpiOscilloscope, animateProbTrace, drawProbTrace } from "./oscilloscope.js";

let appCtx = null;
let profile = "mixed";      // 'mixed' | 'outage' | 'normal' | 'congestion' | 'custom'
let cellName = "8ALTE";
let threshold = 0.50;
let gasfMode = "rgb";       // 'rgb' | 'r' | 'g' | 'b'
let speedMs = 700;
let isPlaying = false;
let streamTimer = null;
let streamCursor = 16;
let tickCount = 0;
let currentWindow = [];
let hasScoredCurrent = false;
let probHistory = [];
let eventLedger = [];
let isScoring = false;

function jitterStep(step, pct = 0.04) {
  const j1 = 1 + (Math.random() * 2 - 1) * pct;
  const j2 = 1 + (Math.random() * 2 - 1) * pct;
  const j3 = 1 + (Math.random() * 2 - 1) * (pct * 0.4);
  return {
    time: step.time,
    PRBUsageDL: Math.max(0.05, Math.min(100, Number((step.PRBUsageDL * j1).toFixed(4)))),
    meanThr_DL: Math.max(0.005, Number((step.meanThr_DL * j2).toFixed(4))),
    meanUE_DL: Math.max(0.5, Number((step.meanUE_DL * j3).toFixed(4))),
    true_label: step.true_label,
  };
}

export function mount(container, ctx) {
  appCtx = ctx;
  const presets = ctx.data?.eda?.holdout_presets;
  if (!presets) {
    container.innerHTML = `<div class="placeholder-well"><span class="micro-label">DONNÉES MANQUANTES</span></div>`;
    return;
  }

  container.innerHTML = `
    <div class="stack">
      <!-- TWO-STEP CONTROL RAIL: 1. SIMULER DONNÉES -> 2. LANCER PRÉDICTION -->
      <div class="well">
        <div class="well-header gasf-toolbar">
          <div class="btn-row">
            <span class="step-pill mono">ÉTAPE 1</span>
            <input type="text" id="live-cell-input" class="input-dark" value="${presets.mixed_stream.cell_name}" style="width:78px;" aria-label="Identifiant antenne" />

            <select id="live-profile-select" class="select-dark" aria-label="Scénario de simulation">
              <option value="mixed">FLUX RÉEL 9H · ${presets.mixed_stream.cell_name} (NORMAL &rarr; PANNE &rarr; REPRISE)</option>
              <option value="outage">SIMULER PANNE · CHUTE DE DÉBIT</option>
              <option value="normal">SIMULER TRAFIC SAIN · NORMAL</option>
              <option value="congestion">SIMULER CONGESTION · SATURATION PRB</option>
            </select>

            <button type="button" class="btn-outline" id="live-sim-btn">1. SIMULER DONNÉES</button>
          </div>

          <div class="btn-row">
            <span class="step-pill mono">ÉTAPE 2</span>
            <button type="button" class="btn-solid" id="live-predict-btn">2. LANCER PRÉDICTION &rarr;</button>
            <span class="topbar-sep" aria-hidden="true"></span>
            <button type="button" class="btn-outline btn-xs" id="live-play-btn">FLUX AUTO</button>
            <select id="live-speed-select" class="select-dark" style="height:24px; font-size:10px;" aria-label="Vitesse du flux">
              <option value="400">0.4s</option>
              <option value="700" selected>0.7s</option>
              <option value="1400">1.4s</option>
            </select>
            <button type="button" class="btn-outline btn-xs" id="live-edit-toggle-btn">ÉDITER 16&times;3</button>
          </div>
        </div>
      </div>

      <!-- 12-COLUMN WORKSPACE (8 COLS LEFT + 4 COLS RIGHT) -->
      <div class="grid-12">
        <!-- LEFT 8 COLS: 3-CHANNEL OSCILLOSCOPE + P(ANOMALY) TRACE -->
        <div class="col-8 stack">
          <section class="well">
            <div class="well-header">
              <div class="legend-strip" style="margin:0;">
                <span class="legend-item"><span class="legend-swatch" style="background:#EF5B5B"></span>PRBUsageDL <span class="mono" id="live-val-prb">--</span></span>
                <span class="legend-item"><span class="legend-swatch" style="background:#14B8A6"></span>meanThr_DL <span class="mono" id="live-val-thr">--</span></span>
                <span class="legend-item"><span class="legend-swatch" style="background:#3B82F6"></span>meanUE_DL <span class="mono" id="live-val-ue">--</span></span>
              </div>
              <span class="mono muted" id="live-window-span" style="font-size:10px;">16 PAS · 4 HEURES</span>
            </div>
            <div class="well-body">
              <div class="canvas-frame" style="height: 238px;">
                <canvas id="live-osc-canvas"></canvas>
              </div>
            </div>
          </section>

          <section class="well">
            <div class="well-header">
              <span class="well-title">COURBE DE PROBABILITÉ P(ANOMALIE)</span>
              <span class="mono muted" id="live-truth-badge" style="font-size:10px;">ÉTAT : SIMULÉ · CLIQUEZ 2. LANCER PRÉDICTION</span>
            </div>
            <div class="well-body">
              <div class="canvas-frame" style="height: 118px;">
                <canvas id="live-prob-canvas"></canvas>
              </div>
            </div>
          </section>
        </div>

        <!-- RIGHT 4 COLS: GASF MATRIX + VERDICT + THRESHOLD -->
        <div class="col-4 stack">
          <section class="well">
            <div class="well-header">
              <span class="well-title">MATRICE GASF 3 CANAUX</span>
              <div class="segmented" id="live-gasf-mode">
                <button type="button" data-mode="rgb" class="is-active">RGB</button>
                <button type="button" data-mode="r">R</button>
                <button type="button" data-mode="g">G</button>
                <button type="button" data-mode="b">B</button>
              </div>
            </div>
            <div class="well-body live-matrix-center">
              <canvas id="live-gasf-canvas" width="212" height="212"></canvas>
              <div class="matrix-axis-x mono" style="width:212px;">
                <span>0</span><span>5</span><span>10</span><span>15</span>
              </div>
            </div>
          </section>

          <!-- VERDICT CARD -->
          <section class="well verdict-well" id="live-verdict-well">
            <div class="verdict-inner">
              <div>
                <span class="micro-label" id="live-verdict-label">DONNÉES SIMULÉES · NON ÉVALUÉES</span>
                <div class="verdict-big mono" id="live-verdict-conf">--.-%</div>
              </div>
              <div class="verdict-right mono">
                <div class="muted">CELLULE</div>
                <div id="live-verdict-cell" style="font-weight:600;">8ALTE</div>
                <div class="muted" id="live-verdict-ms" style="margin-top:4px;">PRÊT</div>
              </div>
            </div>
          </section>

          <!-- DECISION THRESHOLD CONTROLLER -->
          <section class="well">
            <div class="well-header">
              <span class="well-title">SEUIL DE DÉCISION</span>
              <span class="mono text-amber" id="live-thresh-readout" style="font-size:11px;">T = 0.50</span>
            </div>
            <div class="well-body stack" style="gap: 10px;">
              <input
                type="range"
                id="live-thresh-slider"
                class="precision-slider"
                min="0.05"
                max="0.95"
                step="0.01"
                value="0.50"
                aria-label="Seuil de décision"
              />
              <div class="preset-grid">
                <button type="button" class="btn-outline is-active" id="live-preset-50" data-t="0.50">0.50 SÉCURITÉ</button>
                <button type="button" class="btn-outline" id="live-preset-66" data-t="0.66">0.66 ÉQUILIBRÉ</button>
              </div>
            </div>
          </section>
        </div>
      </div>

      <!-- COLLAPSIBLE 16x3 MANUAL WINDOW EDITOR -->
      <section class="well" id="live-editor-drawer" hidden>
        <div class="well-header">
          <span class="well-title">ÉDITEUR MANUEL DE FENÊTRE TÉLÉMÉTRIQUE 16&times;3</span>
          <div class="btn-row">
            <button type="button" class="btn-outline btn-xs" id="live-stage-edit-btn">APPLIQUER (SANS SCORER)</button>
            <button type="button" class="btn-solid btn-xs" id="live-apply-edit-btn">APPLIQUER &amp; PRÉDIRE</button>
            <button type="button" class="btn-outline btn-xs" id="live-close-edit-btn">FERMER</button>
          </div>
        </div>
        <div class="well-body no-pad">
          <div class="table-wrap" style="max-height: 220px; overflow-y: auto;">
            <table class="ledger">
              <thead>
                <tr>
                  <th>PAS</th>
                  <th>HEURE</th>
                  <th>PRBUsageDL (%) [0–100]</th>
                  <th>meanThr_DL (Mbps) [&ge;0]</th>
                  <th>meanUE_DL (UE) [&ge;0]</th>
                </tr>
              </thead>
              <tbody id="live-editor-tbody"></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- FULL-WIDTH MONOSPACE TELEMETRY EVENT LEDGER -->
      <section class="well">
        <div class="well-header">
          <span class="well-title">JOURNAL DES PRÉDICTIONS TÉLÉMÉTRIQUES</span>
          <span class="mono muted" id="live-ledger-stats" style="font-size:10px;">0 FENÊTRES ÉVALUÉES</span>
        </div>
        <div class="well-body no-pad">
          <div class="table-wrap" style="max-height: 205px; overflow-y: auto;">
            <table class="ledger">
              <thead>
                <tr>
                  <th>#</th>
                  <th>HEURE</th>
                  <th>CELLULE</th>
                  <th class="num-col">PRB%</th>
                  <th class="num-col">THR (MBPS)</th>
                  <th class="num-col">UE</th>
                  <th class="num-col">P(ANOM)</th>
                  <th>VERDICT</th>
                  <th class="num-col">LATENCE</th>
                </tr>
              </thead>
              <tbody id="live-ledger-tbody"></tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  `;

  bindEvents(container);
  // Step 1 on load: simulate/stage fresh telemetry FIRST without auto-predicting
  simulateNewWindow(container, "mixed");

  window.addEventListener("resize", () => {
    if (!container.hidden && currentWindow.length === 16) {
      redrawVisuals(container);
    }
  });
}

export function onShow(payload = null) {
  const container = document.getElementById("panel-live");
  if (!container || !appCtx) return;

  if (payload && Array.isArray(payload.window) && payload.window.length === 16) {
    stopStream(container);
    profile = "custom";
    cellName = payload.cell_name || "CUSTOM";
    container.querySelector("#live-cell-input").value = cellName;
    currentWindow = payload.window.map((s) => ({ ...s }));
    renderEditorRows(container);
    setUnscoredState(container, `FENÊTRE CHARGÉE DEPUIS ${cellName} · CLIQUEZ 2. LANCER PRÉDICTION`);
    redrawVisuals(container);
  } else {
    requestAnimationFrame(() => redrawVisuals(container));
  }
}

function setUnscoredState(container, statusHint) {
  hasScoredCurrent = false;
  const well = container.querySelector("#live-verdict-well");
  well.classList.remove("is-anomaly", "is-normal");
  const lbl = container.querySelector("#live-verdict-label");
  lbl.textContent = "SIMULÉ · EN ATTENTE DE PRÉDICTION";
  lbl.style.color = "#D69E2E";
  container.querySelector("#live-verdict-conf").textContent = "--.-%";
  container.querySelector("#live-verdict-cell").textContent = cellName;
  container.querySelector("#live-verdict-ms").textContent = "NON ÉVALUÉ";
  container.querySelector("#live-truth-badge").innerHTML = `<span class="text-amber">${statusHint}</span>`;

  const predBtn = container.querySelector("#live-predict-btn");
  predBtn.classList.add("is-ready-pulse");
}

function simulateNewWindow(container, selectedProfile) {
  stopStream(container);
  profile = selectedProfile;
  const presets = appCtx.data.eda.holdout_presets;
  const fleet = presets.batch_fleet || [];

  if (profile === "mixed") {
    cellName = presets.mixed_stream.cell_name;
    const seq = presets.mixed_stream.readings;
    if (streamCursor >= seq.length) streamCursor = 16;
    const startIdx = Math.max(0, streamCursor - 16);
    currentWindow = seq.slice(startIdx, startIdx + 16).map((s) => ({ ...s }));
    streamCursor = Math.min(seq.length, streamCursor + 4);
    if (streamCursor >= seq.length) streamCursor = 16;
  } else if (profile === "outage") {
    const anoms = fleet.filter((b) => b.true_label === 1);
    const pick = anoms.length ? anoms[Math.floor(Math.random() * anoms.length)] : presets.outage_sample;
    cellName = pick.cell_name;
    currentWindow = pick.window.map((s) => jitterStep(s, 0.05));
  } else if (profile === "normal") {
    const norms = fleet.filter((b) => b.true_label === 0);
    const pick = norms.length ? norms[Math.floor(Math.random() * norms.length)] : presets.normal_sample;
    cellName = pick.cell_name;
    currentWindow = pick.window.map((s) => jitterStep(s, 0.06));
  } else {
    // 'congestion'
    cellName = "9ALTE";
    currentWindow = presets.outage_sample.window.map((s, idx) => {
      const ramp = idx >= 10 ? (idx - 9) / 6 : 0;
      return {
        time: s.time,
        PRBUsageDL: Math.min(98, Number((s.PRBUsageDL + ramp * (20 + Math.random() * 14)).toFixed(4))),
        meanThr_DL: Math.max(0.008, Number((s.meanThr_DL * (1 - ramp * 0.85)).toFixed(4))),
        meanUE_DL: Number((s.meanUE_DL + ramp * (0.7 + Math.random() * 0.4)).toFixed(4)),
        true_label: null,
      };
    });
  }

  container.querySelector("#live-cell-input").value = cellName;
  renderEditorRows(container);
  setUnscoredState(container, `ÉTAPE 1 PRÊTE (${profile.toUpperCase()}) · CLIQUEZ 2. LANCER PRÉDICTION`);
  redrawVisuals(container);
}

function advanceStreamTick(container) {
  const presets = appCtx.data.eda.holdout_presets;
  if (profile === "mixed") {
    const seq = presets.mixed_stream.readings;
    if (streamCursor >= seq.length) {
      streamCursor = 16;
      currentWindow = seq.slice(0, 16).map((s) => ({ ...s }));
    } else {
      currentWindow = [...currentWindow.slice(1), { ...seq[streamCursor] }];
      streamCursor += 1;
    }
  } else {
    const nextBase = currentWindow[0];
    currentWindow = [...currentWindow.slice(1), jitterStep(nextBase, 0.02)];
  }
  renderEditorRows(container);
  scoreCurrentWindow(container, true);
}

async function scoreCurrentWindow(container, recordInLedger = true) {
  if (isScoring || currentWindow.length !== 16) return;
  isScoring = true;
  cellName = container.querySelector("#live-cell-input").value.trim() || "3BLTE";

  const predBtn = container.querySelector("#live-predict-btn");
  predBtn.classList.remove("is-ready-pulse");

  try {
    const { data, serverMs } = await postPredict({
      cell_name: cellName,
      threshold,
      window: currentWindow,
    });

    hasScoredCurrent = true;
    const pAnom = data.anomaly_label === 1 ? data.confidence : 1.0 - data.confidence;
    const latestStep = currentWindow[currentWindow.length - 1];

    appCtx.updateTopLatency(serverMs ?? data.inference_time_ms);

    if (recordInLedger) {
      tickCount += 1;
      probHistory.push({ tick: tickCount, pAnom });
      eventLedger.unshift({
        tick: tickCount,
        time: latestStep.time || `t${tickCount}`,
        cell: data.cell_name,
        prb: latestStep.PRBUsageDL,
        thr: latestStep.meanThr_DL,
        ue: latestStep.meanUE_DL,
        pAnom,
        status: data.status,
        ms: data.inference_time_ms,
      });
      if (eventLedger.length > 40) eventLedger.pop();
    } else if (probHistory.length > 0) {
      probHistory[probHistory.length - 1].pAnom = pAnom;
      if (eventLedger.length > 0) {
        eventLedger[0].status = data.status;
        eventLedger[0].pAnom = pAnom;
        eventLedger[0].ms = data.inference_time_ms;
      }
    }

    updateVerdictCard(container, data, pAnom);
    redrawVisuals(container);
    renderLedger(container);
  } catch (err) {
    console.error("[Live Monitor] Prediction error:", err);
  } finally {
    isScoring = false;
  }
}

function updateVerdictCard(container, data, pAnom) {
  const well = container.querySelector("#live-verdict-well");
  const lbl = container.querySelector("#live-verdict-label");
  const conf = container.querySelector("#live-verdict-conf");
  const cellEl = container.querySelector("#live-verdict-cell");
  const msEl = container.querySelector("#live-verdict-ms");
  const truthBadge = container.querySelector("#live-truth-badge");

  const isAnom = data.anomaly_label === 1;
  well.classList.toggle("is-anomaly", isAnom);
  well.classList.toggle("is-normal", !isAnom);

  lbl.textContent = isAnom ? "ANOMALIE DÉTECTÉE" : "TRAFIC NORMAL";
  lbl.style.color = isAnom ? "#EF5B5B" : "#10B981";
  animatePercentValue(conf, data.confidence * 100, 280);
  cellEl.textContent = data.cell_name;
  msEl.textContent = `${data.inference_time_ms.toFixed(1)} ms · P=${(pAnom * 100).toFixed(1)}%`;

  truthBadge.innerHTML =
    `<span class="${isAnom ? "text-red" : "text-green"}">ÉVALUÉ PAR RESNET-18 :</span> ` +
    `P(ANOM)=${(pAnom * 100).toFixed(1)}% AU SEUIL T=${threshold.toFixed(2)}`;
}

function redrawVisuals(container) {
  if (currentWindow.length !== 16) return;

  const latest = currentWindow[currentWindow.length - 1];
  container.querySelector("#live-val-prb").textContent = `${Number(latest.PRBUsageDL).toFixed(2)}%`;
  container.querySelector("#live-val-thr").textContent = `${Number(latest.meanThr_DL).toFixed(3)} Mb/s`;
  container.querySelector("#live-val-ue").textContent = `${Number(latest.meanUE_DL).toFixed(2)}`;
  container.querySelector("#live-window-span").textContent =
    `${currentWindow[0].time || "t0"} – ${latest.time || "t15"} · 16 PAS`;

  animateKpiOscilloscope(container.querySelector("#live-osc-canvas"), currentWindow, appCtx.data.scaler, 320);
  animateProbTrace(container.querySelector("#live-prob-canvas"), probHistory, threshold, 260);

  const gasf = computeGasfAll(currentWindow, appCtx.data.scaler);
  renderGasfCanvas(container.querySelector("#live-gasf-canvas"), gasf, {
    mode: gasfMode,
    smooth: false,
    showGrid: true,
  });
}

function renderLedger(container) {
  const tbody = container.querySelector("#live-ledger-tbody");
  const anomCnt = eventLedger.filter((r) => r.status === "ANOMALY_DETECTED").length;
  container.querySelector("#live-ledger-stats").textContent =
    `${eventLedger.length} ÉVALUÉES · ${anomCnt} ANOMALIES · T = ${threshold.toFixed(2)}`;

  tbody.innerHTML = eventLedger.map((r, idx) => {
    const isAnom = r.status === "ANOMALY_DETECTED";
    return `
      <tr class="${idx === 0 ? "row-enter" : ""}">
        <td>${String(r.tick).padStart(2, "0")}</td>
        <td class="muted">${r.time}</td>
        <td>${r.cell}</td>
        <td class="num-col ${isAnom ? "text-red" : ""}">${Number(r.prb).toFixed(2)}%</td>
        <td class="num-col">${Number(r.thr).toFixed(3)}</td>
        <td class="num-col">${Number(r.ue).toFixed(2)}</td>
        <td class="num-col ${r.pAnom >= threshold ? "text-red" : ""}">${(r.pAnom * 100).toFixed(1)}%</td>
        <td class="${isAnom ? "verdict-anomaly" : "verdict-normal"}">${isAnom ? "ANOMALIE" : "NORMAL"}</td>
        <td class="num-col muted">${r.ms.toFixed(1)} ms</td>
      </tr>
    `;
  }).join("");
}

function renderEditorRows(container) {
  const tbody = container.querySelector("#live-editor-tbody");
  if (!tbody) return;
  tbody.innerHTML = currentWindow.map((step, idx) => `
    <tr>
      <td>t${String(idx).padStart(2, "0")}</td>
      <td class="muted">${step.time || `step ${idx}`}</td>
      <td><input type="number" step="0.01" min="0" max="100" class="input-dark edit-kpi" data-idx="${idx}" data-key="PRBUsageDL" value="${step.PRBUsageDL}" style="width:96px; height:24px;" /></td>
      <td><input type="number" step="0.001" min="0" class="input-dark edit-kpi" data-idx="${idx}" data-key="meanThr_DL" value="${step.meanThr_DL}" style="width:96px; height:24px;" /></td>
      <td><input type="number" step="0.01" min="0" class="input-dark edit-kpi" data-idx="${idx}" data-key="meanUE_DL" value="${step.meanUE_DL}" style="width:96px; height:24px;" /></td>
    </tr>
  `).join("");
}

function startStream(container) {
  stopStream(container);
  isPlaying = true;
  container.querySelector("#live-play-btn").textContent = "PAUSE FLUX";
  advanceStreamTick(container);
  streamTimer = window.setInterval(() => advanceStreamTick(container), speedMs);
}

function stopStream(container) {
  isPlaying = false;
  if (streamTimer) {
    clearInterval(streamTimer);
    streamTimer = null;
  }
  const btn = container?.querySelector("#live-play-btn");
  if (btn) btn.textContent = "FLUX AUTO";
}

function setThreshold(container, newT) {
  threshold = Math.max(0.05, Math.min(0.95, Number(newT)));
  container.querySelector("#live-thresh-slider").value = threshold.toFixed(2);
  container.querySelector("#live-thresh-readout").textContent = `T = ${threshold.toFixed(2)}`;
  container.querySelector("#live-preset-50").classList.toggle("is-active", Math.abs(threshold - 0.50) < 0.005);
  container.querySelector("#live-preset-66").classList.toggle("is-active", Math.abs(threshold - 0.66) < 0.005);
  animateProbTrace(container.querySelector("#live-prob-canvas"), probHistory, threshold, 240);
  if (hasScoredCurrent) {
    scoreCurrentWindow(container, false);
  }
}

function animatePercentValue(el, targetPct, duration = 280) {
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const parsed = parseFloat(el.textContent);
  const startPct = Number.isFinite(parsed) ? parsed : 0;
  if (reduced) {
    el.textContent = `${targetPct.toFixed(1)}%`;
    return;
  }
  const t0 = performance.now();
  const step = (now) => {
    const p = Math.min(1, (now - t0) / duration);
    const e = 1 - Math.pow(1 - p, 3);
    el.textContent = `${(startPct + (targetPct - startPct) * e).toFixed(1)}%`;
    if (p < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function readEditorIntoWindow(container) {
  const drawer = container.querySelector("#live-editor-drawer");
  drawer.querySelectorAll(".edit-kpi").forEach((inp) => {
    const idx = Number(inp.dataset.idx);
    const key = inp.dataset.key;
    const val = Number(inp.value);
    if (Number.isFinite(val)) {
      currentWindow[idx][key] = key === "PRBUsageDL" ? Math.max(0, Math.min(100, val)) : Math.max(0, val);
      currentWindow[idx].true_label = null;
    }
  });
}

function bindEvents(container) {
  container.querySelector("#live-profile-select").addEventListener("change", (e) => {
    simulateNewWindow(container, e.target.value);
  });

  container.querySelector("#live-sim-btn").addEventListener("click", () => {
    const sel = container.querySelector("#live-profile-select").value;
    simulateNewWindow(container, sel);
  });

  container.querySelector("#live-predict-btn").addEventListener("click", () => {
    stopStream(container);
    scoreCurrentWindow(container, true);
  });

  container.querySelector("#live-speed-select").addEventListener("change", (e) => {
    speedMs = Number(e.target.value);
    if (isPlaying) startStream(container);
  });

  container.querySelector("#live-play-btn").addEventListener("click", () => {
    if (isPlaying) stopStream(container);
    else startStream(container);
  });

  const gasfSeg = container.querySelector("#live-gasf-mode");
  gasfSeg.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    gasfMode = btn.dataset.mode;
    gasfSeg.querySelectorAll("button").forEach((b) => b.classList.toggle("is-active", b === btn));
    redrawVisuals(container);
  });

  const slider = container.querySelector("#live-thresh-slider");
  slider.addEventListener("input", (e) => {
    threshold = Number(e.target.value);
    container.querySelector("#live-thresh-readout").textContent = `T = ${threshold.toFixed(2)}`;
    container.querySelector("#live-preset-50").classList.toggle("is-active", Math.abs(threshold - 0.50) < 0.005);
    container.querySelector("#live-preset-66").classList.toggle("is-active", Math.abs(threshold - 0.66) < 0.005);
    drawProbTrace(container.querySelector("#live-prob-canvas"), probHistory, threshold);
  });
  slider.addEventListener("change", (e) => setThreshold(container, e.target.value));

  container.querySelector("#live-preset-50").addEventListener("click", () => setThreshold(container, 0.50));
  container.querySelector("#live-preset-66").addEventListener("click", () => setThreshold(container, 0.66));

  const drawer = container.querySelector("#live-editor-drawer");
  container.querySelector("#live-edit-toggle-btn").addEventListener("click", () => {
    drawer.hidden = !drawer.hidden;
    if (!drawer.hidden) renderEditorRows(container);
  });
  container.querySelector("#live-close-edit-btn").addEventListener("click", () => {
    drawer.hidden = true;
  });
  container.querySelector("#live-stage-edit-btn").addEventListener("click", () => {
    stopStream(container);
    readEditorIntoWindow(container);
    setUnscoredState(container, "DONNÉES MANUELLES APPLIQUÉES · CLIQUEZ 2. LANCER PRÉDICTION");
    redrawVisuals(container);
  });
  container.querySelector("#live-apply-edit-btn").addEventListener("click", () => {
    stopStream(container);
    readEditorIntoWindow(container);
    scoreCurrentWindow(container, true);
  });
}
