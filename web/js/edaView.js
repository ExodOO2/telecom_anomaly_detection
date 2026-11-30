/**
 * Sub-Dashboard 01: DATA & EDA ("Why 3 Downlink KPIs & Zero-Leakage Split?")
 * 100% backed by real dataset statistics from artifacts/eda_summary.json.
 */

const COLORS = {
  red: "#EF5B5B",
  green: "#14B8A6",
  blue: "#3B82F6",
  amber: "#EAB308",
  ink: "#E9EDF2",
  muted: "#8E9BAA",
  dim: "#5E6B7A",
  grid: "#1F262F",
  gridMajor: "#2B3440",
};

let edaData = null;
let diurnalHoverIdx = null;
let diurnalNormalized = true;
let diurnalBlend = 1.0;        // Smooth 0.0 (raw) <-> 1.0 (normalized) morph
let diurnalSweep = 1.0;        // Smooth 0.0 -> 1.0 left-to-right reveal
let diurnalRafId = null;
let corrReveal = 1.0;
let corrRafId = null;
let corrHover = null;
let featureFilter = "all";

function easeOutCubic(t) {
  return 1 - Math.pow(1 - Math.max(0, Math.min(1, t)), 3);
}

function reducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function animateDiurnal(container, { targetBlend = diurnalBlend, sweepFrom = null, duration = 420 } = {}) {
  if (diurnalRafId) cancelAnimationFrame(diurnalRafId);
  if (reducedMotion()) {
    diurnalBlend = targetBlend;
    diurnalSweep = 1.0;
    drawDiurnalChart(container);
    return;
  }
  const startBlend = diurnalBlend;
  const startSweep = sweepFrom !== null ? sweepFrom : diurnalSweep;
  const t0 = performance.now();

  const frame = (now) => {
    const p = Math.min(1, (now - t0) / duration);
    const e = easeOutCubic(p);
    diurnalBlend = startBlend + (targetBlend - startBlend) * e;
    diurnalSweep = startSweep + (1.0 - startSweep) * e;
    drawDiurnalChart(container);
    if (p < 1) {
      diurnalRafId = requestAnimationFrame(frame);
    } else {
      diurnalRafId = null;
    }
  };
  diurnalRafId = requestAnimationFrame(frame);
}

function animateCorrReveal(container) {
  if (corrRafId) cancelAnimationFrame(corrRafId);
  if (reducedMotion()) {
    corrReveal = 1.0;
    drawCorrelationMatrix(container);
    return;
  }
  corrReveal = 0.0;
  const t0 = performance.now();
  const duration = 460;
  const frame = (now) => {
    const p = Math.min(1, (now - t0) / duration);
    corrReveal = easeOutCubic(p);
    drawCorrelationMatrix(container);
    if (p < 1) corrRafId = requestAnimationFrame(frame);
    else corrRafId = null;
  };
  corrRafId = requestAnimationFrame(frame);
}

export function mount(container, ctx) {
  edaData = ctx.data?.eda;
  if (!edaData) {
    container.innerHTML = `<div class="placeholder-well"><span class="micro-label">DONNÉES INDISPONIBLES</span><p class="muted">Exécutez ml/export_ui_data.py pour générer artifacts/eda_summary.json.</p></div>`;
    return;
  }

  const ov = edaData.dataset_overview;
  const sp = edaData.cell_holdout_split;

  container.innerHTML = `
    <div class="stack">
      <!-- TOP 4-CELL BENCHMARK STRIP -->
      <div class="kpi-strip">
        <div class="kpi-cell">
          <span class="micro-label">JEU DE DONNÉES TÉLÉMÉTRIQUE RÉEL</span>
          <span class="kpi-num">${ov.total_rows.toLocaleString("fr-FR")}</span>
          <span class="kpi-sub">${ov.missing_values} NaNs · ${ov.total_columns} COLONNES BRUTES · PAS DE ${ov.sampling_interval_min} MIN</span>
        </div>
        <div class="kpi-cell">
          <span class="micro-label">STATIONS DE BASE CELLULAIRES</span>
          <span class="kpi-num">${ov.unique_cells}</span>
          <span class="kpi-sub">SECTEURS 4G LTE · ~14 JOURS CONTINUS</span>
        </div>
        <div class="kpi-cell">
          <span class="micro-label">TAUX D'ANOMALIES</span>
          <span class="kpi-num text-red">${ov.anomaly_pct.toFixed(2)}%</span>
          <span class="kpi-sub">${ov.anomaly_rows.toLocaleString("fr-FR")} ANOMALIES · RATIO ${ov.imbalance_ratio}:1</span>
        </div>
        <div class="kpi-cell">
          <span class="micro-label">CELL-HOLDOUT ZÉRO FUITE</span>
          <span class="kpi-num">${sp.train.tower_count} / ${sp.val.tower_count} / ${sp.test.tower_count}</span>
          <span class="kpi-sub">${(sp.train.total_images + sp.val.total_images + sp.test.total_images).toLocaleString("fr-FR")} FENÊTRES GASF (4H)</span>
        </div>
      </div>

      <!-- ROW 2: DIURNAL TRAFFIC WAVE + 11x11 CORRELATION HEATMAP -->
      <div class="grid-12">
        <section class="well col-7">
          <div class="well-header">
            <span class="well-title">CYCLE DIURNE 24H (96 CRÉNEAUX RÉELS DE 15 MIN)</span>
            <div class="btn-row">
              <div class="segmented" id="eda-diurnal-scale">
                <button type="button" data-mode="norm" class="is-active">NORMALISÉ 0–100%</button>
                <button type="button" data-mode="raw">UNITÉS BRUTES</button>
              </div>
            </div>
          </div>
          <div class="well-body">
            <div class="legend-strip">
              <span class="legend-item"><span class="legend-swatch" style="background:${COLORS.red}"></span>PRBUsageDL (%)</span>
              <span class="legend-item"><span class="legend-swatch" style="background:${COLORS.green}"></span>meanThr_DL (Mbps)</span>
              <span class="legend-item"><span class="legend-swatch" style="background:${COLORS.blue}"></span>meanUE_DL (UE)</span>
              <span class="legend-item"><span class="legend-swatch swatch-dashed" style="border-color:${COLORS.amber}"></span>Taux d'anomalie %</span>
              <span class="mono muted legend-readout" id="eda-diurnal-readout">SURVOLEZ LE GRAPHIQUE POUR INSPECTER</span>
            </div>
            <div class="canvas-frame" style="height: 270px;">
              <canvas id="eda-diurnal-canvas"></canvas>
            </div>
            <p class="insight-caption">
              <span class="mono text-amber">POURQUOI LES SEUILS FIXES ÉCHOUENT :</span>
              Le trafic s'effondre à <span class="mono">04:00</span> et bondit &gt;5&times; à <span class="mono">20:00</span>.
              Un faible débit la nuit est normal (aucune demande) ; le même débit en heure de pointe signale une panne.
            </p>
          </div>
        </section>

        <section class="well col-5">
          <div class="well-header">
            <span class="well-title">MATRICE DE CORRÉLATION 11&times;11 DES KPI</span>
            <span class="mono muted" id="eda-corr-readout" style="font-size:10px;">SURVOLEZ UNE CELLULE POUR r</span>
          </div>
          <div class="well-body">
            <div class="canvas-frame" style="height: 288px;">
              <canvas id="eda-corr-canvas"></canvas>
            </div>
            <p class="insight-caption">
              <span class="mono text-red">MULTICOLINÉARITÉ :</span>
              Les compteurs de pic (<span class="mono">maxUE_DL</span> r=0.85, <span class="mono">maxUE_UL+DL</span> r=0.95) sont redondants.
              Les 3 moyennes Downlink retenues restent complémentaires (r = 0.49–0.79).
            </p>
          </div>
        </section>
      </div>

      <!-- ROW 3: FEATURE SELECTION LEDGER + CELL-HOLDOUT & DISTRIBUTIONS -->
      <div class="grid-12">
        <section class="well col-7">
          <div class="well-header">
            <span class="well-title">SÉLECTION DES VARIABLES — POURQUOI CES 3 KPI DOWNLINK</span>
            <div class="segmented" id="eda-feature-filter">
              <button type="button" data-filter="all" class="is-active">TOUS (11)</button>
              <button type="button" data-filter="selected">RETENUS (3)</button>
              <button type="button" data-filter="dropped">ÉCARTÉS (8)</button>
            </div>
          </div>
          <div class="well-body no-pad">
            <div class="table-wrap" style="max-height: 295px; overflow-y: auto;">
              <table class="ledger">
                <thead>
                  <tr>
                    <th>KPI</th>
                    <th>DÉCISION</th>
                    <th>LIEN</th>
                    <th class="num-col">MOYENNE</th>
                    <th class="num-col">MAX</th>
                    <th>JUSTIFICATION TECHNIQUE</th>
                  </tr>
                </thead>
                <tbody id="eda-feature-tbody"></tbody>
              </table>
            </div>
          </div>
        </section>

        <section class="well col-5">
          <div class="well-header">
            <span class="well-title">SPLIT CELL-HOLDOUT &amp; CHEVAUCHEMENT DES CLASSES</span>
            <span class="mono text-green" style="font-size:10px;">ZÉRO FUITE TEMPORELLE</span>
          </div>
          <div class="well-body stack" style="gap: 14px;">
            <div>
              <div class="split-bar" aria-label="Proportions du split Cell-Holdout">
                <div class="split-seg split-train" style="width:${sp.train.row_pct}%">TRAIN ${sp.train.tower_count} (${sp.train.row_pct}%)</div>
                <div class="split-seg split-val" style="width:${sp.val.row_pct}%">VAL ${sp.val.tower_count}</div>
                <div class="split-seg split-test" style="width:${sp.test.row_pct}%">TEST ${sp.test.tower_count}</div>
              </div>
              <div class="split-details mono">
                <div><span class="muted">TRAIN :</span> ${sp.train.total_images.toLocaleString("fr-FR")} imgs (${sp.train.anomaly_pct}% anom)</div>
                <div><span class="muted">VAL :</span> ${sp.val.total_images.toLocaleString("fr-FR")} imgs (${sp.val.anomaly_pct}% anom)</div>
                <div><span class="muted">ANTENNES TEST INÉDITES :</span> <span class="text-blue">${sp.test.towers.join(", ")}</span> (${sp.test.total_images.toLocaleString("fr-FR")} imgs)</div>
              </div>
            </div>

            <div class="dist-block">
              <span class="micro-label">IQR DES KPI RETENUS (P10–P90 · MÉDIANE) — NORMAL VS ANOMALIE</span>
              <div id="eda-dist-bars" class="dist-list"></div>
            </div>
          </div>
        </section>
      </div>
    </div>
  `;

  bindControls(container);
  renderFeatureTable(container);
  renderDistributions(container);
  animateDiurnal(container, { targetBlend: 1.0, sweepFrom: 0.0, duration: 680 });
  animateCorrReveal(container);

  window.addEventListener("resize", () => {
    if (!container.hidden) {
      drawDiurnalChart(container);
      drawCorrelationMatrix(container);
    }
  });
}

export function onShow() {
  const container = document.getElementById("panel-eda");
  if (container && edaData) {
    requestAnimationFrame(() => {
      animateDiurnal(container, { targetBlend: diurnalNormalized ? 1.0 : 0.0, sweepFrom: 0.0, duration: 540 });
      animateCorrReveal(container);
    });
  }
}

function bindControls(container) {
  const scaleGroup = container.querySelector("#eda-diurnal-scale");
  scaleGroup.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    diurnalNormalized = btn.dataset.mode === "norm";
    scaleGroup.querySelectorAll("button").forEach((b) => b.classList.toggle("is-active", b === btn));
    animateDiurnal(container, { targetBlend: diurnalNormalized ? 1.0 : 0.0, duration: 360 });
  });

  const filterGroup = container.querySelector("#eda-feature-filter");
  filterGroup.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    featureFilter = btn.dataset.filter;
    filterGroup.querySelectorAll("button").forEach((b) => b.classList.toggle("is-active", b === btn));
    renderFeatureTable(container);
  });

  const diurnalCanvas = container.querySelector("#eda-diurnal-canvas");
  diurnalCanvas.addEventListener("mousemove", (e) => {
    const rect = diurnalCanvas.getBoundingClientRect();
    const padL = 44, padR = 26;
    const x = e.clientX - rect.left;
    const plotW = rect.width - padL - padR;
    const ratio = Math.max(0, Math.min(1, (x - padL) / plotW));
    const idx = Math.round(ratio * (edaData.diurnal_cycle.length - 1));
    if (idx !== diurnalHoverIdx) {
      diurnalHoverIdx = idx;
      drawDiurnalChart(container);
    }
  });
  diurnalCanvas.addEventListener("mouseleave", () => {
    diurnalHoverIdx = null;
    const ro = container.querySelector("#eda-diurnal-readout");
    if (ro) ro.textContent = "SURVOLEZ LE GRAPHIQUE POUR INSPECTER";
    drawDiurnalChart(container);
  });

  const corrCanvas = container.querySelector("#eda-corr-canvas");
  corrCanvas.addEventListener("mousemove", (e) => {
    const rect = corrCanvas.getBoundingClientRect();
    const labels = edaData.correlation.labels;
    const n = labels.length;
    const padL = 82, padT = 10, padB = 64, padR = 10;
    const size = Math.min(rect.width - padL - padR, rect.height - padT - padB);
    const cell = size / n;
    const x = e.clientX - rect.left - padL;
    const y = e.clientY - rect.top - padT;
    const col = Math.floor(x / cell);
    const row = Math.floor(y / cell);
    if (row >= 0 && row < n && col >= 0 && col < n) {
      corrHover = { row, col };
      const rVal = edaData.correlation.matrix[row][col];
      container.querySelector("#eda-corr-readout").textContent =
        `${labels[row]} × ${labels[col]} = ${rVal >= 0 ? "+" : ""}${rVal.toFixed(3)}`;
    } else {
      corrHover = null;
    }
    drawCorrelationMatrix(container);
  });
  corrCanvas.addEventListener("mouseleave", () => {
    corrHover = null;
    container.querySelector("#eda-corr-readout").textContent = "SURVOLEZ UNE CELLULE POUR r";
    drawCorrelationMatrix(container);
  });
}

function drawDiurnalChart(container) {
  const canvas = container.querySelector("#eda-diurnal-canvas");
  if (!canvas) return;
  const parent = canvas.parentElement;
  const w = parent.clientWidth || 640;
  const h = parent.clientHeight || 270;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const series = edaData.diurnal_cycle;
  const n = series.length;
  const padL = 44, padR = 26, padT = 14, padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  // Graticule grid
  ctx.strokeStyle = COLORS.grid;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i <= 4; i++) {
    const y = Math.round(padT + (plotH * i) / 4) + 0.5;
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
  }
  for (let hr = 0; hr <= 24; hr += 4) {
    const x = Math.round(padL + (plotW * hr) / 24) + 0.5;
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
  }
  ctx.stroke();

  // Compute maxima
  const maxPRB = Math.max(...series.map((d) => d.PRBUsageDL));
  const maxThr = Math.max(...series.map((d) => d.meanThr_DL));
  const maxUE = Math.max(...series.map((d) => d.meanUE_DL));
  const rawMax = Math.max(maxPRB, maxThr, maxUE);

  const yMap = (val, maxV) => {
    const normScaled = maxV > 0 ? val / maxV : 0;
    const rawScaled = rawMax > 0 ? val / rawMax : 0;
    const blended = rawScaled + (normScaled - rawScaled) * diurnalBlend;
    return padT + plotH - blended * plotH;
  };

  // Y-axis ticks
  ctx.fillStyle = COLORS.muted;
  ctx.font = '10px "Consolas", "IBM Plex Mono", monospace';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i <= 4; i++) {
    const y = padT + (plotH * i) / 4;
    const label = diurnalBlend >= 0.5 ? `${100 - i * 25}%` : ((rawMax * (4 - i)) / 4).toFixed(1);
    ctx.fillText(label, padL - 6, y);
  }

  // X-axis ticks (every 4 hours)
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let hr = 0; hr <= 24; hr += 4) {
    const x = padL + (plotW * hr) / 24;
    ctx.fillText(`${String(hr % 24).padStart(2, "0")}:00`, x, padT + plotH + 7);
  }

  // Clip plot smoothly from left -> right during entrance sweep
  ctx.save();
  ctx.beginPath();
  ctx.rect(padL - 2, padT - 4, plotW * diurnalSweep + 6, plotH + 8);
  ctx.clip();

  // Subtle anomaly rate dashed line (mapped to 0..50% full scale for visibility)
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(234, 179, 8, 0.55)";
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  series.forEach((pt, idx) => {
    const x = padL + (idx / (n - 1)) * plotW;
    const y = padT + plotH - Math.min(1, pt.anomaly_rate_pct / 50.0) * plotH;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();

  // Plot 3 core Downlink KPI lines
  const lines = [
    { key: "PRBUsageDL", maxV: maxPRB, color: COLORS.red },
    { key: "meanThr_DL", maxV: maxThr, color: COLORS.green },
    { key: "meanUE_DL",  maxV: maxUE,  color: COLORS.blue },
  ];

  lines.forEach((ln) => {
    ctx.strokeStyle = ln.color;
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    series.forEach((pt, idx) => {
      const x = padL + (idx / (n - 1)) * plotW;
      const y = yMap(pt[ln.key], ln.maxV);
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });

  ctx.restore();

  // Hover crosshair + live readout
  if (diurnalHoverIdx !== null && series[diurnalHoverIdx]) {
    const pt = series[diurnalHoverIdx];
    const x = padL + (diurnalHoverIdx / (n - 1)) * plotW;

    ctx.strokeStyle = "rgba(236, 234, 228, 0.45)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x + 0.5, padT);
    ctx.lineTo(x + 0.5, padT + plotH);
    ctx.stroke();

    lines.forEach((ln) => {
      const y = yMap(pt[ln.key], ln.maxV);
      ctx.fillStyle = ln.color;
      ctx.beginPath();
      ctx.arc(x, y, 3.5, 0, Math.PI * 2);
      ctx.fill();
    });

    const ro = container.querySelector("#eda-diurnal-readout");
    if (ro) {
      ro.innerHTML =
        `<span style="color:${COLORS.ink}">${pt.time}</span> · ` +
        `<span style="color:${COLORS.red}">PRB ${pt.PRBUsageDL.toFixed(2)}%</span> · ` +
        `<span style="color:${COLORS.green}">THR ${pt.meanThr_DL.toFixed(2)} Mb/s</span> · ` +
        `<span style="color:${COLORS.blue}">UE ${pt.meanUE_DL.toFixed(2)}</span> · ` +
        `<span style="color:${COLORS.amber}">ANOM ${pt.anomaly_rate_pct.toFixed(1)}%</span>`;
    }
  }
}

function drawCorrelationMatrix(container) {
  const canvas = container.querySelector("#eda-corr-canvas");
  if (!canvas) return;
  const parent = canvas.parentElement;
  const w = parent.clientWidth || 420;
  const h = parent.clientHeight || 288;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const { labels, matrix } = edaData.correlation;
  const n = labels.length;
  const padL = 82, padT = 10, padB = 64, padR = 10;
  const size = Math.min(w - padL - padR, h - padT - padB);
  const cell = size / n;

  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      // Progressive diagonal reveal across the 11x11 matrix
      const diagNorm = (r + c) / (2 * (n - 1));
      const alphaScale = Math.max(0, Math.min(1, (corrReveal * 1.4 - diagNorm * 0.65) / 0.75));
      if (alphaScale <= 0.01) continue;

      const val = matrix[r][c];
      const mag = Math.min(1, Math.abs(val));
      let fill;
      if (r === c) {
        fill = `rgba(38, 46, 56, ${alphaScale.toFixed(2)})`;
      } else if (val >= 0.80) {
        fill = `rgba(239, 91, 91, ${((0.28 + mag * 0.55) * alphaScale).toFixed(2)})`;
      } else if (val >= 0) {
        fill = `rgba(20, 184, 166, ${((0.12 + mag * 0.52) * alphaScale).toFixed(2)})`;
      } else {
        fill = `rgba(59, 130, 246, ${((0.12 + mag * 0.45) * alphaScale).toFixed(2)})`;
      }
      ctx.fillStyle = fill;
      ctx.fillRect(padL + c * cell, padT + r * cell, cell - 1, cell - 1);

      if (cell >= 19 && alphaScale > 0.5) {
        ctx.fillStyle = mag > 0.55 ? "#E9EDF2" : "#8E9BAA";
        ctx.font = '8.5px "Consolas", "IBM Plex Mono", monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(val.toFixed(1), padL + c * cell + cell / 2, padT + r * cell + cell / 2);
      }
    }
  }

  // Highlight selected 3x3 top-left Downlink block
  ctx.strokeStyle = "#ECEAE4";
  ctx.lineWidth = 1.5;
  ctx.strokeRect(padL + 0.5, padT + 0.5, cell * 3 - 1, cell * 3 - 1);

  // Axis labels
  ctx.font = '9px "IBM Plex Mono", monospace';
  for (let i = 0; i < n; i++) {
    const isSel = i < 3;
    ctx.fillStyle = isSel ? "#ECEAE4" : "#6E727A";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(labels[i], padL - 6, padT + i * cell + cell / 2);

    ctx.save();
    ctx.translate(padL + i * cell + cell / 2, padT + size + 6);
    ctx.rotate(-Math.PI / 4);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(labels[i], 0, 0);
    ctx.restore();
  }

  if (corrHover) {
    ctx.strokeStyle = "#D69E2E";
    ctx.lineWidth = 2;
    ctx.strokeRect(
      padL + corrHover.col * cell + 0.5,
      padT + corrHover.row * cell + 0.5,
      cell - 1,
      cell - 1
    );
  }
}

function renderFeatureTable(container) {
  const tbody = container.querySelector("#eda-feature-tbody");
  const rows = edaData.feature_selection.filter((f) => {
    if (featureFilter === "selected") return f.status === "selected";
    if (featureFilter === "dropped") return f.status !== "selected";
    return true;
  });

  tbody.innerHTML = rows.map((f) => {
    let badge;
    if (f.channel === "RED") badge = `<span class="chan-badge chan-r">CH-R · RETENU</span>`;
    else if (f.channel === "GREEN") badge = `<span class="chan-badge chan-g">CH-G · RETENU</span>`;
    else if (f.channel === "BLUE") badge = `<span class="chan-badge chan-b">CH-B · RETENU</span>`;
    else if (f.status === "dropped_collinear") badge = `<span class="chan-badge chan-drop">ÉCARTÉ · COLINÉAIRE</span>`;
    else badge = `<span class="chan-badge chan-drop">ÉCARTÉ · UPLINK</span>`;

    const rationaleFr = {
      PRBUsageDL: "Canal Rouge — mesure directe de la saturation radio Downlink.",
      meanThr_DL: "Canal Vert — vitesse réelle perçue par les utilisateurs (QoS).",
      meanUE_DL: "Canal Bleu — densité d'utilisateurs actifs simultanés.",
      maxUE_DL: "Redondant avec meanUE_DL (forte corrélation r ≈ 0.85).",
      "maxUE_UL+DL": "Redondant avec la charge globale (multicolinéarité r ≈ 0.95).",
      PRBUsageUL: "Trafic Uplink — hors périmètre des 3 canaux Downlink GASF.",
      meanThr_UL: "Débit Uplink — asymétrique et secondaire par rapport au Downlink.",
      meanUE_UL: "Utilisateurs Uplink — fortement corrélé à meanUE_DL.",
      maxThr_DL: "Pic instantané bruité ; meanThr_DL est plus stable sur 15 min.",
      maxThr_UL: "Pic Uplink bruité — écarté pour limiter la variance.",
      maxUE_UL: "Pic Uplink redondant avec les compteurs moyens.",
    }[f.name] || f.rationale;

    return `
      <tr>
        <td style="font-weight:${f.status === "selected" ? "600" : "400"}">${f.name}</td>
        <td>${badge}</td>
        <td class="muted">${f.link}</td>
        <td class="num-col">${f.mean.toFixed(2)}</td>
        <td class="num-col">${f.max.toFixed(2)}</td>
        <td class="muted" style="white-space:normal; font-family:var(--font-sans); font-size:12.5px;">${rationaleFr}</td>
      </tr>
    `;
  }).join("");
}

function renderDistributions(container) {
  const wrap = container.querySelector("#eda-dist-bars");
  const items = [
    { key: "PRBUsageDL", unit: "%", color: COLORS.red },
    { key: "meanThr_DL", unit: "Mbps", color: COLORS.green },
    { key: "meanUE_DL",  unit: "UEs", color: COLORS.blue },
  ];

  wrap.innerHTML = items.map(({ key, unit, color }) => {
    const d = edaData.kpi_distributions[key];
    const hi = Math.max(d.normal.p90, d.anomaly.p90, 0.01) * 1.1;
    const pct = (v) => Math.max(0, Math.min(100, (v / hi) * 100));

    return `
      <div class="dist-row">
        <div class="dist-head mono">
          <span style="color:${color}">${key}</span>
          <span class="muted">MÉDIANE : N=${d.normal.median}${unit} · A=${d.anomaly.median}${unit}</span>
        </div>
        <div class="dist-track">
          <span class="dist-tag mono">NORM</span>
          <div class="dist-rail">
            <div class="dist-span" style="left:${pct(d.normal.p10)}%; width:${Math.max(2, pct(d.normal.p90) - pct(d.normal.p10))}%; background:rgba(56,161,105,0.28); border-color:${COLORS.green}"></div>
            <div class="dist-med" style="left:${pct(d.normal.median)}%; background:${COLORS.green}"></div>
          </div>
        </div>
        <div class="dist-track">
          <span class="dist-tag mono">ANOM</span>
          <div class="dist-rail">
            <div class="dist-span" style="left:${pct(d.anomaly.p10)}%; width:${Math.max(2, pct(d.anomaly.p90) - pct(d.anomaly.p10))}%; background:rgba(224,82,67,0.28); border-color:${COLORS.red}"></div>
            <div class="dist-med" style="left:${pct(d.anomaly.median)}%; background:${COLORS.red}"></div>
          </div>
        </div>
      </div>
    `;
  }).join("");
}
