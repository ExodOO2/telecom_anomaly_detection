/**
 * Sub-Dashboard 02: GASF LAB — Live Animated Gramian Angular Summation Field Demo
 * Pure HTML5 Canvas + ES2022 JS demonstrating the exact 4-stage mathematical bridge:
 *   Stage 01: Real 16-step 1D KPI signal (scaled to [-1, 1])
 *   Stage 02: Polar coordinate projection (phi_i = arccos(x_i), r_i = t_i / 16)
 *   Stage 03: Interactive 16x16 GASF matrix (G[i, j] = cos(phi_i + phi_j))
 *   Stage 04: Merged 3-channel RGB image fed into ResNet-18
 */

import { CHANNEL_META, computeGasfAll, renderGasfCanvas } from "./gasf.js";

let appCtx = null;
let presetKey = "outage"; // 'normal' | 'outage'
let activeChIdx = 1;      // 0=Red PRB, 1=Green Thr, 2=Blue UE
let rgbSmooth = false;
let revealProgress = 16.0; // Continuous 1.0..16.0 float for silky 60fps sweep
let isPlaying = false;
let animRafId = null;
let lastFrameTs = null;
let hoverCell = { i: 14, j: 15 };
let currentGasf = null;
let currentSample = null;

export function mount(container, ctx) {
  appCtx = ctx;
  const presets = ctx.data?.eda?.holdout_presets;
  if (!presets?.normal_sample || !presets?.outage_sample) {
    container.innerHTML = `<div class="placeholder-well"><span class="micro-label">ÉCHANTILLONS MANQUANTS</span><p class="muted">Exécutez d'abord ml/export_ui_data.py.</p></div>`;
    return;
  }

  container.innerHTML = `
    <div class="stack">
      <!-- CONTROL RAIL -->
      <div class="well">
        <div class="well-header gasf-toolbar">
          <div class="btn-row">
            <span class="micro-label">ÉCHANTILLON HOLDOUT RÉEL :</span>
            <div class="segmented" id="gasf-preset-seg">
              <button type="button" data-preset="outage" class="is-active">PANNE · ${presets.outage_sample.cell_name}</button>
              <button type="button" data-preset="normal">NORMAL · ${presets.normal_sample.cell_name}</button>
            </div>

            <span class="topbar-sep" aria-hidden="true"></span>
            <span class="micro-label">CANAL INSPECTÉ :</span>
            <div class="segmented" id="gasf-ch-seg">
              <button type="button" data-ch="0">R · PRB%</button>
              <button type="button" data-ch="1" class="is-active">G · THR</button>
              <button type="button" data-ch="2">B · UE</button>
            </div>
          </div>

          <div class="btn-row">
            <button type="button" class="btn-solid btn-xs" id="gasf-play-btn">LANCER L'ANIMATION</button>
            <button type="button" class="btn-outline btn-xs" id="gasf-step-btn">PAS +1</button>
            <button type="button" class="btn-outline btn-xs" id="gasf-reset-btn">RÉINIT.</button>
            <button type="button" class="btn-outline btn-xs" id="gasf-send-live-btn">TESTER EN TEMPS RÉEL &rarr;</button>
          </div>
        </div>
      </div>

      <!-- 4-STAGE SYNCHRONIZED CANVAS PIPELINE -->
      <div class="grid-12">
        <!-- STAGE 01: 1D SCALED SIGNAL -->
        <section class="well col-6">
          <div class="well-header">
            <span class="well-title">ÉTAPE 1 · SIGNAL 1D NORMALISÉ (x&#771; &isin; [-1, 1])</span>
            <span class="mono muted" id="gasf-s1-meta" style="font-size:10px;">16 PAS · 4 HEURES</span>
          </div>
          <div class="well-body">
            <div class="canvas-frame" style="height: 220px;">
              <canvas id="gasf-signal-canvas"></canvas>
            </div>
            <p class="insight-caption">
              Normalisé par le <span class="mono">MinMaxScaler([-1, 1])</span> d'entraînement et borné dans
              <span class="mono">[-1+1e-7, 1-1e-7]</span>. Survolez l'Étape 3 pour relier les instants <span class="mono text-amber">t_i</span> &amp; <span class="mono">t_j</span>.
            </p>
          </div>
        </section>

        <!-- STAGE 02: POLAR PROJECTION -->
        <section class="well col-6">
          <div class="well-header">
            <span class="well-title">ÉTAPE 2 · PROJECTION POLAIRE (&phi;&#7522; = arccos(x&#771;&#7522;), r&#7522; = t&#7522; / 16)</span>
            <span class="mono muted" id="gasf-s2-meta" style="font-size:10px;">ANGLE [0, &pi;] · RAYON = TEMPS</span>
          </div>
          <div class="well-body">
            <div class="canvas-frame" style="height: 220px;">
              <canvas id="gasf-polar-canvas"></canvas>
            </div>
            <p class="insight-caption">
              L'amplitude est encodée de manière bijective dans l'angle <span class="mono">&phi;</span> tandis que le temps progresse vers l'extérieur selon le rayon <span class="mono">r</span> — préservant 100% de l'ordre chronologique.
            </p>
          </div>
        </section>

        <!-- STAGE 03: INTERACTIVE 16x16 SINGLE-CHANNEL GASF MATRIX -->
        <section class="well col-6">
          <div class="well-header">
            <span class="well-title">ÉTAPE 3 · MATRICE GASF 16&times;16 (G[i, j] = cos(&phi;&#7522; + &phi;&#8203;&#11388;))</span>
            <span class="mono muted" style="font-size:10px;">SURVOLEZ UN PIXEL (i, j) POUR VOIR L'ÉQUATION</span>
          </div>
          <div class="well-body">
            <div class="gasf-matrix-layout">
              <div class="gasf-canvas-wrap">
                <canvas id="gasf-single-canvas" width="256" height="256"></canvas>
                <div class="matrix-axis-x mono"><span>0</span><span>4</span><span>8</span><span>12</span><span>15 (t_j)</span></div>
              </div>
              <div class="equation-inspector mono" id="gasf-eq-box"></div>
            </div>
          </div>
        </section>

        <!-- STAGE 04: MERGED 3-CHANNEL RGB COMPOSITE -->
        <section class="well col-6">
          <div class="well-header">
            <span class="well-title">ÉTAPE 4 · COMPOSITE RGB 3 CANAUX (ENTRÉE RESNET-18)</span>
            <div class="segmented" id="gasf-smooth-seg">
              <button type="button" data-smooth="0" class="is-active">16&times;16 NATIF</button>
              <button type="button" data-smooth="1">64&times;64 BILINÉAIRE</button>
            </div>
          </div>
          <div class="well-body">
            <div class="gasf-rgb-layout">
              <div class="gasf-canvas-wrap">
                <canvas id="gasf-rgb-canvas" width="256" height="256"></canvas>
                <div class="matrix-axis-x mono"><span>0</span><span>4</span><span>8</span><span>12</span><span>15</span></div>
              </div>
              <div class="rgb-stack-col">
                <span class="micro-label">3 CANAUX EMPILÉS EN TENSEUR (16, 16, 3)</span>
                <div class="mini-chan-grid">
                  <div class="mini-chan-card">
                    <canvas id="gasf-mini-r" width="76" height="76"></canvas>
                    <span class="mono text-red">R · PRB%</span>
                  </div>
                  <div class="mini-chan-card">
                    <canvas id="gasf-mini-g" width="76" height="76"></canvas>
                    <span class="mono text-green">G · THR</span>
                  </div>
                  <div class="mini-chan-card">
                    <canvas id="gasf-mini-b" width="76" height="76"></canvas>
                    <span class="mono text-blue">B · UE</span>
                  </div>
                </div>
                <p class="insight-caption" style="margin-top:4px;">
                  La diagonale <span class="mono">G[i, i]</span> conserve les états instantanés ; les zones hors diagonale encodent les déphasages temporels entre les 3 KPI simultanément.
                  <br /><span class="mono" style="color:#ECEAE4;">AUCUNE ROTATION / SYMÉTRIE :</span> Le temps s'écoule de haut-gauche &rarr; bas-droite.
                </p>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  `;

  bindEvents(container);
  recomputeAndRender(container);

  window.addEventListener("resize", () => {
    if (!container.hidden && currentGasf) {
      renderAllStages(container);
    }
  });
}

export function onShow() {
  const container = document.getElementById("panel-gasf");
  if (container && currentGasf) {
    requestAnimationFrame(() => renderAllStages(container));
  }
}

function getSelectedPreset() {
  const presets = appCtx.data.eda.holdout_presets;
  return presetKey === "normal" ? presets.normal_sample : presets.outage_sample;
}

function recomputeAndRender(container) {
  currentSample = getSelectedPreset();
  currentGasf = computeGasfAll(currentSample.window, appCtx.data.scaler);
  renderAllStages(container);
}

function stopPlayback(container) {
  isPlaying = false;
  if (animRafId) {
    cancelAnimationFrame(animRafId);
    animRafId = null;
  }
  lastFrameTs = null;
  const btn = container.querySelector("#gasf-play-btn");
  if (btn) btn.textContent = "LANCER L'ANIMATION";
}

function startPlayback(container) {
  stopPlayback(container);
  isPlaying = true;
  if (revealProgress >= 15.95) revealProgress = 1.0;
  container.querySelector("#gasf-play-btn").textContent = "PAUSE";
  lastFrameTs = performance.now();

  const STEPS_PER_SEC = 4.5; // Smooth ~3.3s full sweep across all 16 timestamps
  const tick = (now) => {
    if (!isPlaying) return;
    const dt = Math.min(0.1, (now - lastFrameTs) / 1000);
    lastFrameTs = now;
    revealProgress = Math.min(16.0, revealProgress + dt * STEPS_PER_SEC);
    const frontierIdx = Math.min(15, Math.max(0, Math.floor(revealProgress) - 1));
    hoverCell = { i: frontierIdx, j: frontierIdx };
    renderAllStages(container);

    if (revealProgress >= 16.0) {
      stopPlayback(container);
    } else {
      animRafId = requestAnimationFrame(tick);
    }
  };
  animRafId = requestAnimationFrame(tick);
}

function bindEvents(container) {
  const presetSeg = container.querySelector("#gasf-preset-seg");
  presetSeg.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    presetKey = btn.dataset.preset;
    presetSeg.querySelectorAll("button").forEach((b) => b.classList.toggle("is-active", b === btn));
    stopPlayback(container);
    revealProgress = 16.0;
    recomputeAndRender(container);
  });

  const chSeg = container.querySelector("#gasf-ch-seg");
  chSeg.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    activeChIdx = Number(btn.dataset.ch);
    chSeg.querySelectorAll("button").forEach((b) => b.classList.toggle("is-active", b === btn));
    renderAllStages(container);
  });

  const smoothSeg = container.querySelector("#gasf-smooth-seg");
  smoothSeg.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    rgbSmooth = btn.dataset.smooth === "1";
    smoothSeg.querySelectorAll("button").forEach((b) => b.classList.toggle("is-active", b === btn));
    renderAllStages(container);
  });

  container.querySelector("#gasf-play-btn").addEventListener("click", () => {
    if (isPlaying) stopPlayback(container);
    else startPlayback(container);
  });

  container.querySelector("#gasf-step-btn").addEventListener("click", () => {
    stopPlayback(container);
    const curInt = Math.floor(revealProgress);
    revealProgress = curInt >= 16 ? 1.0 : curInt + 1.0;
    const idx = Math.min(15, Math.floor(revealProgress) - 1);
    hoverCell = { i: idx, j: idx };
    renderAllStages(container);
  });

  container.querySelector("#gasf-reset-btn").addEventListener("click", () => {
    stopPlayback(container);
    revealProgress = 16.0;
    hoverCell = { i: 14, j: 15 };
    renderAllStages(container);
  });

  container.querySelector("#gasf-send-live-btn").addEventListener("click", () => {
    stopPlayback(container);
    appCtx.switchView("live", {
      cell_name: currentSample.cell_name,
      window: currentSample.window,
    });
  });

  const singleCanvas = container.querySelector("#gasf-single-canvas");
  singleCanvas.addEventListener("mousemove", (e) => {
    const rect = singleCanvas.getBoundingClientRect();
    const j = Math.max(0, Math.min(15, Math.floor(((e.clientX - rect.left) / rect.width) * 16)));
    const i = Math.max(0, Math.min(15, Math.floor(((e.clientY - rect.top) / rect.height) * 16)));
    if (!hoverCell || hoverCell.i !== i || hoverCell.j !== j) {
      hoverCell = { i, j };
      renderAllStages(container);
    }
  });
}

function renderAllStages(container) {
  if (!currentGasf) return;
  const ch = currentGasf.channels[activeChIdx];
  const chMode = activeChIdx === 0 ? "r" : activeChIdx === 1 ? "g" : "b";
  const revealCount = Math.max(1, Math.min(16, Math.floor(revealProgress)));

  container.querySelector("#gasf-s1-meta").textContent =
    `CELLULE ${currentSample.cell_name} · ${currentSample.start_time}–${currentSample.end_time} · PAS ${revealCount}/16`;

  drawStage1Signal(container, ch, revealProgress);
  drawStage2Polar(container, ch, revealProgress);

  const singleCanvas = container.querySelector("#gasf-single-canvas");
  renderGasfCanvas(singleCanvas, currentGasf, {
    mode: chMode,
    smooth: false,
    revealCount,
    hoverCell,
    showGrid: true,
    activeStep: isPlaying ? revealCount - 1 : null,
  });

  renderEquationBox(container, ch);

  const rgbCanvas = container.querySelector("#gasf-rgb-canvas");
  renderGasfCanvas(rgbCanvas, currentGasf, {
    mode: "rgb",
    smooth: rgbSmooth,
    revealCount,
    hoverCell,
    showGrid: !rgbSmooth,
  });

  renderGasfCanvas(container.querySelector("#gasf-mini-r"), currentGasf, { mode: "r", revealCount });
  renderGasfCanvas(container.querySelector("#gasf-mini-g"), currentGasf, { mode: "g", revealCount });
  renderGasfCanvas(container.querySelector("#gasf-mini-b"), currentGasf, { mode: "b", revealCount });
}

function drawStage1Signal(container, ch, prog) {
  const canvas = container.querySelector("#gasf-signal-canvas");
  const parent = canvas.parentElement;
  const w = parent.clientWidth || 520;
  const h = parent.clientHeight || 220;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const padL = 40, padR = 16, padT = 16, padB = 26;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const xAt = (k) => padL + (k / 15) * plotW;
  const yAt = (v) => padT + ((1 - v) / 2) * plotH;

  // Graticule for +1, 0, -1
  ctx.strokeStyle = "#1F262F";
  ctx.lineWidth = 1;
  ctx.beginPath();
  [1, 0.5, 0, -0.5, -1].forEach((v) => {
    const y = Math.round(yAt(v)) + 0.5;
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
  });
  for (let k = 0; k < 16; k += 3) {
    const x = Math.round(xAt(k)) + 0.5;
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
  }
  ctx.stroke();

  // Zero axis highlight
  ctx.strokeStyle = "#2E3845";
  ctx.beginPath();
  ctx.moveTo(padL, Math.round(yAt(0)) + 0.5);
  ctx.lineTo(w - padR, Math.round(yAt(0)) + 0.5);
  ctx.stroke();

  // Labels
  ctx.fillStyle = "#8E9BAA";
  ctx.font = '10px "Consolas", "IBM Plex Mono", monospace';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  [1, 0, -1].forEach((v) => ctx.fillText(v > 0 ? "+1.0" : v === 0 ? " 0.0" : "-1.0", padL - 6, yAt(v)));

  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let k = 0; k < 16; k += 3) {
    ctx.fillText(`t${k}`, xAt(k), padT + plotH + 7);
  }

  // Smooth continuous line up to fractional progress
  const fullSteps = Math.max(1, Math.min(16, Math.floor(prog)));
  const frac = prog - fullSteps;

  ctx.strokeStyle = ch.color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let k = 0; k < fullSteps; k++) {
    const x = xAt(k), y = yAt(ch.scaled[k]);
    if (k === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  let tipX = xAt(fullSteps - 1), tipY = yAt(ch.scaled[fullSteps - 1]);
  if (fullSteps < 16 && frac > 0) {
    const nextX = xAt(fullSteps), nextY = yAt(ch.scaled[fullSteps]);
    tipX = tipX + (nextX - tipX) * frac;
    tipY = tipY + (nextY - tipY) * frac;
    ctx.lineTo(tipX, tipY);
  }
  ctx.stroke();

  // Points
  for (let k = 0; k < fullSteps; k++) {
    ctx.fillStyle = ch.color;
    ctx.beginPath();
    ctx.arc(xAt(k), yAt(ch.scaled[k]), 3, 0, Math.PI * 2);
    ctx.fill();
  }

  // Live sweeping tracer dot during playback
  if (isPlaying && prog < 16) {
    ctx.strokeStyle = "#E9EDF2";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(tipX, tipY, 5.5, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Highlight cross-hovered i & j
  if (hoverCell) {
    const markers = [
      { idx: hoverCell.i, color: "#EAB308", tag: `i=${hoverCell.i}` },
      { idx: hoverCell.j, color: "#E9EDF2", tag: `j=${hoverCell.j}` },
    ];
    markers.forEach((m) => {
      if (m.idx < fullSteps) {
        const x = xAt(m.idx), y = yAt(ch.scaled[m.idx]);
        ctx.strokeStyle = m.color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(x, y, 6.5, 0, Math.PI * 2);
        ctx.stroke();

        ctx.fillStyle = m.color;
        ctx.font = '10px "Consolas", "IBM Plex Mono", monospace';
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillText(m.tag, x, y - 9);
      }
    });
  }
}

function drawStage2Polar(container, ch, prog) {
  const canvas = container.querySelector("#gasf-polar-canvas");
  const parent = canvas.parentElement;
  const w = parent.clientWidth || 520;
  const h = parent.clientHeight || 220;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const cx = w / 2;
  const cy = h - 24;
  const R = Math.min(w * 0.42, h - 42);

  // Concentric time rings
  ctx.strokeStyle = "#1F262F";
  ctx.lineWidth = 1;
  [0.25, 0.5, 0.75, 1.0].forEach((fracRing) => {
    ctx.beginPath();
    ctx.arc(cx, cy, R * fracRing, Math.PI, 0);
    ctx.stroke();
  });

  // Spokes
  ctx.beginPath();
  [0, Math.PI / 4, Math.PI / 2, (3 * Math.PI) / 4, Math.PI].forEach((ang) => {
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + Math.cos(ang) * R, cy - Math.sin(ang) * R);
  });
  ctx.stroke();

  // Angle axis labels
  ctx.fillStyle = "#8E9BAA";
  ctx.font = '10px "Consolas", "IBM Plex Mono", monospace';
  ctx.textAlign = "left";
  ctx.fillText("0 rad (+1)", cx + R + 6, cy + 3);
  ctx.textAlign = "right";
  ctx.fillText("π rad (-1)", cx - R - 6, cy + 3);
  ctx.textAlign = "center";
  ctx.fillText("π/2 (0)", cx, cy - R - 7);

  const ptAt = (k) => {
    const r = ch.radii[k] * R;
    const ang = ch.phi[k];
    return { x: cx + Math.cos(ang) * r, y: cy - Math.sin(ang) * r };
  };

  const fullSteps = Math.max(1, Math.min(16, Math.floor(prog)));
  const frac = prog - fullSteps;

  // Connected smooth polar spiral path
  ctx.strokeStyle = ch.color;
  ctx.lineWidth = 1.9;
  ctx.beginPath();
  for (let k = 0; k < fullSteps; k++) {
    const p = ptAt(k);
    if (k === 0) ctx.moveTo(p.x, p.y);
    else ctx.lineTo(p.x, p.y);
  }

  let sweepPt = ptAt(fullSteps - 1);
  if (fullSteps < 16 && frac > 0) {
    const nextAng = ch.phi[fullSteps - 1] + (ch.phi[fullSteps] - ch.phi[fullSteps - 1]) * frac;
    const nextRad = (ch.radii[fullSteps - 1] + (ch.radii[fullSteps] - ch.radii[fullSteps - 1]) * frac) * R;
    sweepPt = { x: cx + Math.cos(nextAng) * nextRad, y: cy - Math.sin(nextAng) * nextRad };
    ctx.lineTo(sweepPt.x, sweepPt.y);
  }
  ctx.stroke();

  // Live sweeping radar arm during animation
  if (isPlaying && prog < 16) {
    ctx.strokeStyle = "rgba(20, 184, 166, 0.7)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(sweepPt.x, sweepPt.y);
    ctx.stroke();
  }

  // Points
  for (let k = 0; k < fullSteps; k++) {
    const p = ptAt(k);
    ctx.fillStyle = ch.color;
    ctx.beginPath();
    ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
    ctx.fill();
  }

  // Highlight radial angle rays for hovered i & j
  if (hoverCell) {
    [
      { idx: hoverCell.i, color: "#EAB308" },
      { idx: hoverCell.j, color: "#E9EDF2" },
    ].forEach((m) => {
      if (m.idx < fullSteps) {
        const p = ptAt(m.idx);
        ctx.strokeStyle = m.color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(p.x, p.y);
        ctx.stroke();

        ctx.beginPath();
        ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
        ctx.stroke();
      }
    });
  }
}

function renderEquationBox(container, ch) {
  const box = container.querySelector("#gasf-eq-box");
  const i = hoverCell ? hoverCell.i : 0;
  const j = hoverCell ? hoverCell.j : 0;

  const rawI = ch.raw[i], rawJ = ch.raw[j];
  const scI = ch.scaled[i], scJ = ch.scaled[j];
  const phiI = ch.phi[i], phiJ = ch.phi[j];
  const gVal = ch.matrix[i][j];
  const pxByte = Math.round(((gVal + 1) * 0.5) * 255);
  const tI = currentSample.window[i]?.time || `t${i}`;
  const tJ = currentSample.window[j]?.time || `t${j}`;

  box.innerHTML = `
    <div class="eq-title">INSPECTEUR PIXEL EN DIRECT · (${i}, ${j})</div>
    <div class="eq-row">
      <span class="text-amber">PAS i = ${i} (${tI})</span>
      <span>brut = ${rawI.toFixed(3)} ${ch.unit}</span>
      <span>x&#771; = ${scI >= 0 ? "+" : ""}${scI.toFixed(4)}</span>
      <span>&phi; = ${phiI.toFixed(3)} rad</span>
    </div>
    <div class="eq-row">
      <span style="color:#ECEAE4">PAS j = ${j} (${tJ})</span>
      <span>brut = ${rawJ.toFixed(3)} ${ch.unit}</span>
      <span>x&#771; = ${scJ >= 0 ? "+" : ""}${scJ.toFixed(4)}</span>
      <span>&phi; = ${phiJ.toFixed(3)} rad</span>
    </div>
    <div class="eq-result">
      <span class="muted">G[${i}, ${j}] = cos(${phiI.toFixed(2)} + ${phiJ.toFixed(2)})</span>
      <span class="eq-val" style="color:${ch.color}">${gVal >= 0 ? "+" : ""}${gVal.toFixed(4)}</span>
      <span class="muted">INTENSITÉ PIXEL 8-BIT : ${pxByte} / 255</span>
    </div>
  `;
}
