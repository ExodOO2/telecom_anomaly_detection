/**
 * Native HTML5 Canvas 2D Calibrated Oscilloscope Renderers (Mockup 2 Dark Graphite)
 *  - drawKpiOscilloscope: 3-channel synchronized 16-step waveform (PRB, Throughput, UE)
 *  - drawProbTrace: synchronized P(anomaly) probability trace with dashed amber threshold
 */

const C = {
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

function setupHiDpiCanvas(canvas, fallbackW, fallbackH) {
  const parent = canvas.parentElement;
  const w = parent?.clientWidth || fallbackW;
  const h = parent?.clientHeight || fallbackH;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

export function drawKpiOscilloscope(canvas, window16, scaler) {
  if (!canvas || !window16 || window16.length === 0) return;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 760, 240);
  ctx.clearRect(0, 0, w, h);

  const n = window16.length;
  const padL = 44, padR = 16, padT = 16, padB = 24;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const xAt = (i) => padL + (n > 1 ? (i / (n - 1)) * plotW : 0);

  // Calibrated dark graticule
  ctx.strokeStyle = C.grid;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let row = 0; row <= 4; row++) {
    const y = Math.round(padT + (plotH * row) / 4) + 0.5;
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
  }
  for (let i = 0; i < n; i += 3) {
    const x = Math.round(xAt(i)) + 0.5;
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
  }
  ctx.stroke();

  // Subtle horizontal center reference tick marks (oscilloscope style)
  const midY = Math.round(padT + plotH / 2) + 0.5;
  ctx.strokeStyle = C.gridMajor;
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = Math.round(xAt(i)) + 0.5;
    ctx.moveTo(x, midY - 4);
    ctx.lineTo(x, midY + 4);
  }
  ctx.stroke();

  // Y-axis normalized percentage labels
  ctx.fillStyle = C.muted;
  ctx.font = '10px "IBM Plex Mono", monospace';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  [100, 75, 50, 25, 0].forEach((pct, idx) => {
    ctx.fillText(`${pct}%`, padL - 6, padT + (plotH * idx) / 4);
  });

  // X-axis time labels
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let i = 0; i < n; i += 3) {
    const lbl = window16[i].time || `t${i}`;
    ctx.fillText(lbl, xAt(i), padT + plotH + 7);
  }
  if ((n - 1) % 3 !== 0) {
    const lastLbl = window16[n - 1].time || `t${n - 1}`;
    ctx.textAlign = "right";
    ctx.fillText(lastLbl, xAt(n - 1), padT + plotH + 7);
  }

  // Adaptive per-channel scaling bounded below by a sensible floor so small signals stay clear
  const prbVals = window16.map((s) => Number(s.PRBUsageDL));
  const thrVals = window16.map((s) => Number(s.meanThr_DL));
  const ueVals  = window16.map((s) => Number(s.meanUE_DL));

  const maxPRB = Math.max(5.0, ...prbVals) * 1.15;
  const maxThr = Math.max(1.5, ...thrVals) * 1.15;
  const minUE = Math.min(0.8, ...ueVals);
  const maxUE = Math.max(minUE + 0.5, ...ueVals) * 1.08;

  const traces = [
    { vals: prbVals, lo: 0, hi: maxPRB, color: C.red },
    { vals: thrVals, lo: 0, hi: maxThr, color: C.green },
    { vals: ueVals,  lo: minUE, hi: maxUE, color: C.blue },
  ];

  traces.forEach((tr) => {
    const span = Math.max(1e-6, tr.hi - tr.lo);
    ctx.strokeStyle = tr.color;
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    tr.vals.forEach((v, i) => {
      const norm = Math.max(0, Math.min(1, (v - tr.lo) / span));
      const x = xAt(i);
      const y = padT + plotH - norm * plotH;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // Terminal marker at t15 (the causally scored timestamp)
    const lastVal = tr.vals[n - 1];
    const lastNorm = Math.max(0, Math.min(1, (lastVal - tr.lo) / span));
    ctx.fillStyle = tr.color;
    ctx.beginPath();
    ctx.arc(xAt(n - 1), padT + plotH - lastNorm * plotH, 3.2, 0, Math.PI * 2);
    ctx.fill();
  });
}

export function drawProbTrace(canvas, probHistory, threshold = 0.5) {
  if (!canvas) return;
  const { ctx, w, h } = setupHiDpiCanvas(canvas, 760, 118);
  ctx.clearRect(0, 0, w, h);

  const padL = 44, padR = 16, padT = 14, padB = 20;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;

  // Graticule
  ctx.strokeStyle = C.grid;
  ctx.lineWidth = 1;
  ctx.beginPath();
  [0, 0.5, 1].forEach((frac) => {
    const y = Math.round(padT + plotH * frac) + 0.5;
    ctx.moveTo(padL, y);
    ctx.lineTo(w - padR, y);
  });
  for (let c = 0; c <= 6; c++) {
    const x = Math.round(padL + (plotW * c) / 6) + 0.5;
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
  }
  ctx.stroke();

  // Y labels
  ctx.fillStyle = C.muted;
  ctx.font = '9.5px "IBM Plex Mono", monospace';
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("100%", padL - 6, padT);
  ctx.fillText("50%",  padL - 6, padT + plotH / 2);
  ctx.fillText("0%",   padL - 6, padT + plotH);

  // Dashed Amber Threshold Hairline
  const tY = Math.round(padT + plotH * (1 - threshold)) + 0.5;
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = C.amber;
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(padL, tY);
  ctx.lineTo(w - padR, tY);
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = C.amber;
  ctx.font = '10px "IBM Plex Mono", monospace';
  ctx.textAlign = "left";
  ctx.textBaseline = "bottom";
  ctx.fillText(`T = ${threshold.toFixed(2)}`, padL + 6, Math.max(padT + 11, tY - 3));

  const pts = probHistory.slice(-24);
  if (pts.length === 0) return;

  const maxSlots = Math.max(16, pts.length);
  const xAt = (idx) => {
    const offset = maxSlots - pts.length + idx;
    return padL + (offset / (maxSlots - 1)) * plotW;
  };
  const yAt = (p) => padT + plotH * (1 - Math.max(0, Math.min(1, p)));

  // Subtle shaded area under probability curve
  ctx.beginPath();
  pts.forEach((pt, idx) => {
    const x = xAt(idx), y = yAt(pt.pAnom);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.lineTo(xAt(pts.length - 1), padT + plotH);
  ctx.lineTo(xAt(0), padT + plotH);
  ctx.closePath();
  ctx.fillStyle = "rgba(224, 82, 67, 0.10)";
  ctx.fill();

  // Main probability line
  ctx.strokeStyle = C.red;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  pts.forEach((pt, idx) => {
    const x = xAt(idx), y = yAt(pt.pAnom);
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Markers colored by verdict
  pts.forEach((pt, idx) => {
    const x = xAt(idx), y = yAt(pt.pAnom);
    ctx.fillStyle = pt.pAnom >= threshold ? C.red : C.green;
    ctx.beginPath();
    ctx.arc(x, y, idx === pts.length - 1 ? 3.8 : 2.3, 0, Math.PI * 2);
    ctx.fill();
  });

  // Latest percentage callout on right edge
  const latest = pts[pts.length - 1];
  ctx.fillStyle = latest.pAnom >= threshold ? C.red : C.green;
  ctx.textAlign = "right";
  ctx.textBaseline = "bottom";
  ctx.fillText(`${(latest.pAnom * 100).toFixed(1)}%`, w - padR - 4, padT + 11);
}

/* ==========================================================================
   60fps Smooth Interpolating Wrappers (requestAnimationFrame + easeOutCubic)
   ========================================================================== */

const oscState = new WeakMap();
const probState = new WeakMap();

function easeOutCubic(t) {
  return 1 - Math.pow(1 - Math.max(0, Math.min(1, t)), 3);
}

function isReducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/**
 * Smoothly morphs the 3-channel KPI oscilloscope from its previous 16-step window
 * to the new 16-step window at 60fps.
 */
export function animateKpiOscilloscope(canvas, targetWindow16, scaler, duration = 320) {
  if (!canvas || !targetWindow16 || targetWindow16.length === 0) return;

  const prev = oscState.get(canvas);
  if (prev?.rafId) cancelAnimationFrame(prev.rafId);

  if (isReducedMotion() || !prev?.renderedWindow || prev.renderedWindow.length !== targetWindow16.length) {
    const snap = targetWindow16.map((s) => ({ ...s }));
    oscState.set(canvas, { renderedWindow: snap, rafId: null });
    drawKpiOscilloscope(canvas, snap, scaler);
    return;
  }

  const fromWin = prev.renderedWindow.map((s) => ({ ...s }));
  const toWin = targetWindow16.map((s) => ({ ...s }));
  const t0 = performance.now();

  const step = (now) => {
    const p = Math.min(1, (now - t0) / duration);
    const e = easeOutCubic(p);
    const interp = toWin.map((toItem, idx) => {
      const fr = fromWin[idx];
      return {
        ...toItem,
        PRBUsageDL: fr.PRBUsageDL + (toItem.PRBUsageDL - fr.PRBUsageDL) * e,
        meanThr_DL: fr.meanThr_DL + (toItem.meanThr_DL - fr.meanThr_DL) * e,
        meanUE_DL:  fr.meanUE_DL  + (toItem.meanUE_DL  - fr.meanUE_DL)  * e,
      };
    });

    drawKpiOscilloscope(canvas, interp, scaler);
    if (p < 1) {
      oscState.set(canvas, { renderedWindow: interp, rafId: requestAnimationFrame(step) });
    } else {
      oscState.set(canvas, { renderedWindow: toWin, rafId: null });
    }
  };

  oscState.set(canvas, { renderedWindow: fromWin, rafId: requestAnimationFrame(step) });
}

/**
 * Smoothly glides the amber threshold line and animates the newest P(anomaly) point.
 */
export function animateProbTrace(canvas, probHistory, targetThreshold, duration = 260) {
  if (!canvas) return;
  const prev = probState.get(canvas);
  if (prev?.rafId) cancelAnimationFrame(prev.rafId);

  if (isReducedMotion() || !prev) {
    probState.set(canvas, { threshold: targetThreshold, rafId: null });
    drawProbTrace(canvas, probHistory, targetThreshold);
    return;
  }

  const startT = prev.threshold;
  const t0 = performance.now();

  const step = (now) => {
    const p = Math.min(1, (now - t0) / duration);
    const e = easeOutCubic(p);
    const curT = startT + (targetThreshold - startT) * e;
    drawProbTrace(canvas, probHistory, curT);
    if (p < 1) {
      probState.set(canvas, { threshold: curT, rafId: requestAnimationFrame(step) });
    } else {
      probState.set(canvas, { threshold: targetThreshold, rafId: null });
    }
  };

  probState.set(canvas, { threshold: startT, rafId: requestAnimationFrame(step) });
}
