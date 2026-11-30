/**
 * Exact Browser-Side Mathematical Mirror of ml/inference.py:
 *  1. MinMaxScaler([-1, 1]) using true training bounds (scaler.joblib)
 *  2. Safety clamp to [-1 + 1e-7, 1 - 1e-7] preventing arccos NaN
 *  3. Polar encoding: phi_i = arccos(x_i), r_i = (i + 1) / N
 *  4. Gramian Angular Summation Field: G[i, j] = cos(phi_i + phi_j)
 *  5. 3-Channel RGB uint8 mapping: [-1, 1] -> [0, 255]
 */

export const KPI_KEYS = ["PRBUsageDL", "meanThr_DL", "meanUE_DL"];

export const CHANNEL_META = [
  { key: "PRBUsageDL", short: "PRB%", label: "PRBUsageDL", unit: "%", color: "#EF5B5B", name: "RED" },
  { key: "meanThr_DL", short: "THR",  label: "meanThr_DL", unit: "Mbps", color: "#14B8A6", name: "GREEN" },
  { key: "meanUE_DL",  short: "UE",   label: "meanUE_DL",  unit: "UEs", color: "#3B82F6", name: "BLUE" },
];

const CLAMP_EPS = 1e-7;

export function clampVal(v, minV, maxV) {
  return Math.max(minV, Math.min(maxV, v));
}

export function scaleSeries1D(rawValues, dataMin, dataMax) {
  const denom = dataMax - dataMin;
  return rawValues.map((v) => {
    const norm01 = denom > 0 ? (v - dataMin) / denom : 0;
    const scaled = norm01 * 2.0 - 1.0;
    return clampVal(scaled, -1.0 + CLAMP_EPS, 1.0 - CLAMP_EPS);
  });
}

export function computeGasfChannel(scaled1D) {
  const n = scaled1D.length;
  const phi = new Array(n);
  const radii = new Array(n);
  for (let i = 0; i < n; i++) {
    const c = clampVal(scaled1D[i], -1.0 + CLAMP_EPS, 1.0 - CLAMP_EPS);
    phi[i] = Math.acos(c);
    radii[i] = (i + 1) / n;
  }

  const matrix = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      matrix[i][j] = Math.cos(phi[i] + phi[j]);
    }
  }
  return { scaled: scaled1D, phi, radii, matrix };
}

export function computeGasfAll(window16, scaler) {
  const dataMin = scaler?.data_min || [0, 0, 0];
  const dataMax = scaler?.data_max || [36.479, 19.601, 3.0354];

  const channels = KPI_KEYS.map((key, idx) => {
    const raw = window16.map((step) => Number(step[key] ?? 0));
    const scaled = scaleSeries1D(raw, dataMin[idx], dataMax[idx]);
    return {
      ...CHANNEL_META[idx],
      raw,
      ...computeGasfChannel(scaled),
    };
  });

  const n = window16.length;
  const rgbBytes = new Uint8ClampedArray(n * n * 4);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const p = (i * n + j) * 4;
      rgbBytes[p]     = Math.round(clampVal((channels[0].matrix[i][j] + 1) * 0.5 * 255, 0, 255));
      rgbBytes[p + 1] = Math.round(clampVal((channels[1].matrix[i][j] + 1) * 0.5 * 255, 0, 255));
      rgbBytes[p + 2] = Math.round(clampVal((channels[2].matrix[i][j] + 1) * 0.5 * 255, 0, 255));
      rgbBytes[p + 3] = 255;
    }
  }

  return { n, channels, rgbBytes };
}

/**
 * Renders a GASF matrix onto an HTML5 Canvas.
 * @param {HTMLCanvasElement} canvas
 * @param {object} gasf - result of computeGasfAll()
 * @param {object} opts - { mode: 'rgb'|'r'|'g'|'b', smooth: false, revealCount: 16, hoverCell: {i,j}|null, showGrid: false }
 */
export function renderGasfCanvas(canvas, gasf, opts = {}) {
  const {
    mode = "rgb",
    smooth = false,
    revealCount = gasf.n,
    hoverCell = null,
    showGrid = false,
    activeStep = null,
  } = opts;

  const n = gasf.n;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  // Build n x n offscreen ImageData
  const off = document.createElement("canvas");
  off.width = n;
  off.height = n;
  const offCtx = off.getContext("2d");
  const imgData = offCtx.createImageData(n, n);
  const buf = imgData.data;

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const idx = (i * n + j) * 4;
      if (i >= revealCount || j >= revealCount) {
        buf[idx] = 20;
        buf[idx + 1] = 21;
        buf[idx + 2] = 24;
        buf[idx + 3] = 255;
        continue;
      }

      if (mode === "rgb") {
        buf[idx]     = gasf.rgbBytes[idx];
        buf[idx + 1] = gasf.rgbBytes[idx + 1];
        buf[idx + 2] = gasf.rgbBytes[idx + 2];
        buf[idx + 3] = 255;
      } else {
        const chIdx = mode === "r" ? 0 : mode === "g" ? 1 : 2;
        const val01 = clampVal((gasf.channels[chIdx].matrix[i][j] + 1) * 0.5, 0, 1);
        // Dark graphite base -> semantic channel tint
        if (chIdx === 0) {
          buf[idx]     = Math.round(24 + val01 * 212);
          buf[idx + 1] = Math.round(20 + val01 * 68);
          buf[idx + 2] = Math.round(22 + val01 * 52);
        } else if (chIdx === 1) {
          buf[idx]     = Math.round(18 + val01 * 48);
          buf[idx + 1] = Math.round(26 + val01 * 172);
          buf[idx + 2] = Math.round(22 + val01 * 96);
        } else {
          buf[idx]     = Math.round(18 + val01 * 64);
          buf[idx + 1] = Math.round(24 + val01 * 130);
          buf[idx + 2] = Math.round(32 + val01 * 208);
        }
        buf[idx + 3] = 255;
      }
    }
  }
  offCtx.putImageData(imgData, 0, 0);

  ctx.imageSmoothingEnabled = Boolean(smooth);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(off, 0, 0, w, h);

  const cellW = w / n;
  const cellH = h / n;

  if (showGrid) {
    ctx.strokeStyle = "rgba(17, 18, 20, 0.35)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let k = 1; k < n; k++) {
      const gx = Math.round(k * cellW) + 0.5;
      const gy = Math.round(k * cellH) + 0.5;
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, h);
      ctx.moveTo(0, gy);
      ctx.lineTo(w, gy);
    }
    ctx.stroke();
  }

  // Highlight active animation frontier row/col
  if (activeStep !== null && activeStep >= 0 && activeStep < n) {
    ctx.strokeStyle = "rgba(236, 234, 228, 0.55)";
    ctx.lineWidth = 1;
    ctx.strokeRect(0.5, activeStep * cellH + 0.5, (activeStep + 1) * cellW - 1, cellH - 1);
    ctx.strokeRect(activeStep * cellW + 0.5, 0.5, cellW - 1, (activeStep + 1) * cellH - 1);
  }

  // Highlight hovered pixel (i, j) with crisp crosshair
  if (hoverCell && hoverCell.i >= 0 && hoverCell.i < n && hoverCell.j >= 0 && hoverCell.j < n) {
    const { i, j } = hoverCell;
    ctx.fillStyle = "rgba(236, 234, 228, 0.08)";
    ctx.fillRect(0, i * cellH, w, cellH);
    ctx.fillRect(j * cellW, 0, cellW, h);

    ctx.strokeStyle = "#ECEAE4";
    ctx.lineWidth = 2;
    ctx.strokeRect(j * cellW + 1, i * cellH + 1, cellW - 2, cellH - 2);
  }
}
