/**
 * Main Workstation Controller — Telecom QoS / GASF Monitor
 * Manages:
 *  - Landing Gate ambient graticule & smooth transition into the 5-tab console
 *  - Shared real dataset / scaler / holdout metrics context from /api/dashboard-data
 *  - Live /health status strip & X-Process-Time-Ms latency tracking
 *  - Accessible keyboard & pointer navigation across sub-dashboards 01..05
 *  - Native <dialog> light-dismiss modal inspector
 */

import { fetchDashboardData, fetchHealth } from "./api.js";

const VIEW_ORDER = ["network", "eda", "gasf", "live", "batch", "evidence"];

const appState = {
  entered: false,
  activeView: "network",
  dashboardData: null,
  health: null,
  mountedViews: new Set(),
  viewControllers: {},
  landingRafId: null,
};

// DOM References
const landingGate = document.getElementById("landing-gate");
const landingCanvas = document.getElementById("landing-bg-canvas");
const startBtn = document.getElementById("start-exploring-btn");
const appShell = document.getElementById("app-shell");
const brandHomeBtn = document.getElementById("brand-home-btn");
const tabButtons = Array.from(document.querySelectorAll(".tab-btn"));
const viewPanels = Array.from(document.querySelectorAll(".view-panel"));

const landingDot = document.getElementById("landing-status-dot");
const landingStatusText = document.getElementById("landing-status-text");
const topDot = document.getElementById("top-status-dot");
const topStatusText = document.getElementById("top-status-text");
const topLatency = document.getElementById("top-latency");

const modalDialog = document.getElementById("modal-dialog");
const modalTitle = document.getElementById("modal-title");
const modalBody = document.getElementById("modal-body");
const modalCloseBtn = document.getElementById("modal-close-btn");

/* ==========================================================================
   Shared Helpers Exposed to Sub-Dashboard Modules (Steps 4-6)
   ========================================================================== */

export function updateTopLatency(ms) {
  if (typeof ms === "number" && Number.isFinite(ms)) {
    topLatency.textContent = `${ms.toFixed(1)} ms`;
  }
}

export function openModal(title, contentNode) {
  modalTitle.textContent = title;
  modalBody.replaceChildren(contentNode);
  modalDialog.showModal();
}

export function closeModal() {
  if (modalDialog.open) {
    modalDialog.close();
  }
}

export function switchView(viewId, payload = null) {
  if (!VIEW_ORDER.includes(viewId)) return;

  const applySwitch = () => {
    const prevCtrl = appState.viewControllers[appState.activeView];
    if (prevCtrl && appState.activeView !== viewId && typeof prevCtrl.onHide === "function") {
      prevCtrl.onHide();
    }

    appState.activeView = viewId;

    tabButtons.forEach((btn) => {
      const active = btn.dataset.view === viewId;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", String(active));
    });

    viewPanels.forEach((panel) => {
      const active = panel.dataset.viewPanel === viewId;
      panel.hidden = !active;
      panel.classList.toggle("is-active", active);
    });

    if (window.location.hash !== `#${viewId}`) {
      history.replaceState(null, "", `#${viewId}`);
    }

    const ctrl = appState.viewControllers[viewId];
    if (ctrl) {
      if (!appState.mountedViews.has(viewId) && appState.dashboardData) {
        ctrl.mount(document.getElementById(`panel-${viewId}`), getAppContext());
        appState.mountedViews.add(viewId);
      }
      if (typeof ctrl.onShow === "function") {
        ctrl.onShow(payload);
      }
    }
  };

  if (typeof document.startViewTransition === "function" && !prefersReducedMotion()) {
    document.startViewTransition(applySwitch);
  } else {
    applySwitch();
  }
}

export function getAppContext() {
  return {
    data: appState.dashboardData,
    switchView,
    updateTopLatency,
    openModal,
    closeModal,
  };
}

function prefersReducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/* ==========================================================================
   Landing Gate Ambient Precision Graticule & Breathing GASF Background
   ========================================================================== */

function startLandingCanvas() {
  if (!landingCanvas) return;
  const ctx = landingCanvas.getContext("2d");
  if (!ctx) return;

  const resize = () => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    landingCanvas.width = Math.floor(window.innerWidth * dpr);
    landingCanvas.height = Math.floor(window.innerHeight * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  };
  resize();
  window.addEventListener("resize", resize);

  const reduced = prefersReducedMotion();
  let t = 0;

  const drawFrame = () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    ctx.clearRect(0, 0, w, h);

    // Calibrated dark-graphite graticule
    const step = 48;
    ctx.strokeStyle = "#1B1E23";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = (w % step) / 2; x < w; x += step) {
      ctx.moveTo(x + 0.5, 0);
      ctx.lineTo(x + 0.5, h);
    }
    for (let y = (h % step) / 2; y < h; y += step) {
      ctx.moveTo(0, y + 0.5);
      ctx.lineTo(w, y + 0.5);
    }
    ctx.stroke();

    // Subtle 3-channel reference oscilloscope traces across lower chassis (Palette B)
    const traces = [
      { color: "rgba(239, 91, 91, 0.22)", freq: 0.008, amp: 24, y: h * 0.22, phase: 0.0 },
      { color: "rgba(20, 184, 166, 0.28)", freq: 0.011, amp: 28, y: h * 0.78, phase: 1.7 },
      { color: "rgba(59, 130, 246, 0.20)", freq: 0.006, amp: 20, y: h * 0.84, phase: 3.1 },
    ];

    traces.forEach((tr) => {
      ctx.strokeStyle = tr.color;
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      for (let x = 0; x <= w; x += 12) {
        const y = tr.y + Math.sin(x * tr.freq + t + tr.phase) * tr.amp
                       + Math.cos(x * tr.freq * 0.45 - t * 0.6) * (tr.amp * 0.35);
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    });

    if (!reduced && !appState.entered) {
      t += 0.008;
      appState.landingRafId = requestAnimationFrame(drawFrame);
    }
  };

  drawFrame();
}

function stopLandingCanvas() {
  if (appState.landingRafId) {
    cancelAnimationFrame(appState.landingRafId);
    appState.landingRafId = null;
  }
}

/* ==========================================================================
   Entry / Exit Transitions Between Landing Gate & Workstation Shell
   ========================================================================== */

function enterConsole(initialView = null) {
  if (appState.entered) return;
  appState.entered = true;
  stopLandingCanvas();

  const targetView = initialView && VIEW_ORDER.includes(initialView)
    ? initialView
    : "network";

  landingGate.classList.add("is-exiting");
  document.body.classList.remove("state-landing");
  appShell.hidden = false;
  switchView(targetView);

  window.setTimeout(() => {
    landingGate.hidden = true;
  }, 290);
}

function returnToLanding() {
  const prevCtrl = appState.viewControllers[appState.activeView];
  if (prevCtrl && typeof prevCtrl.onHide === "function") {
    prevCtrl.onHide();
  }
  appState.entered = false;
  landingGate.hidden = false;
  requestAnimationFrame(() => {
    landingGate.classList.remove("is-exiting");
  });
  document.body.classList.add("state-landing");
  appShell.hidden = true;
  history.replaceState(null, "", window.location.pathname);
  startLandingCanvas();
}

/* ==========================================================================
   Live Health Polling & Real Metadata Hydration
   ========================================================================== */

async function pollHealth() {
  try {
    const { data, serverMs } = await fetchHealth();
    appState.health = data;
    const ready = data.status === "healthy" && data.model_loaded;

    [landingDot, topDot].forEach((dot) => {
      dot.className = `status-dot ${ready ? "is-ready" : "is-degraded"}`;
    });

    const label = ready ? "MODÈLE PRÊT" : "DÉGRADÉ";
    landingStatusText.textContent = label;
    topStatusText.textContent = label;

    if (serverMs !== null && topLatency.textContent === "-- ms") {
      updateTopLatency(serverMs);
    }
  } catch {
    [landingDot, topDot].forEach((dot) => {
      dot.className = "status-dot is-error";
    });
    landingStatusText.textContent = "API HORS LIGNE";
    topStatusText.textContent = "HORS LIGNE";
  }
}

function hydrateLandingSpecs(data) {
  if (!data) return;
  const ov = data.eda?.dataset_overview;
  const split = data.eda?.cell_holdout_split;
  const tm = data.test_metrics;

  if (ov) {
    document.getElementById("gate-spec-rows").textContent = ov.total_rows.toLocaleString();
  }
  if (split) {
    document.getElementById("gate-spec-split").textContent =
      `${split.train.tower_count} / ${split.val.tower_count} / ${split.test.tower_count}`;
  }
  if (tm) {
    document.getElementById("gate-spec-auc").textContent = tm.roc_auc_score.toFixed(4);
  }
}

/**
 * Dynamically imports view modules as they are added in Steps 4–6 so the shell
 * boots cleanly at every milestone without hard import errors.
 */
async function loadAvailableModules() {
  const registry = [
    ["network", "./networkView.js"],
    ["eda", "./edaView.js"],
    ["gasf", "./gasfLab.js"],
    ["live", "./liveMonitor.js"],
    ["batch", "./batchSweep.js"],
    ["evidence", "./modelEvidence.js"],
  ];

  await Promise.all(
    registry.map(async ([key, modPath]) => {
      try {
        const mod = await import(modPath);
        if (mod && typeof mod.mount === "function") {
          appState.viewControllers[key] = mod;
        }
      } catch {
        // Module not yet built (upcoming build step)
      }
    })
  );
}

/* ==========================================================================
   Event Wiring & Bootstrap
   ========================================================================== */

startBtn.addEventListener("click", () => enterConsole("network"));
brandHomeBtn.addEventListener("click", returnToLanding);

tabButtons.forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});

// Keyboard shortcuts: Enter on Landing Gate, 1-6 for tabs in Console
window.addEventListener("keydown", (e) => {
  if (modalDialog.open) return;

  if (!appState.entered) {
    if (e.key === "Enter") {
      e.preventDefault();
      enterConsole("network");
    }
    return;
  }

  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;

  const numIdx = Number(e.key) - 1;
  if (numIdx >= 0 && numIdx < VIEW_ORDER.length) {
    switchView(VIEW_ORDER[numIdx]);
  }
});

// Native <dialog> light-dismiss on backdrop click + close button
modalCloseBtn.addEventListener("click", closeModal);
modalDialog.addEventListener("click", (e) => {
  if (e.target === modalDialog) closeModal();
});

async function init() {
  startLandingCanvas();
  pollHealth();
  window.setInterval(pollHealth, 15000);

  try {
    const { data, serverMs } = await fetchDashboardData();
    appState.dashboardData = data;
    hydrateLandingSpecs(data);
    if (serverMs !== null) updateTopLatency(serverMs);
  } catch (err) {
    console.error("[Dashboard Init] Failed to load /api/dashboard-data:", err);
  }

  await loadAvailableModules();

  // Support direct deep-links like /ui/#live
  const hashView = window.location.hash.replace("#", "");
  if (VIEW_ORDER.includes(hashView)) {
    enterConsole(hashView);
  }
}

init();
