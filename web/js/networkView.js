/**
 * Sub-Dashboard 1: NETWORK & SIGNAL — Interactive 4G LTE Cell Tower Sandbox
 *   - Concept A: Matte Steel-Obsidian interactive 4G LTE Base Station (eNodeB)
 *     radiating 60fps animated RF arcs and downlink data packets to active UEs.
 *   - Interactive scenario presets (Normal / Evening Peak / Congestion Outage)
 *     and smooth real-time sliders (Users, Cell Load, Signal Noise/Fault).
 *   - Click-to-Explain KPI Drawer: clicking any of the 3 KPI cards (or canvas
 *     callouts) spotlights that physical element on the tower and reveals a
 *     plain-English explanation, real dataset example, and one-click simulation.
 */

const C = {
  red: "#EF5B5B",
  teal: "#14B8A6",
  green: "#10B981",
  blue: "#3B82F6",
  amber: "#EAB308",
  ink: "#E9EDF2",
  secondary: "#8E9BAA",
  dim: "#5E6B7A",
  chassis: "#0F1317",
  grid: "#1A212A",
  gridMajor: "#252E39",
};

const SCENARIOS = {
  normal: {
    id: "normal",
    label: "TRAFIC NORMAL",
    users: 3.1,
    load: 18.4,
    fault: 6,
    note: "Antenne 4G saine (comme 8ALTE) : créneaux radio disponibles et paquets Downlink fluides.",
  },
  peak: {
    id: "peak",
    label: "PIC DU SOIR",
    users: 6.2,
    load: 36.0,
    fault: 22,
    note: "Heure de pointe (19h30) : plus d'utilisateurs partagent la cellule, la charge radio monte.",
  },
  outage: {
    id: "outage",
    label: "PANNE / CONGESTION",
    users: 8.6,
    load: 54.5,
    fault: 78,
    note: "Congestion / défaut RF (comme l'antenne inédite 9ALTE) : saturation PRB et chute du débit.",
  },
};

let appCtx = null;
let rootEl = null;
let rafId = null;
let isVisible = false;

// Target slider state vs smoothly interpolated display state (for 60fps morphing)
const targetState = {
  users: SCENARIOS.normal.users,
  load: SCENARIOS.normal.load,
  fault: SCENARIOS.normal.fault,
};

const liveState = {
  users: SCENARIOS.normal.users,
  load: SCENARIOS.normal.load,
  fault: SCENARIOS.normal.fault,
  thr: 4.82,
  phase: 0,
  packetOffset: 0,
  sparkHistory: [],
  sparkTick: 0,
};

let activeScenario = "normal";
let selectedKpi = null; // null | "PRBUsageDL" | "meanThr_DL" | "meanUE_DL"
let hoveredCallout = null;
let calloutHitboxes = [];

function prefersReducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

/**
 * Physically grounded 4G downlink throughput estimate (Mbps) from UE count,
 * PRB load, and RF interference/fault level.
 */
function computeThroughput(users, load, fault) {
  const baseCapacity = 6.2;
  const congestionDrag = Math.max(0.18, 1 - (load / 88) * 0.58);
  const sharingDrag = Math.max(0.28, 1 - Math.max(0, users - 2.2) * 0.055);
  const faultDrag = Math.max(0.08, 1 - Math.pow(fault / 100, 1.35) * 0.88);
  const raw = baseCapacity * congestionDrag * sharingDrag * faultDrag;
  return Math.max(0.12, Math.min(7.5, raw));
}

function getSignalStatus(load, fault, thr) {
  if (fault >= 52 || (load >= 46 && thr < 1.1)) {
    return {
      key: "outage",
      label: "RISQUE ANOMALIE / CONGESTION",
      color: C.red,
      rgb: "239, 91, 91",
    };
  }
  if (fault >= 20 || load >= 32 || thr < 2.1) {
    return {
      key: "strained",
      label: "CHARGE ÉLEVÉE / HEURE DE POINTE",
      color: C.amber,
      rgb: "234, 179, 8",
    };
  }
  return {
    key: "healthy",
    label: "SIGNAL SAIN",
    color: C.teal,
    rgb: "20, 184, 166",
  };
}

function getKpiGuide(kpiKey) {
  const dist = appCtx?.data?.eda?.kpi_distributions?.[kpiKey];
  const normMed = dist ? dist.normal.median : null;
  const anomMed = dist ? dist.anomaly.median : null;
  const anomP90 = dist ? dist.anomaly.p90 : null;

  const guides = {
    PRBUsageDL: {
      key: "PRBUsageDL",
      title: "PRBUsageDL — OCCUPATION DES RESSOURCES RADIO (DOWNLINK)",
      channel: "CANAL ROUGE (R) · ENTRÉE GASF #1",
      color: C.red,
      badgeClass: "chan-r",
      analogy: "Voies d'autoroute occupées",
      what:
        "En 4G LTE, une antenne découpe son spectre radio en petits blocs temps-fréquence appelés Physical Resource Blocks (PRB). PRBUsageDL mesure le pourcentage de ces créneaux radio utilisés pour envoyer des données vers les téléphones.",
      example:
        `Imaginez une autoroute à 10 voies : à 03h00, une antenne calme comme 8ALTE n'utilise que ~5–12% de ses voies et le trafic est fluide. Lors d'une congestion sur 9ALTE, le PRB dépasse 40–55% car l'antenne sature en retransmissions.` +
        (normMed !== null
          ? ` Dans notre dataset réel (36 904 lignes), la médiane normale est de ${normMed}% contre un p90 en anomalie à ${anomP90}%.`
          : ""),
      aiRole:
        "Encodé dans le canal Rouge (R) de l'image GASF 16×16. Un pic prolongé de PRB combiné à une chute de débit forme des bandes diagonales nettes que ResNet-18 identifie comme anomalie.",
      demoLabel: "SIMULER UNE SATURATION PRB SUR L'ANTENNE →",
      demoPreset: { users: 7.4, load: 53.0, fault: 64, scenario: "outage" },
    },
    meanThr_DL: {
      key: "meanThr_DL",
      title: "meanThr_DL — DÉBIT MOYEN DESCENDANT (MBPS)",
      channel: "CANAL VERT (G) · ENTRÉE GASF #2",
      color: C.teal,
      badgeClass: "chan-g",
      analogy: "Vitesse des voitures sur l'autoroute",
      what:
        "meanThr_DL (Mean Downlink Throughput) mesure la vitesse réelle en mégabits par seconde (Mbps) reçue par les appareils sur chaque fenêtre de 15 minutes — c'est ce que l'utilisateur ressent entre navigation fluide et coupure.",
      example:
        `Sur une antenne saine, les utilisateurs reçoivent ~2,5–5,0 Mbps (vidéo HD fluide et paquets rapides). En cas d'interférence RF ou de panne, le débit chute sous 0,4 Mbps : les pages bloquent et la vidéo charge en boucle.` +
        (normMed !== null
          ? ` Médiane réelle du dataset : ${normMed} Mbps (normal) contre ${anomMed} Mbps (anomalie).`
          : ""),
      aiRole:
        "Encodé dans le canal Vert (G) de l'image GASF. Croiser PRBUsageDL (Rouge) et meanThr_DL (Vert) permet à ResNet-18 de distinguer une forte affluence saine d'une véritable dégradation QoS.",
      demoLabel: "SIMULER UNE CHUTE DE DÉBIT SUR L'ANTENNE →",
      demoPreset: { users: 5.5, load: 44.0, fault: 84, scenario: "outage" },
    },
    meanUE_DL: {
      key: "meanUE_DL",
      title: "meanUE_DL — UTILISATEURS ACTIFS SIMULTANÉS (UE)",
      channel: "CANAL BLEU (B) · ENTRÉE GASF #3",
      color: C.blue,
      badgeClass: "chan-b",
      analogy: "Nombre de voitures sur l'autoroute",
      what:
        "En télécoms, UE (User Equipment) désigne tout smartphone, modem ou objet connecté. meanUE_DL indique le nombre moyen d'appareils qui téléchargent simultanément sur la cellule.",
      example:
        `Un secteur calme dessert typiquement 2 à 3 appareils actifs simultanés. À l'heure de pointe du soir (19h30) ou lors d'un afflux local, 7 à 9+ appareils se partagent en même temps les mêmes créneaux radio de l'antenne.` +
        (normMed !== null
          ? ` Médiane réelle du dataset : ${normMed} UE (normal) contre un p90 en anomalie à ${anomP90} UE.`
          : ""),
      aiRole:
        "Encodé dans le canal Bleu (B) de l'image GASF. Il apporte le contexte clé : un PRB élevé avec peu d'UE signale un défaut matériel RF, tandis qu'un PRB élevé avec beaucoup d'UE indique une surcharge de capacité.",
      demoLabel: "SIMULER UN PIC D'AFFLUENCE SUR L'ANTENNE →",
      demoPreset: { users: 9.2, load: 41.5, fault: 28, scenario: "peak" },
    },
  };

  return guides[kpiKey] || null;
}

export function mount(container, ctx) {
  appCtx = ctx;
  rootEl = container;

  // Seed initial mini sparkline history
  liveState.thr = computeThroughput(targetState.users, targetState.load, targetState.fault);
  liveState.sparkHistory = Array.from({ length: 32 }, (_, idx) => {
    return liveState.thr + Math.sin(idx * 0.45) * 0.14;
  });

  container.innerHTML = `
    <div class="stack">
      <!-- TOP SANDBOX HEADER BAR -->
      <div class="net-hero-bar">
        <div class="net-hero-title-wrap">
          <span class="net-hero-title">FONCTIONNEMENT D'UNE ANTENNE 4G LTE — SIMULATEUR DE SIGNAL EN DIRECT</span>
          <span class="net-hero-sub">Déplacez les curseurs, changez de scénario ou <strong>cliquez sur un KPI</strong> pour comprendre son rôle avec un exemple concret.</span>
        </div>
        <div class="net-scenario-row" id="net-scenario-row" role="group" aria-label="Scénarios de trafic antenne">
          <button type="button" class="net-scen-btn is-active" data-scenario="normal">TRAFIC NORMAL</button>
          <button type="button" class="net-scen-btn" data-scenario="peak">PIC DU SOIR</button>
          <button type="button" class="net-scen-btn is-danger" data-scenario="outage">PANNE / CONGESTION</button>
        </div>
      </div>

      <!-- MAIN 2-COLUMN WORKSPACE: INTERACTIVE TOWER CANVAS (LEFT) + CLICKABLE KPI CARDS (RIGHT) -->
      <div class="net-main-grid">
        <!-- LEFT: INTERACTIVE 4G LTE TOWER & SIGNAL SANDBOX -->
        <section class="well net-canvas-well">
          <div class="well-header">
            <span class="well-title">SECTEUR RADIO 4G LTE DOWNLINK EN DIRECT (eNodeB &rarr; UEs)</span>
            <span class="mono net-status-badge" id="net-signal-badge">SIGNAL SAIN</span>
          </div>

          <div class="net-canvas-stage">
            <canvas id="net-tower-canvas" aria-label="Antenne 4G LTE interactive émettant des ondes radio vers les utilisateurs connectés"></canvas>
          </div>

          <!-- BOTTOM SLIDER CONTROLS -->
          <div class="net-controls-rail">
            <div class="net-slider-group">
              <div class="net-slider-head">
                <label for="net-slider-users" class="net-slider-label">
                  <span class="net-dot" style="background:#3B82F6"></span>
                  UTILISATEURS <span class="mono muted">(meanUE_DL)</span>
                </label>
                <span class="mono net-slider-val" id="net-val-users-ctrl">3.10</span>
              </div>
              <input id="net-slider-users" class="net-range range-blue" type="range" min="1.0" max="10.0" step="0.1" value="3.1" />
            </div>

            <div class="net-slider-group">
              <div class="net-slider-head">
                <label for="net-slider-load" class="net-slider-label">
                  <span class="net-dot" style="background:#14B8A6"></span>
                  CHARGE RADIO <span class="mono muted">(PRBUsageDL %)</span>
                </label>
                <span class="mono net-slider-val" id="net-val-load-ctrl">18.4%</span>
              </div>
              <input id="net-slider-load" class="net-range range-teal" type="range" min="2.0" max="60.0" step="0.5" value="18.4" />
            </div>

            <div class="net-slider-group">
              <div class="net-slider-head">
                <label for="net-slider-fault" class="net-slider-label">
                  <span class="net-dot" style="background:#EF5B5B"></span>
                  BRUIT SIGNAL / DÉFAUT RF
                </label>
                <span class="mono net-slider-val" id="net-val-fault-ctrl">6%</span>
              </div>
              <input id="net-slider-fault" class="net-range range-red" type="range" min="0" max="100" step="1" value="6" />
            </div>
          </div>
        </section>

        <!-- RIGHT: 3 CLICKABLE KPI CARDS + PIPELINE BRIDGE -->
        <aside class="net-kpi-col" aria-label="Indicateurs KPI Downlink">
          <button type="button" class="net-kpi-card card-red" data-kpi="PRBUsageDL" aria-expanded="false">
            <div class="net-kpi-card-top">
              <span class="net-kpi-title">1. PRBUsageDL (CAPACITÉ RADIO)</span>
              <span class="net-kpi-hint mono">EXPLIQUER ?</span>
            </div>
            <p class="net-kpi-desc">Part des créneaux de fréquence radio (PRB) actuellement occupés par les transmissions.</p>
            <div class="net-kpi-meter-row">
              <div class="net-bar-track">
                <div class="net-bar-fill" id="net-card-prb-bar" style="width: 30%;"></div>
              </div>
              <span class="net-kpi-num mono" id="net-card-prb-val">18.4%</span>
            </div>
          </button>

          <button type="button" class="net-kpi-card card-teal" data-kpi="meanThr_DL" aria-expanded="false">
            <div class="net-kpi-card-top">
              <span class="net-kpi-title">2. meanThr_DL (DÉBIT DOWNLINK)</span>
              <span class="net-kpi-hint mono">EXPLIQUER ?</span>
            </div>
            <p class="net-kpi-desc">Vitesse moyenne en mégabits/s (Mbps) délivrée par l'antenne aux appareils connectés.</p>
            <div class="net-kpi-spark-row">
              <div class="net-spark-wrap">
                <canvas id="net-thr-spark" aria-hidden="true"></canvas>
              </div>
              <span class="net-kpi-num mono" id="net-card-thr-val">4.82 Mbps</span>
            </div>
          </button>

          <button type="button" class="net-kpi-card card-blue" data-kpi="meanUE_DL" aria-expanded="false">
            <div class="net-kpi-card-top">
              <span class="net-kpi-title">3. meanUE_DL (UTILISATEURS ACTIFS)</span>
              <span class="net-kpi-hint mono">EXPLIQUER ?</span>
            </div>
            <p class="net-kpi-desc">Nombre d'appareils (UE) connectés simultanément partageant la bande passante.</p>
            <div class="net-kpi-ue-row">
              <div class="net-ue-glyphs" id="net-card-ue-glyphs" aria-hidden="true"></div>
              <span class="net-kpi-num mono" id="net-card-ue-val">3.10 UE</span>
            </div>
          </button>

          <!-- ACTION BRIDGE INTO GASF LAB / LIVE MONITOR -->
          <div class="net-bridge-card">
            <div class="net-bridge-copy">
              <span class="mono net-bridge-top">16 PAS DE 15 MIN = IMAGE GASF 4H</span>
              <span class="muted net-bridge-sub">33 antennes 4G réelles &rarr; détecteur ResNet-18</span>
            </div>
            <button type="button" class="btn-solid" id="net-goto-gasf-btn">VOIR L'ENCODAGE IA &rarr;</button>
          </div>
        </aside>
      </div>

      <!-- CLICK-TO-EXPLAIN KPI DRAWER (REVEALS ON KPI CLICK) -->
      <section class="well net-explainer-panel" id="net-explainer-panel" hidden aria-live="polite">
        <div class="well-header net-explainer-head">
          <div class="btn-row">
            <span class="chan-badge" id="net-exp-badge">CH-R</span>
            <span class="well-title" id="net-exp-title">EXPLICATION DU KPI</span>
          </div>
          <div class="btn-row">
            <div class="segmented" id="net-exp-switcher">
              <button type="button" data-exp-kpi="PRBUsageDL">PRBUsageDL</button>
              <button type="button" data-exp-kpi="meanThr_DL">meanThr_DL</button>
              <button type="button" data-exp-kpi="meanUE_DL">meanUE_DL</button>
            </div>
            <button type="button" class="btn-outline btn-xs mono" id="net-exp-close-btn">FERMER &times;</button>
          </div>
        </div>
        <div class="well-body net-explainer-grid">
          <div class="net-exp-col">
            <span class="micro-label">QU'EST-CE QUE C'EST ? &middot; ANALOGIE : <span id="net-exp-analogy" style="color:var(--ink-primary)"></span></span>
            <p class="net-exp-text" id="net-exp-what"></p>
          </div>
          <div class="net-exp-col">
            <span class="micro-label">EXEMPLE CONCRET &amp; CHIFFRES DU DATASET</span>
            <p class="net-exp-text" id="net-exp-example"></p>
          </div>
          <div class="net-exp-col net-exp-col-action">
            <span class="micro-label">COMMENT RESNET-18 L'UTILISE</span>
            <p class="net-exp-text" id="net-exp-ai"></p>
            <div class="net-exp-actions">
              <button type="button" class="btn-outline" id="net-exp-demo-btn">TESTER CET EXEMPLE SUR L'ANTENNE &rarr;</button>
            </div>
          </div>
        </div>
      </section>
    </div>
  `;

  bindEvents(container);
  syncSliderUI(container);
  updateCardsUI(container);
}

export function onShow() {
  isVisible = true;
  startLoop();
}

export function onHide() {
  isVisible = false;
  stopLoop();
}

function bindEvents(container) {
  // Scenario presets
  container.querySelectorAll(".net-scen-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      applyScenario(container, btn.dataset.scenario);
    });
  });

  // Sliders
  const sUsers = container.querySelector("#net-slider-users");
  const sLoad = container.querySelector("#net-slider-load");
  const sFault = container.querySelector("#net-slider-fault");

  const onSliderChange = () => {
    targetState.users = Number(sUsers.value);
    targetState.load = Number(sLoad.value);
    targetState.fault = Number(sFault.value);
    activeScenario = "custom";
    container.querySelectorAll(".net-scen-btn").forEach((b) => b.classList.remove("is-active"));
    syncSliderUI(container);
  };

  [sUsers, sLoad, sFault].forEach((el) => el.addEventListener("input", onSliderChange));

  // Clickable KPI Cards (open / toggle explanation drawer)
  container.querySelectorAll(".net-kpi-card").forEach((card) => {
    card.addEventListener("click", () => {
      const kpi = card.dataset.kpi;
      if (selectedKpi === kpi) {
        closeExplainer(container);
      } else {
        openExplainer(container, kpi);
      }
    });
  });

  // Explainer internal switcher & close
  container.querySelectorAll("#net-exp-switcher button").forEach((btn) => {
    btn.addEventListener("click", () => openExplainer(container, btn.dataset.expKpi));
  });

  container.querySelector("#net-exp-close-btn").addEventListener("click", () => {
    closeExplainer(container);
  });

  container.querySelector("#net-exp-demo-btn").addEventListener("click", () => {
    const guide = getKpiGuide(selectedKpi);
    if (!guide) return;
    const p = guide.demoPreset;
    targetState.users = p.users;
    targetState.load = p.load;
    targetState.fault = p.fault;
    activeScenario = p.scenario;
    container.querySelectorAll(".net-scen-btn").forEach((b) => {
      b.classList.toggle("is-active", b.dataset.scenario === p.scenario);
    });
    syncSliderUI(container);
  });

  // Pipeline Bridge CTA -> Jump to GASF Lab
  container.querySelector("#net-goto-gasf-btn").addEventListener("click", () => {
    appCtx.switchView("gasf");
  });

  // Interactive Canvas Click / Hover on Callout Labels
  const canvas = container.querySelector("#net-tower-canvas");
  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const hit = calloutHitboxes.find(
      (b) => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h
    );
    hoveredCallout = hit ? hit.kpi : null;
    canvas.style.cursor = hit ? "pointer" : "default";
  });

  canvas.addEventListener("mouseleave", () => {
    hoveredCallout = null;
    canvas.style.cursor = "default";
  });

  canvas.addEventListener("click", (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const hit = calloutHitboxes.find(
      (b) => mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h
    );
    if (hit) {
      openExplainer(container, hit.kpi);
    }
  });
}

function applyScenario(container, scenId) {
  const sc = SCENARIOS[scenId];
  if (!sc) return;
  activeScenario = scenId;
  targetState.users = sc.users;
  targetState.load = sc.load;
  targetState.fault = sc.fault;
  container.querySelectorAll(".net-scen-btn").forEach((b) => {
    b.classList.toggle("is-active", b.dataset.scenario === scenId);
  });
  syncSliderUI(container);
}

function syncSliderUI(container) {
  container.querySelector("#net-slider-users").value = targetState.users.toFixed(1);
  container.querySelector("#net-slider-load").value = targetState.load.toFixed(1);
  container.querySelector("#net-slider-fault").value = String(Math.round(targetState.fault));

  container.querySelector("#net-val-users-ctrl").textContent = `${targetState.users.toFixed(2)} UEs`;
  container.querySelector("#net-val-load-ctrl").textContent = `${targetState.load.toFixed(1)}%`;
  container.querySelector("#net-val-fault-ctrl").textContent = `${Math.round(targetState.fault)}%`;
}

function openExplainer(container, kpiKey) {
  const guide = getKpiGuide(kpiKey);
  if (!guide) return;
  selectedKpi = kpiKey;

  // Highlight active KPI card
  container.querySelectorAll(".net-kpi-card").forEach((card) => {
    const active = card.dataset.kpi === kpiKey;
    card.classList.toggle("is-selected", active);
    card.setAttribute("aria-expanded", String(active));
  });

  // Update switcher buttons
  container.querySelectorAll("#net-exp-switcher button").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.expKpi === kpiKey);
  });

  // Populate explainer content
  const panel = container.querySelector("#net-explainer-panel");
  const badge = container.querySelector("#net-exp-badge");
  badge.className = `chan-badge ${guide.badgeClass}`;
  badge.textContent = guide.channel;

  container.querySelector("#net-exp-title").textContent = guide.title;
  container.querySelector("#net-exp-analogy").textContent = guide.analogy.toUpperCase();
  container.querySelector("#net-exp-what").textContent = guide.what;
  container.querySelector("#net-exp-example").textContent = guide.example;
  container.querySelector("#net-exp-ai").textContent = guide.aiRole;
  container.querySelector("#net-exp-demo-btn").textContent = guide.demoLabel;

  const wasHidden = panel.hidden;
  panel.hidden = false;
  panel.style.borderTopColor = guide.color;

  if (wasHidden) {
    panel.classList.remove("is-open");
    void panel.offsetWidth;
    panel.classList.add("is-open");
    panel.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "nearest" });
  }
}

function closeExplainer(container) {
  selectedKpi = null;
  container.querySelectorAll(".net-kpi-card").forEach((card) => {
    card.classList.remove("is-selected");
    card.setAttribute("aria-expanded", "false");
  });
  const panel = container.querySelector("#net-explainer-panel");
  panel.hidden = true;
  panel.classList.remove("is-open");
}

function updateCardsUI(container) {
  const status = getSignalStatus(liveState.load, liveState.fault, liveState.thr);

  const badge = container.querySelector("#net-signal-badge");
  if (badge) {
    badge.textContent = status.label;
    badge.style.color = status.color;
    badge.style.borderColor = `rgba(${status.rgb}, 0.45)`;
    badge.style.background = `rgba(${status.rgb}, 0.12)`;
  }

  // Card 1: PRB
  const prbPct = Math.min(100, (liveState.load / 60) * 100);
  const prbBar = container.querySelector("#net-card-prb-bar");
  if (prbBar) {
    prbBar.style.width = `${prbPct.toFixed(1)}%`;
    prbBar.style.background =
      liveState.load >= 42 ? C.red : liveState.load >= 28 ? C.amber : C.teal;
  }
  const prbVal = container.querySelector("#net-card-prb-val");
  if (prbVal) prbVal.textContent = `${liveState.load.toFixed(1)}%`;

  // Card 2: Throughput
  const thrVal = container.querySelector("#net-card-thr-val");
  if (thrVal) thrVal.textContent = `${liveState.thr.toFixed(2)} Mbps`;

  // Card 3: Active Users glyphs
  const ueCount = Math.max(1, Math.min(10, Math.round(liveState.users)));
  const ueVal = container.querySelector("#net-card-ue-val");
  if (ueVal) ueVal.textContent = `${liveState.users.toFixed(2)} UEs`;

  const glyphs = container.querySelector("#net-card-ue-glyphs");
  if (glyphs && Number(glyphs.dataset.count) !== ueCount) {
    glyphs.dataset.count = String(ueCount);
    glyphs.innerHTML = Array.from({ length: 10 }, (_, idx) => {
      const on = idx < ueCount;
      return `<span class="net-ue-pill ${on ? "is-on" : ""}"></span>`;
    }).join("");
  }
}

/* ==========================================================================
   60fps Animation Loop (Interactive Tower Canvas + Live Throughput Sparkline)
   ========================================================================== */

function startLoop() {
  if (rafId) cancelAnimationFrame(rafId);
  let lastTs = performance.now();

  const tick = (now) => {
    if (!isVisible || !rootEl) {
      rafId = null;
      return;
    }

    const dt = Math.min(0.05, (now - lastTs) / 1000);
    lastTs = now;

    // Smooth exponential ease toward slider targets
    const ease = prefersReducedMotion() ? 1 : 1 - Math.exp(-9 * dt);
    liveState.users += (targetState.users - liveState.users) * ease;
    liveState.load += (targetState.load - liveState.load) * ease;
    liveState.fault += (targetState.fault - liveState.fault) * ease;

    const targetThr = computeThroughput(liveState.users, liveState.load, liveState.fault);
    liveState.thr += (targetThr - liveState.thr) * ease;

    if (!prefersReducedMotion()) {
      const waveSpeed = 1.05 + (liveState.load / 60) * 0.7;
      liveState.phase = (liveState.phase + dt * waveSpeed) % 1000;

      // Faster packets when throughput is high; sluggish during outage
      const packetSpeed = 0.18 + (liveState.thr / 6.2) * 0.62;
      liveState.packetOffset = (liveState.packetOffset + dt * packetSpeed) % 1;
    }

    // Update throughput sparkline every ~160ms
    liveState.sparkTick += dt;
    if (liveState.sparkTick >= 0.16) {
      liveState.sparkTick = 0;
      const jitter = (Math.sin(now * 0.004) * 0.08 + Math.cos(now * 0.009) * 0.05) * (1 + liveState.fault / 120);
      liveState.sparkHistory.push(Math.max(0.08, liveState.thr + jitter));
      if (liveState.sparkHistory.length > 34) liveState.sparkHistory.shift();
    }

    updateCardsUI(rootEl);
    drawTowerCanvas(rootEl);
    drawThroughputSparkline(rootEl);

    rafId = requestAnimationFrame(tick);
  };

  rafId = requestAnimationFrame(tick);
}

function stopLoop() {
  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
}

function drawTowerCanvas(container) {
  const canvas = container.querySelector("#net-tower-canvas");
  if (!canvas) return;
  const parent = canvas.parentElement;
  const w = parent.clientWidth || 720;
  const h = parent.clientHeight || 410;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const status = getSignalStatus(liveState.load, liveState.fault, liveState.thr);

  // 1. Subtle technical architectural graticule
  const step = 32;
  ctx.strokeStyle = C.grid;
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = step; x < w; x += step) {
    ctx.moveTo(x + 0.5, 0);
    ctx.lineTo(x + 0.5, h);
  }
  for (let y = step; y < h; y += step) {
    ctx.moveTo(0, y + 0.5);
    ctx.lineTo(w, y + 0.5);
  }
  ctx.stroke();

  // Geometry coordinates responsive to container size
  const towerX = Math.max(105, w * 0.21);
  const antennaY = h * 0.34;
  const baseY = h * 0.90;
  const maxArcR = Math.min(w * 0.38, h * 0.58);

  // 2. Animated Concentric RF Signal Arcs (PRBUsageDL visual)
  const prbSelected = selectedKpi === "PRBUsageDL" || hoveredCallout === "PRBUsageDL";
  const arcCount = 6;
  const spreadAngle = 0.92; // radians above/below horizontal

  for (let i = 0; i < arcCount; i++) {
    const progress = ((i / arcCount) + (liveState.phase * 0.22)) % 1;
    const radius = 38 + progress * maxArcR;
    const fade = Math.sin(progress * Math.PI);
    const loadBoost = 0.28 + (liveState.load / 60) * 0.55;
    const alpha = Math.min(0.95, fade * loadBoost * (prbSelected ? 1.45 : 1));

    ctx.save();
    ctx.beginPath();
    ctx.arc(towerX + 18, antennaY, radius, -spreadAngle, spreadAngle);
    ctx.strokeStyle = prbSelected
      ? `rgba(239, 91, 91, ${alpha.toFixed(3)})`
      : `rgba(${status.rgb}, ${alpha.toFixed(3)})`;
    ctx.lineWidth = prbSelected ? 2.4 : (1.2 + (liveState.load / 60) * 1.1);

    // Fault introduces broken/dashed interference on outer rings
    if (liveState.fault > 28 && i % 2 === 1) {
      ctx.setLineDash([8, Math.max(4, Math.round(liveState.fault / 9))]);
    }
    ctx.stroke();
    ctx.restore();
  }

  // 3. Draw 4G LTE Lattice Tower (eNodeB)
  drawLatticeTower(ctx, towerX, antennaY, baseY, status);

  // 4. Connected User Equipment (UEs) along the right coverage arc
  const ueDisplayCount = Math.max(2, Math.min(8, Math.round(liveState.users)));
  const deviceRadius = maxArcR + 48;
  const ueSelected = selectedKpi === "meanUE_DL" || hoveredCallout === "meanUE_DL";
  const thrSelected = selectedKpi === "meanThr_DL" || hoveredCallout === "meanThr_DL";

  const uePositions = [];
  for (let i = 0; i < ueDisplayCount; i++) {
    const frac = ueDisplayCount === 1 ? 0.5 : i / (ueDisplayCount - 1);
    const angle = -0.68 + frac * 1.36;
    const ux = towerX + 18 + Math.cos(angle) * deviceRadius;
    const uy = antennaY + Math.sin(angle) * (deviceRadius * 0.86);
    uePositions.push({ x: ux, y: uy, angle });
  }

  // Dotted downlink beams + traveling data packets (meanThr_DL visual)
  uePositions.forEach((pos, idx) => {
    const startX = towerX + 34;
    const startY = antennaY + (idx - (ueDisplayCount - 1) / 2) * 5;

    ctx.save();
    ctx.strokeStyle = thrSelected
      ? "rgba(20, 184, 166, 0.72)"
      : `rgba(${status.rgb}, 0.30)`;
    ctx.lineWidth = thrSelected ? 1.6 : 1.1;
    ctx.setLineDash([3, 5]);
    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.lineTo(pos.x - 14, pos.y);
    ctx.stroke();
    ctx.restore();

    // Animated packets along beam
    const packetsPerBeam = liveState.fault > 65 ? 1 : 2;
    for (let p = 0; p < packetsPerBeam; p++) {
      const t = (liveState.packetOffset + idx * 0.19 + p * 0.5) % 1;
      const px = startX + (pos.x - 14 - startX) * t;
      const py = startY + (pos.y - startY) * t;
      const ang = Math.atan2(pos.y - startY, pos.x - 14 - startX);

      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(ang);
      ctx.fillStyle = thrSelected ? C.teal : status.color;
      const pktW = thrSelected ? 13 : 10;
      const pktH = thrSelected ? 5 : 4;
      ctx.fillRect(-pktW / 2, -pktH / 2, pktW, pktH);
      ctx.restore();
    }

    // Smartphone UE Icon
    drawPhoneGlyph(ctx, pos.x, pos.y, ueSelected, status.key === "outage");
  });

  // 5. Interactive Clickable Callout Annotations (Right-hand clean labels with leader lines)
  calloutHitboxes = [];
  const labelX = Math.min(w - 208, towerX + deviceRadius + 52);

  if (labelX < w - 130) {
    // Callout 1: PRBUsageDL -> top outer RF wave
    const prbAnchorX = towerX + 18 + Math.cos(-0.62) * (maxArcR * 0.85);
    const prbAnchorY = antennaY + Math.sin(-0.62) * (maxArcR * 0.85);
    drawCallout(ctx, {
      kpi: "PRBUsageDL",
      anchorX: prbAnchorX,
      anchorY: prbAnchorY,
      boxX: labelX,
      boxY: Math.max(24, h * 0.11),
      title: `PRBUsageDL: ${liveState.load.toFixed(1)}%`,
      sub: "Créneaux radio occupés",
      accent: C.red,
      active: prbSelected,
    });

    // Callout 2: meanThr_DL -> middle beam packet
    const midUe = uePositions[Math.floor(uePositions.length / 2)] || { x: towerX + 200, y: antennaY };
    const thrAnchorX = (towerX + 34 + midUe.x) * 0.56;
    const thrAnchorY = (antennaY + midUe.y) * 0.52;
    drawCallout(ctx, {
      kpi: "meanThr_DL",
      anchorX: thrAnchorX,
      anchorY: thrAnchorY,
      boxX: labelX,
      boxY: h * 0.44,
      title: `meanThr_DL: ${liveState.thr.toFixed(2)} Mbps`,
      sub: "Débit descendant",
      accent: C.teal,
      active: thrSelected,
    });

    // Callout 3: meanUE_DL -> bottom smartphone
    const lastUe = uePositions[uePositions.length - 1] || { x: towerX + 210, y: h * 0.7 };
    drawCallout(ctx, {
      kpi: "meanUE_DL",
      anchorX: lastUe.x + 12,
      anchorY: lastUe.y,
      boxX: labelX,
      boxY: Math.min(h - 68, h * 0.76),
      title: `meanUE_DL: ${liveState.users.toFixed(2)} UE`,
      sub: "Utilisateurs connectés",
      accent: C.blue,
      active: ueSelected,
    });
  }
}

function drawLatticeTower(ctx, cx, antennaY, baseY, status) {
  const topW = 14;
  const botW = 48;
  const towerTopY = antennaY + 14;

  // Ground line
  ctx.strokeStyle = C.gridMajor;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(cx - botW - 22, baseY);
  ctx.lineTo(cx + botW + 22, baseY);
  ctx.stroke();

  // Main outer legs
  ctx.strokeStyle = "#8D99A8";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(cx - topW, towerTopY);
  ctx.lineTo(cx - botW, baseY);
  ctx.moveTo(cx + topW, towerTopY);
  ctx.lineTo(cx + botW, baseY);
  ctx.stroke();

  // Cross-bracing lattice rungs
  const levels = 5;
  ctx.strokeStyle = "#5B6675";
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  for (let i = 0; i < levels; i++) {
    const t0 = i / levels;
    const t1 = (i + 1) / levels;
    const y0 = towerTopY + (baseY - towerTopY) * t0;
    const y1 = towerTopY + (baseY - towerTopY) * t1;
    const w0 = topW + (botW - topW) * t0;
    const w1 = topW + (botW - topW) * t1;

    ctx.moveTo(cx - w0, y0);
    ctx.lineTo(cx + w0, y0);
    ctx.moveTo(cx - w0, y0);
    ctx.lineTo(cx + w1, y1);
    ctx.moveTo(cx + w0, y0);
    ctx.lineTo(cx - w1, y1);
  }
  ctx.stroke();

  // Central antenna mast spire
  ctx.strokeStyle = "#B6C2CF";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(cx, antennaY - 46);
  ctx.lineTo(cx, towerTopY);
  ctx.stroke();

  // Pulsing status beacon on mast tip
  const pulse = 0.55 + 0.45 * Math.sin(liveState.phase * 4.2);
  ctx.fillStyle = `rgba(${status.rgb}, ${(0.22 * pulse).toFixed(2)})`;
  ctx.beginPath();
  ctx.arc(cx, antennaY - 48, 10, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = status.color;
  ctx.beginPath();
  ctx.arc(cx, antennaY - 48, 3.6, 0, Math.PI * 2);
  ctx.fill();

  // Three 4G Sector Antenna Panels (left, center, right)
  const panels = [
    { x: cx - 28, y: antennaY - 22, w: 12, h: 40 },
    { x: cx - 6, y: antennaY - 26, w: 12, h: 44 },
    { x: cx + 16, y: antennaY - 22, w: 12, h: 40 },
  ];
  panels.forEach((p, idx) => {
    ctx.fillStyle = "#161B21";
    ctx.strokeStyle = idx === 2 ? status.color : "#8D99A8";
    ctx.lineWidth = idx === 2 ? 1.8 : 1.4;
    ctx.fillRect(p.x, p.y, p.w, p.h);
    ctx.strokeRect(p.x, p.y, p.w, p.h);
  });

  // Base label
  ctx.fillStyle = C.secondary;
  ctx.font = '600 10px "Consolas", "IBM Plex Mono", monospace';
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.fillText("4G LTE eNodeB", cx, baseY + 8);
}

function drawPhoneGlyph(ctx, x, y, highlight, isOutage) {
  const pw = 14;
  const ph = 24;

  if (highlight) {
    ctx.strokeStyle = "rgba(59, 130, 246, 0.55)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(x, y, 18, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Phone chassis
  ctx.fillStyle = "#161B21";
  ctx.strokeStyle = highlight ? "#7CB3FF" : C.blue;
  ctx.lineWidth = highlight ? 2 : 1.5;
  ctx.beginPath();
  ctx.roundRect(x - pw / 2, y - ph / 2, pw, ph, 2.5);
  ctx.fill();
  ctx.stroke();

  // Screen tint
  ctx.fillStyle = isOutage ? "rgba(239, 91, 91, 0.25)" : "rgba(59, 130, 246, 0.28)";
  ctx.fillRect(x - pw / 2 + 2.5, y - ph / 2 + 4, pw - 5, ph - 9);

  // Tiny home dot
  ctx.fillStyle = C.blue;
  ctx.fillRect(x - 2, y + ph / 2 - 3.5, 4, 1.5);
}

function drawCallout(ctx, cfg) {
  const boxW = 192;
  const boxH = 44;

  // Leader line with subtle elbow
  const elbowX = cfg.boxX - 14;
  const midY = cfg.boxY + boxH / 2;

  ctx.save();
  ctx.strokeStyle = cfg.active ? cfg.accent : "rgba(142, 155, 170, 0.5)";
  ctx.lineWidth = cfg.active ? 1.6 : 1;
  ctx.beginPath();
  ctx.moveTo(cfg.anchorX, cfg.anchorY);
  ctx.lineTo(elbowX, midY);
  ctx.lineTo(cfg.boxX, midY);
  ctx.stroke();

  // Anchor dot
  ctx.fillStyle = cfg.active ? cfg.accent : C.ink;
  ctx.beginPath();
  ctx.arc(cfg.anchorX, cfg.anchorY, cfg.active ? 3.5 : 2.5, 0, Math.PI * 2);
  ctx.fill();

  // Crisp label pill
  ctx.fillStyle = cfg.active ? "rgba(22, 27, 33, 0.96)" : "rgba(15, 19, 23, 0.88)";
  ctx.strokeStyle = cfg.active ? cfg.accent : "#262E38";
  ctx.lineWidth = cfg.active ? 1.5 : 1;
  ctx.fillRect(cfg.boxX, cfg.boxY, boxW, boxH);
  ctx.strokeRect(cfg.boxX, cfg.boxY, boxW, boxH);

  // Left color stripe
  ctx.fillStyle = cfg.accent;
  ctx.fillRect(cfg.boxX, cfg.boxY, 3, boxH);

  // Title + Subtitle
  ctx.fillStyle = C.ink;
  ctx.font = '600 11px "Consolas", "IBM Plex Mono", monospace';
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(cfg.title, cfg.boxX + 10, cfg.boxY + 8);

  ctx.fillStyle = C.secondary;
  ctx.font = '11px "Calibri", "Segoe UI", sans-serif';
  ctx.fillText(`${cfg.sub} · cliquer`, cfg.boxX + 10, cfg.boxY + 24);
  ctx.restore();

  calloutHitboxes.push({
    kpi: cfg.kpi,
    x: cfg.boxX,
    y: cfg.boxY,
    w: boxW,
    h: boxH,
  });
}

function drawThroughputSparkline(container) {
  const canvas = container.querySelector("#net-thr-spark");
  if (!canvas) return;
  const parent = canvas.parentElement;
  const w = parent.clientWidth || 160;
  const h = parent.clientHeight || 34;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const pts = liveState.sparkHistory;
  if (pts.length < 2) return;

  const maxV = 6.6;
  const xAt = (i) => (i / (pts.length - 1)) * (w - 4) + 2;
  const yAt = (v) => h - 3 - Math.max(0, Math.min(1, v / maxV)) * (h - 6);

  const lineColor = liveState.thr < 1.1 ? C.red : liveState.thr < 2.2 ? C.amber : C.teal;

  // Area fill
  ctx.beginPath();
  pts.forEach((v, i) => {
    if (i === 0) ctx.moveTo(xAt(i), yAt(v));
    else ctx.lineTo(xAt(i), yAt(v));
  });
  ctx.lineTo(xAt(pts.length - 1), h - 2);
  ctx.lineTo(xAt(0), h - 2);
  ctx.closePath();
  ctx.fillStyle =
    liveState.thr < 1.1
      ? "rgba(239, 91, 91, 0.16)"
      : liveState.thr < 2.2
        ? "rgba(234, 179, 8, 0.16)"
        : "rgba(20, 184, 166, 0.16)";
  ctx.fill();

  // Stroke
  ctx.strokeStyle = lineColor;
  ctx.lineWidth = 1.7;
  ctx.beginPath();
  pts.forEach((v, i) => {
    if (i === 0) ctx.moveTo(xAt(i), yAt(v));
    else ctx.lineTo(xAt(i), yAt(v));
  });
  ctx.stroke();
}
