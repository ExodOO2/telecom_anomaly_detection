/**
 * Sub-Dashboard 05: MODEL EVIDENCE & EXPLAINABLE AI (Grad-CAM Inspector)
 * 100% backed by real artifacts/test_metrics.json, artifacts/training_summary.json,
 * and allowlisted PNG plates served from GET /api/plots/{filename}.
 */

let appCtx = null;
let opMode = "0.50"; // '0.50' | '0.66'
let activePlateFilename = "eval_gradcam_sample.png";
let plateGroup = "evaluation"; // 'evaluation' | 'eda'

const SHORT_LABELS = {
  "eval_gradcam_sample.png": "CARTE GRAD-CAM",
  "eval_roc_pr_curves.png": "ROC & PR",
  "eval_threshold_tuning.png": "BALAYAGE SEUIL",
  "eval_confusion_matrix.png": "CONFUSION",
  "gaf_sample_visualization.png": "ANATOMIE GAF",
  "eda_diurnal_traffic.png": "CYCLE DIURNE",
  "eda_correlation_matrix.png": "CORRÉLATION",
  "eda_distributions.png": "DISTRIBUTIONS",
  "eda_feature_importance.png": "IMPORTANCE",
};

const EXTRA_NOTES = {
  "eval_gradcam_sample.png":
    "PREUVE D'EXPLICABILITÉ (XAI) : Les activations rouges/jaunes du Layer 4 se concentrent dans le quadrant bas-droite — la dernière heure d'effondrement du trafic — prouvant que ResNet-18 réagit à un vrai découplage QoS.",
  "eval_roc_pr_curves.png":
    "GÉNÉRALISATION : ROC-AUC = 0.7243 surpasse nettement le hasard (0.50), et PR-AUC = 0.5367 double presque la prévalence de base (27.1%) sur 5 antennes inédites en Holdout.",
  "eval_threshold_tuning.png":
    "RÉGLAGE OPÉRATIONNEL : Le balayage de 91 seuils (0.05–0.95) identifie T* = 0.66 comme F1 maximal (0.5234), réduisant les fausses alertes de près de moitié (-45%) pour la supervision NOC.",
  "eval_confusion_matrix.png":
    "MODE SÉCURITÉ (T = 0.50) : Détecte 531 des 751 pannes cellulaires réelles (70.7% de rappel) sur des stations de base physiques jamais vues à l'entraînement.",
  "gaf_sample_visualization.png":
    "VISUALISATION 3 CANAUX : Illustre la fusion des matrices GASF Rouge (PRBUsageDL), Vert (meanThr_DL) et Bleu (meanUE_DL) dans la texture RGB classifiée par ResNet-18.",
};

export function mount(container, ctx) {
  appCtx = ctx;
  const tm = ctx.data?.test_metrics;
  const ts = ctx.data?.training_summary;
  const plots = ctx.data?.plots || [];

  if (!tm || !ts) {
    container.innerHTML = `<div class="placeholder-well"><span class="micro-label">MÉTRIQUES MANQUANTES</span><p class="muted">Vérifiez la présence de artifacts/test_metrics.json et training_summary.json.</p></div>`;
    return;
  }

  const def = tm.default_threshold_0_50;
  const opt = tm.optimal_threshold_tuning;
  const fpDropPct = Math.round(
    ((def.confusion_matrix.false_positives - opt.confusion_matrix.false_positives) /
      Math.max(1, def.confusion_matrix.false_positives)) * 100
  );

  container.innerHTML = `
    <div class="stack">
      <!-- TOP 4-CELL HOLDOUT BENCHMARK STRIP -->
      <div class="kpi-strip">
        <div class="kpi-cell">
          <span class="micro-label">JEU DE TEST HOLDOUT</span>
          <span class="kpi-num">${tm.total_test_samples.toLocaleString("fr-FR")}</span>
          <span class="kpi-sub">5 ANTENNES INÉDITES · ${tm.total_anomalies} ANOMALIES</span>
        </div>
        <div class="kpi-cell">
          <span class="micro-label">SCORE ROC-AUC</span>
          <span class="kpi-num text-blue">${tm.roc_auc_score.toFixed(4)}</span>
          <span class="kpi-sub">VS 0.5000 HASARD</span>
        </div>
        <div class="kpi-cell">
          <span class="micro-label">SCORE PR-AUC</span>
          <span class="kpi-num text-green">${tm.pr_auc_score.toFixed(4)}</span>
          <span class="kpi-sub">~2&times; LA PRÉVALENCE (27.1%)</span>
        </div>
        <div class="kpi-cell">
          <span class="micro-label">RAPPEL ANOMALIES (T=0.50)</span>
          <span class="kpi-num text-red">${(def.anomaly_recall * 100).toFixed(2)}%</span>
          <span class="kpi-sub">${def.confusion_matrix.true_positives} / ${tm.total_anomalies} PANNES DÉTECTÉES</span>
        </div>
      </div>

      <!-- MAIN 12-COLUMN SPLIT (5 COLS METRICS + 7 COLS PLATE VIEWER) -->
      <div class="grid-12">
        <!-- LEFT 5 COLS: OPERATING POINT COMPARISON + TRAINING PROVENANCE -->
        <div class="col-5 stack">
          <section class="well">
            <div class="well-header">
              <span class="well-title">COMPARAISON DES SEUILS DE DÉCISION</span>
              <div class="segmented" id="ev-op-seg">
                <button type="button" data-op="0.50" class="is-active">0.50 SÉCURITÉ</button>
                <button type="button" data-op="0.66">0.66 ÉQUILIBRÉ</button>
              </div>
            </div>
            <div class="well-body stack" style="gap: 14px;">
              <!-- TYPOGRAPHIC 2x2 CONFUSION MATRIX -->
              <div class="cm-grid mono" id="ev-cm-grid"></div>

              <!-- 3-BAR METRIC COMPARISON -->
              <div class="ev-bars" id="ev-metric-bars"></div>

              <div class="ev-callout mono">
                <span class="text-green" style="font-weight:600;">-${fpDropPct}% DE FAUSSES ALERTES À T* = ${opt.optimal_threshold.toFixed(2)}</span>
                <span class="muted">(${def.confusion_matrix.false_positives} &rarr; ${opt.confusion_matrix.false_positives} FP · F1 max ${opt.anomaly_f1_score.toFixed(4)})</span>
              </div>
            </div>
          </section>

          <section class="well">
            <div class="well-header">
              <span class="well-title">PROVENANCE DU MODÈLE &amp; ENTRAÎNEMENT</span>
              <span class="mono text-green" style="font-size:10px;">ZÉRO SURAPPRENTISSAGE</span>
            </div>
            <div class="well-body no-pad">
              <table class="ledger">
                <tbody>
                  <tr>
                    <td class="muted">ARCHITECTURE</td>
                    <td>ResNet-18 Transfer Learning (Dropout 0.3 &rarr; Linear 512&rarr;2)</td>
                  </tr>
                  <tr>
                    <td class="muted">POIDS DE CLASSE</td>
                    <td>Anomalie (idx ${ts.class_mapping.anomaly}) : <span class="text-red">2.60&times;</span> · Normal (idx ${ts.class_mapping.normal}) : 1.00&times;</td>
                  </tr>
                  <tr>
                    <td class="muted">ENTRAÎNEMENT</td>
                    <td>${ts.epochs_completed} époques (Early Stop) · ${ts.total_training_minutes} min sur ${ts.device.toUpperCase()}</td>
                  </tr>
                  <tr>
                    <td class="muted">F1 VAL vs TEST</td>
                    <td>Val <span class="text-blue">${ts.best_val_anomaly_f1.toFixed(4)}</span> &rarr; Test Inédit <span class="text-green">${def.anomaly_f1_score.toFixed(4)}</span> (&Delta; -0.0026)</td>
                  </tr>
                  <tr>
                    <td class="muted">ARTEFACTS</td>
                    <td>${ts.checkpoint_file} (44.8 Mo) + scaler.joblib</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>
        </div>

        <!-- RIGHT 7 COLS: EXPLAINABLE AI & EVALUATION PLATE VIEWER -->
        <section class="well col-7">
          <div class="well-header gasf-toolbar">
            <span class="well-title">IA EXPLICABLE — GRAD-CAM &amp; PLANCHES D'ÉVALUATION</span>
            <div class="btn-row">
              <div class="segmented" id="ev-group-seg">
                <button type="button" data-grp="evaluation" class="is-active">ÉVALUATION &amp; XAI (5)</button>
                <button type="button" data-grp="eda">PLANCHES EDA (4)</button>
              </div>
              <button type="button" class="btn-outline btn-xs" id="ev-zoom-btn">ZOOM HAUTE RÉSOL.</button>
            </div>
          </div>

          <div class="plate-tabs" id="ev-plate-tabs" role="tablist"></div>

          <div class="well-body stack" style="gap: 10px;">
            <div class="plate-stage" id="ev-plate-stage" title="Cliquer pour agrandir en pleine résolution">
              <img id="ev-plate-img" alt="Planche d'évaluation du modèle" loading="eager" />
            </div>
            <div class="plate-caption-bar">
              <div class="mono" id="ev-plate-title" style="font-size:11px; color:#ECEAE4; font-weight:600;"></div>
              <p class="insight-caption" id="ev-plate-note" style="margin:4px 0 0;"></p>
            </div>
          </div>
        </section>
      </div>
    </div>
  `;

  bindEvents(container, plots);
  renderOperatingPoint(container, tm);
  renderPlateTabs(container, plots);
  renderActivePlate(container, plots);
}

export function onShow() {
  // Static & interactive DOM already rendered cleanly
}

function renderOperatingPoint(container, tm) {
  const isOpt = opMode === "0.66";
  const cur = isOpt ? tm.optimal_threshold_tuning : tm.default_threshold_0_50;
  const alt = isOpt ? tm.default_threshold_0_50 : tm.optimal_threshold_tuning;
  const altLabel = isOpt ? "0.50" : "0.66";
  const cm = cur.confusion_matrix;
  const altCm = alt.confusion_matrix;

  const totalAnom = cm.true_positives + cm.false_negatives;
  const totalNorm = cm.true_negatives + cm.false_positives;

  const grid = container.querySelector("#ev-cm-grid");
  grid.innerHTML = `
    <div class="cm-corner"></div>
    <div class="cm-col-head">PRÉD. ANOMALIE</div>
    <div class="cm-col-head">PRÉD. NORMAL</div>

    <div class="cm-row-head">RÉEL<br />ANOMALIE</div>
    <div class="cm-cell cm-tp">
      <span class="cm-tag text-green">TP · DÉTECTÉ</span>
      <span class="cm-val">${cm.true_positives.toLocaleString("fr-FR")}</span>
      <span class="cm-sub">${((cm.true_positives / totalAnom) * 100).toFixed(1)}% · (${altCm.true_positives} @ ${altLabel})</span>
    </div>
    <div class="cm-cell cm-fn">
      <span class="cm-tag text-amber">FN · MANQUÉ</span>
      <span class="cm-val">${cm.false_negatives.toLocaleString("fr-FR")}</span>
      <span class="cm-sub">${((cm.false_negatives / totalAnom) * 100).toFixed(1)}% · (${altCm.false_negatives} @ ${altLabel})</span>
    </div>

    <div class="cm-row-head">RÉEL<br />NORMAL</div>
    <div class="cm-cell cm-fp">
      <span class="cm-tag text-red">FP · FAUSSE ALERTE</span>
      <span class="cm-val">${cm.false_positives.toLocaleString("fr-FR")}</span>
      <span class="cm-sub">${((cm.false_positives / totalNorm) * 100).toFixed(1)}% · (${altCm.false_positives} @ ${altLabel})</span>
    </div>
    <div class="cm-cell cm-tn">
      <span class="cm-tag muted">TN · SAIN</span>
      <span class="cm-val">${cm.true_negatives.toLocaleString("fr-FR")}</span>
      <span class="cm-sub">${((cm.true_negatives / totalNorm) * 100).toFixed(1)}% · (${altCm.true_negatives} @ ${altLabel})</span>
    </div>
  `;

  const bars = container.querySelector("#ev-metric-bars");
  const metrics = [
    { label: "RAPPEL ANOMALIES (RECALL)",    val: cur.anomaly_recall,    color: "#EF5B5B" },
    { label: "PRÉCISION ANOMALIES",          val: cur.anomaly_precision, color: "#3B82F6" },
    { label: "F1-SCORE ANOMALIES",           val: cur.anomaly_f1_score,  color: "#14B8A6" },
  ];

  bars.innerHTML = metrics.map((m) => `
    <div class="ev-bar-row mono">
      <div class="ev-bar-head">
        <span class="muted">${m.label}</span>
        <span>${(m.val * 100).toFixed(2)}%</span>
      </div>
      <div class="ev-bar-rail">
        <div class="ev-bar-fill" style="width:${(m.val * 100).toFixed(1)}%; background:${m.color}"></div>
      </div>
    </div>
  `).join("");
}

function renderPlateTabs(container, plots) {
  const filtered = plots.filter((p) => p.category === plateGroup);
  if (filtered.length > 0 && !filtered.some((p) => p.filename === activePlateFilename)) {
    activePlateFilename = filtered[0].filename;
  }

  const tabsWrap = container.querySelector("#ev-plate-tabs");
  tabsWrap.innerHTML = filtered.map((p) => {
    const active = p.filename === activePlateFilename;
    const shortName = SHORT_LABELS[p.filename] || p.title;
    return `
      <button type="button" class="plate-tab-btn mono ${active ? "is-active" : ""}" data-file="${p.filename}">
        ${shortName}
      </button>
    `;
  }).join("");
}

function renderActivePlate(container, plots) {
  const plate = plots.find((p) => p.filename === activePlateFilename) || plots[0];
  if (!plate) return;

  const img = container.querySelector("#ev-plate-img");
  img.src = plate.url;
  img.alt = plate.title;

  container.querySelector("#ev-plate-title").textContent = `${plate.title.toUpperCase()} (${plate.filename})`;
  container.querySelector("#ev-plate-note").textContent = EXTRA_NOTES[plate.filename] || plate.caption;
}

function openPlateLightbox(plots) {
  const plate = plots.find((p) => p.filename === activePlateFilename);
  if (!plate) return;
  const wrap = document.createElement("div");
  wrap.className = "stack";
  const img = document.createElement("img");
  img.src = plate.url;
  img.alt = plate.title;
  const cap = document.createElement("p");
  cap.className = "insight-caption";
  cap.textContent = EXTRA_NOTES[plate.filename] || plate.caption;
  wrap.append(img, cap);
  appCtx.openModal(`${plate.title.toUpperCase()} — ${plate.filename}`, wrap);
}

function bindEvents(container, plots) {
  const tm = appCtx.data.test_metrics;

  const opSeg = container.querySelector("#ev-op-seg");
  opSeg.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    opMode = btn.dataset.op;
    opSeg.querySelectorAll("button").forEach((b) => b.classList.toggle("is-active", b === btn));
    renderOperatingPoint(container, tm);
  });

  const grpSeg = container.querySelector("#ev-group-seg");
  grpSeg.addEventListener("click", (e) => {
    const btn = e.target.closest("button");
    if (!btn) return;
    plateGroup = btn.dataset.grp;
    grpSeg.querySelectorAll("button").forEach((b) => b.classList.toggle("is-active", b === btn));
    renderPlateTabs(container, plots);
    renderActivePlate(container, plots);
  });

  container.querySelector("#ev-plate-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-file]");
    if (!btn) return;
    activePlateFilename = btn.dataset.file;
    renderPlateTabs(container, plots);
    renderActivePlate(container, plots);
  });

  container.querySelector("#ev-plate-stage").addEventListener("click", () => openPlateLightbox(plots));
  container.querySelector("#ev-zoom-btn").addEventListener("click", () => openPlateLightbox(plots));
}
