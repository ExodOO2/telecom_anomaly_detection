# Telecom QoS / GASF Monitor — Web Interface Implementation Plan

> **Visual Direction:** Mockup 2 — *Matte Dark Graphite Precision Oscilloscope* (Swiss hairline grid, zero AI-slop neon gradients, zero emojis, zero cheap icon grids)  
> **Tech Stack:** Pure HTML5 + Modern CSS + Vanilla ES2022 JavaScript + Native HTML5 `<canvas>` 2D (Zero build step, zero `node_modules`)  
> **Data Policy:** 100% real 4G LTE dataset statistics, real `scaler.joblib` bounds, real holdout test tower sequences, live `POST /predict` & `POST /predict/batch` inference, and real evaluation/Grad-CAM artifacts.  
> **Standards:** Guided by the `modern-web-guidance` plugin for modern HTML/CSS/DOM best practices.

---

## Visual Design System (Mockup 2 — Matte Dark Graphite)

| Token | Hex | Usage |
| :--- | :---: | :--- |
| **Chassis Background** | `#111214` | Full-viewport matte charcoal canvas |
| **Instrument Well / Panel** | `#181A1D` | Flat data panels separated strictly by `1px` hairlines (zero blur/shadows) |
| **Recessed Control Bar** | `#141518` | Top bar, table headers, control strips |
| **Structural Hairline** | `#2A2D32` | Outer 12-column Swiss grid dividers (`2px` max border radius) |
| **Oscilloscope Graticule** | `#22252A` | Calibrated graph gridlines |
| **Primary Ink** | `#ECEAE4` | Off-white headings, live readouts, active tabs |
| **Muted Silk-Screen Ink** | `#8A8D93` | Tracked uppercase micro-labels (`10px`), axis ticks |
| **Signal Vermilion (Red)** | `#E05243` | `PRBUsageDL` (GASF Red Channel) & `ANOMALY_DETECTED` |
| **Oscilloscope Emerald (Green)** | `#38A169` | `meanThr_DL` (GASF Green Channel) & `NORMAL` |
| **Steel Cobalt (Blue)** | `#4A8FE7` | `meanUE_DL` (GASF Blue Channel) |
| **Instrument Amber** | `#D69E2E` | Decision threshold dashed hairline & degraded status |

* **Typography:** `IBM Plex Sans` (UI labels & headings) + `IBM Plex Mono` with `font-variant-numeric: tabular-nums` (all live metrics, timestamps, matrices, and latencies).

---

## Navigation & User Flow

### Entry Screen (Landing Gate)
* Full-viewport Matte Dark Graphite (`#111214`) entry screen with a subtle animated calibrated graticule and live breathing `16×16` GASF preview.
* Clean title (**TELECOM QoS ANOMALY DETECTION PLATFORM** — `4G LTE · 3-Channel GASF · ResNet-18 · FastAPI · Docker`), concise system spec strip, and a centered high-contrast **`START EXPLORING →`** button transitioning smoothly into the workstation.

### Persistent `44px` Top Bar (Power BI-Style Sub-Dashboards)
```text
TELECOM QOS / GASF MONITOR │ 01 DATA & EDA · 02 GASF LAB · 03 LIVE MONITOR · 04 BATCH SWEEP · 05 MODEL EVIDENCE │ ● MODEL READY · RESNET-18 · 4.2 ms · API DOCS
```

---

## Detailed 7-Step Build Plan

### Step 1 — Export Real Dataset Summaries & Holdout Sequences
* [ ] Create a lightweight read-only export script (e.g. `ml/export_ui_data.py`) reading `data/raw/ML-MATT-CompetitionQT2021_train.csv` to generate `artifacts/eda_summary.json` (~8–15 KB).
* [ ] Include 100% real data aggregates:
  * Global dataset integrity (`36,904` rows, `0` NaNs, `33` base stations, `26,721` Normal / `10,183` Anomaly, `27.59%` prevalence).
  * Real **96-step 24-hour diurnal averages** (`PRBUsageDL`, `meanThr_DL`, `meanUE_DL` grouped by `Time`).
  * Real **14×14 correlation matrix** and ranked correlations with `Unusual` (justifying selection of the 3 Downlink KPIs and rejection of redundant `max*` and Uplink columns).
  * Real Normal vs. Anomaly distribution quartiles (min, Q1, median, Q3, max) for the 3 selected KPIs.
  * Exact **23 Train / 5 Val / 5 Test** Cell-Holdout Split tower lists & GAF image counts (`12,745 / 2,698 / 2,770`).
  * Curated **real 16-step sliding-window sequences** from actual holdout test towers (real Normal, real Outage, Mixed Normal &rarr; Outage &rarr; Recovery, and Multi-Cell Batch presets).
* **Why:** Guarantees 100% authentic real data across all sub-dashboards even inside the Docker container where `data/raw/` is excluded.

---

### Step 2 — Minimal Additive FastAPI Backend Hooks (`api/app.py`)
* [ ] Preserve existing contracts on `GET /`, `GET /health`, `POST /predict`, `POST /predict/batch`, `api/schemas.py`, and `ml/inference.py` so **all 19 existing pytest tests remain 100% green**.
* [ ] Add 4 small, read-only additions to `api/app.py`:
  1. Add `expose_headers=["X-Process-Time-Ms"]` to `CORSMiddleware` so browser `fetch()` can display exact server timing.
  2. Mount `web/` via Starlette `StaticFiles(directory=..., html=True)` at **`/ui`** (`http://localhost:8000/ui/`).
  3. Add **`GET /api/dashboard-data`** returning `eda_summary.json`, `test_metrics.json`, `training_summary.json`, the true `scaler.data_min_` & `scaler.data_max_` (for exact mathematical parity in client-side GASF rendering), and reference sample windows.
  4. Add **`GET /api/plots/{filename}`** with a strict allowlist restricted exclusively to the 9 `.png` charts in `artifacts/` (never exposes `.pt` or `.joblib` files).

---

### Step 3 — Matte Dark Graphite Shell, Landing Gate & Navigation (`web/`)
* [ ] Query `modern-web-guidance` first for modern HTML/CSS/JS best practices (dialogs/lightboxes, view transitions, responsive data tables, accessible tabs, dark color-scheme tokens).
* [ ] Create core shell files:
  * `web/index.html` — Semantic landing gate + persistent `44px` top bar + 5 sub-dashboard containers.
  * `web/styles.css` — Mockup 2 Matte Dark Graphite CSS tokens, 12-column hairline grid, smooth transitions, tabular monospace typography, custom hairline scrollbars.
  * `web/js/api.js` — Clean `fetch()` wrappers for `/health`, `/predict`, `/predict/batch`, and `/api/dashboard-data`, capturing `X-Process-Time-Ms`.
  * `web/js/main.js` — App state store, smooth landing-to-console transition, keyboard-accessible tab router (`01`–`05`), live `/health` polling strip.

---

### Step 4 — Sub-Dashboards `01 DATA & EDA` & `02 GASF LAB`
* [ ] Create `web/js/gasf.js` — Exact mathematical mirror of `ml/inference.py`: `MinMaxScaler([-1, 1])` with safety clamp `[-1 + 1e-7, 1 - 1e-7]`, `phi = arccos(x)`, `G[i, j] = cos(phi_i + phi_j)`, and crisp Canvas `16×16` / `64×64` RGB & single-channel rendering.
* [ ] Build **`01 DATA & EDA`** (`web/js/edaView.js`):
  * Top 4-cell KPI summary strip (`36,904 Rows`, `33 Towers`, `27.59% Anomalies`, `23 / 5 / 5 Cell-Holdout`).
  * Interactive dark Canvas **24-Hour Diurnal Traffic Curve** with crosshair hover tooltip proving why static thresholds fail at 04:00 AM vs. 20:00 PM.
  * Interactive **Correlation & Feature Selection Matrix** highlighting the 3 chosen Downlink RGB KPIs vs. discarded `max*` and Uplink counters.
  * Normal vs. Anomaly distribution strip & zero-leakage Cell-Holdout split bar.
* [ ] Build **`02 GASF LAB`** (`web/js/gasfLab.js`) — *Live Animated GASF Math Demo*:
  * 4 synchronized 60fps pure-Canvas stages:
    1. **Raw 16-Step 1D KPI Waveform** (switch between real Normal / real Outage sequences and R / G / B channels).
    2. **Animated Polar Unit-Circle Projection** ($\phi_i = \arccos(\tilde{x}_i)$, $r_i = t_i / N$).
    3. **Animated `16×16` GASF Matrix** ($G[i, j] = \cos(\phi_i + \phi_j)$) with `Play / Pause / Step` controls and **synchronized cross-hover** (hovering pixel `(i, j)` highlights timestamps $t_i$ & $t_j$ on the 1D wave AND polar circle while displaying the live numeric calculation!).
    4. **Merged 3-Channel RGB Composite** (`16×16` crisp vs `64×64` bilinear toggle) showing the exact image ResNet-18 classifies.

---

### Step 5 — Sub-Dashboards `03 LIVE MONITOR` & `04 BATCH SWEEP`
* [ ] Build **`web/js/oscilloscope.js`** — Reusable calibrated dark-graticule HTML5 Canvas renderer for the 3-channel KPI waveform and synchronized `P(ANOMALY)` trace with amber dashed threshold hairline.
* [ ] Build **`03 LIVE MONITOR`** (`web/js/liveMonitor.js`) — *Exact Mockup 2 Live Inference Console*:
  * Live streaming against real `POST /predict` (`Play / Pause / Step +1 / Reset`, speed `0.4s / 1.0s / 2.0s`, real scenarios: `Mixed: Normal → Outage → Recovery`, `Normal`, `Outage`).
  * Live `16×16` GASF matrix (`RGB | R | G | B` toggle) + verdict readout (`ANOMALY_DETECTED` / `NORMAL` + confidence + Cell ID).
  * Precision decision threshold slider (`0.05 – 0.95`) + **`0.50 SAFETY NET`** and **`0.66 BALANCED`** preset buttons that immediately re-score the live window.
  * Collapsible editable `16×3` telemetry table + monospace **Telemetry Event Ledger**.
* [ ] Build **`04 BATCH SWEEP`** (`web/js/batchSweep.js`):
  * Multi-tower fleet evaluation calling live `POST /predict/batch` across real holdout cells.
  * Fleet summary strip (`Total Cells`, `Anomalies Flagged`, `Total Batch Time`, `Avg ms / Cell`), sortable hairline table with inline `16×16` GASF thumbnails, raw JSON payload drawer, and 1-click **"Inspect in Live Monitor"** handoff.

---

### Step 6 — Sub-Dashboard `05 MODEL EVIDENCE` (`web/js/modelEvidence.js`)
* [ ] Top 4-cell holdout benchmark strip directly populated from `artifacts/test_metrics.json` (`2,770` windows across 5 unseen towers, `0.7243` ROC-AUC, `0.5367` PR-AUC, `70.71%` Recall).
* [ ] Interactive **`0.50 SAFETY NET` vs `0.66 BALANCED`** segmented toggle updating the typographic 2×2 Confusion Matrix (`TP / FN / FP / TN`) and highlighting the real `-45%` reduction in false alarms (`810 → 448`).
* [ ] Dark-framed technical plate inspector with tabs (`Grad-CAM Overlay`, `ROC & PR`, `Threshold Sweep`, `Confusion Matrix`, `GAF Sample`) and a native `<dialog>` click-to-zoom lightbox.

---

### Step 7 — Docker Packaging, Automated Tests & Live Visual Verification
* [ ] Update `docker/Dockerfile` with `COPY web/ ./web/` so the web interface ships seamlessly inside the `< 800 MB` CPU container.
* [ ] Add lightweight smoke tests to `tests/test_api.py` covering `/ui/`, `/api/dashboard-data`, and `/api/plots/{filename}` (including rejection of disallowed files like `best_resnet18.pt`).
* [ ] Run `python -m pytest tests/ -v` to confirm **100% pass rate** across all existing + new tests.
* [ ] Boot the live server (`uvicorn api.app:app`) and visually inspect the Landing Gate and all 5 sub-dashboards (`01`–`05`) in the browser to verify layout precision, smooth animations, live predictions, and zero console errors.
* [ ] Present everything for your review before any Git commit or push.

---

## Planned File Structure

```text
telecom_anomaly_detection/
├── WEB_UI_PLAN.md              # This roadmap document
├── ml/
│   └── export_ui_data.py       # Step 1: Exports real CSV stats -> artifacts/eda_summary.json
├── artifacts/
│   └── eda_summary.json        # Step 1: Real diurnal curve, correlations, holdout sequences
├── api/
│   └── app.py                  # Step 2: Mount /ui + /api/dashboard-data + /api/plots/{filename}
├── docker/
│   └── Dockerfile              # Step 7: Add COPY web/ ./web/
├── tests/
│   └── test_api.py             # Step 7: All 19 existing tests intact + UI smoke tests
└── web/                        # Steps 3-6: Pure HTML / CSS / ES2022 JS workstation
    ├── index.html
    ├── styles.css
    └── js/
        ├── main.js
        ├── api.js
        ├── gasf.js
        ├── oscilloscope.js
        ├── edaView.js
        ├── gasfLab.js
        ├── liveMonitor.js
        ├── batchSweep.js
        └── modelEvidence.js
```
