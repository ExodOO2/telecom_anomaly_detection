"""
FastAPI Serving Application
Owned by: Person 2 (Backend Developer & API Engineer)

Production-grade REST microservice providing:
- Real-time 4G/5G cellular base station anomaly detection
- 16-step sliding window validation
- Dynamic operational threshold tuning (0.50 Safety Net vs 0.66 Balanced)
- High-performance singleton model execution (sub-15ms inference)
- Multi-cell batch prediction endpoint
- Structured CORS, latency measurement, and health monitoring
"""

import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

# Add project root to sys.path so ml module can be imported cleanly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
WEB_DIR = PROJECT_ROOT / "web"

# Strict allowlist of visual PNG artifacts exposed over HTTP (never exposes .pt or .joblib)
ALLOWED_PLOT_FILES = {
    "eval_gradcam_sample.png": {
        "category": "evaluation",
        "title": "Grad-CAM Saliency Overlays",
        "caption": "ResNet-18 Layer 4 activation heatmaps over 3-channel GASF test anomalies.",
    },
    "eval_roc_pr_curves.png": {
        "category": "evaluation",
        "title": "ROC-AUC & Precision-Recall Curves",
        "caption": "Holdout 5-tower curves achieving ROC-AUC 0.7243 and PR-AUC 0.5367.",
    },
    "eval_threshold_tuning.png": {
        "category": "evaluation",
        "title": "Decision Threshold Sweep (0.05–0.95)",
        "caption": "Precision, Recall, and F1 trade-off identifying optimal operating point T* = 0.66.",
    },
    "eval_confusion_matrix.png": {
        "category": "evaluation",
        "title": "Holdout Test Confusion Matrix",
        "caption": "2,770 unseen test windows across 5 holdout base stations at T = 0.50.",
    },
    "gaf_sample_visualization.png": {
        "category": "evaluation",
        "title": "3-Channel GASF Sample Anatomy",
        "caption": "Decomposition of Red (PRB), Green (Throughput), Blue (Users) into RGB composite.",
    },
    "eda_diurnal_traffic.png": {
        "category": "eda",
        "title": "24-Hour Diurnal Traffic Cycle",
        "caption": "96 daily 15-minute timestamps showing 04:00 AM trough vs 20:00 PM peak demand.",
    },
    "eda_correlation_matrix.png": {
        "category": "eda",
        "title": "14-KPI Correlation Matrix",
        "caption": "Multicollinearity inspection justifying removal of redundant peak counters.",
    },
    "eda_distributions.png": {
        "category": "eda",
        "title": "KPI Distributions (Normal vs Anomaly)",
        "caption": "Range overlap across PRBUsageDL, meanThr_DL, and meanUE_DL.",
    },
    "eda_feature_importance.png": {
        "category": "eda",
        "title": "Feature Correlation with Unusual",
        "caption": "Ranked association with cellular anomaly events across downlink vs uplink KPIs.",
    },
}

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)
from ml.inference import (
    KPIS,
    SAMPLE_ANOMALY_WINDOW,
    SAMPLE_NORMAL_WINDOW,
    load_artifacts,
    predict_window,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Warms up the ML model and scaler on startup so live API requests
    experience zero cold-start latency.
    """
    print("[API Startup] Pre-loading ResNet-18 model and MinMaxScaler into memory...")
    try:
        model, scaler, device, _ = load_artifacts()
        print(f"[API Startup] Model & scaler successfully initialized on device: {device}")
    except Exception as e:
        print(f"[API Startup ERROR] Failed to pre-load artifacts: {e}")
    yield
    print("[API Shutdown] Releasing resources and shutting down server.")


app = FastAPI(
    title="Telecom QoS Anomaly Detection API",
    description="""
### Real-Time Cellular Network Anomaly Detection Platform

This microservice ingests 16-step (4-hour) chronological windows of 3 key cellular metrics:
- **PRBUsageDL (Red Channel):** Downlink Physical Resource Block radio congestion %
- **meanThr_DL (Green Channel):** Delivered downlink throughput speed (Mbps)
- **meanUE_DL (Blue Channel):** Active User Equipment connected count

The telemetry is converted on-the-fly into **2D Gramian Angular Summation Field (GASF)** RGB matrices
and classified by a fine-tuned **PyTorch ResNet-18** deep learning backbone.

#### Operational Threshold Modes:
- **0.50 (Default / Safety Net):** Maximizes Anomaly Recall (70.7%) for mission-critical outage prevention.
- **0.66 (Optimal F1 / Balanced):** Cuts false alarms by 45% and raises precision to 48.7%.
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Middleware Configuration
# ---------------------------------------------------------------------------

# 1. CORS Middleware (allows web dashboards and external clients to connect)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Process-Time-Ms"],
)


# 2. Performance & Request Timing Middleware
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


# ---------------------------------------------------------------------------
# Exception Handlers
# ---------------------------------------------------------------------------

@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    """Handles window length and KPI validation errors with HTTP 422."""
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": str(exc), "error_type": "ValidationError"},
    )


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/", tags=["General"])
def root():
    """Root metadata endpoint providing service overview and documentation links."""
    return {
        "service": "Telecom QoS Anomaly Detection API",
        "version": "1.0.0",
        "owner": "Person 2 (Backend Developer)",
        "docs_url": "/docs",
        "health_url": "/health",
        "ui_url": "/ui/",
        "status": "online",
    }


@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health_check():
    """
    Health check endpoint to verify API readiness and loaded neural network weights.
    Used by Docker healthcheck probes and Kubernetes readiness checks.
    """
    try:
        model, scaler, _, _ = load_artifacts()
        is_ready = model is not None and scaler is not None
    except Exception:
        is_ready = False

    return HealthResponse(
        status="healthy" if is_ready else "degraded",
        model_loaded=is_ready,
        model_architecture="ResNet-18 (GASF 3-Channel RGB)",
        service="Telecom QoS Anomaly Detection API",
        version="1.0.0",
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(request: PredictRequest):
    """
    Evaluates a 16-step sliding window (4 hours) of 3 cellular KPIs.
    Transforms data into 3-channel GAF images and classifies via PyTorch ResNet-18.
    Supports dynamic operational decision threshold tuning.
    """
    try:
        kpi_list = [reading.model_dump() for reading in request.window]
        threshold = request.threshold if request.threshold is not None else 0.50

        # Execute ResNet-18 inference pipeline
        result = predict_window(kpi_list, threshold=threshold)

        return PredictResponse(
            cell_name=request.cell_name,
            status=result["status"],
            anomaly_label=result["anomaly_label"],
            confidence=result["confidence"],
            threshold_applied=threshold,
            inference_time_ms=result["inference_time_ms"],
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Inference error: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
def predict_batch(batch_request: BatchPredictRequest):
    """
    Evaluates multiple base stations simultaneously in a single batch request.
    Ideal for Network Operations Center (NOC) periodic sweeps across dozens of antennas.
    """
    batch_start = time.perf_counter()
    results = []
    anomalies_count = 0

    try:
        for item in batch_request.requests:
            kpi_list = [reading.model_dump() for reading in item.window]
            threshold = item.threshold if item.threshold is not None else 0.50

            result = predict_window(kpi_list, threshold=threshold)
            if result["anomaly_label"] == 1:
                anomalies_count += 1

            results.append(
                PredictResponse(
                    cell_name=item.cell_name,
                    status=result["status"],
                    anomaly_label=result["anomaly_label"],
                    confidence=result["confidence"],
                    threshold_applied=threshold,
                    inference_time_ms=result["inference_time_ms"],
                )
            )

        total_elapsed_ms = (time.perf_counter() - batch_start) * 1000.0

        return BatchPredictResponse(
            total_cells=len(results),
            anomalies_detected=anomalies_count,
            results=results,
            total_batch_time_ms=round(total_elapsed_ms, 2),
        )
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Batch error: {str(e)}")


# ---------------------------------------------------------------------------
# Web Dashboard Read-Only Data & Allowlisted Plot Endpoints
# ---------------------------------------------------------------------------

def _load_json_artifact(filename: str):
    """Safely loads a JSON artifact file from artifacts/ if present."""
    path = ARTIFACTS_DIR / filename
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/dashboard-data", tags=["Dashboard"])
def get_dashboard_data():
    """
    Read-only endpoint serving real EDA summaries, holdout test metrics,
    training summary, fitted MinMaxScaler bounds (for exact browser-side GASF parity),
    and the allowlisted plot catalog for the /ui telemetry workstation.
    """
    _, scaler, device, _ = load_artifacts()

    scaler_meta = {
        "kpis": KPIS,
        "data_min": [round(float(v), 6) for v in scaler.data_min_],
        "data_max": [round(float(v), 6) for v in scaler.data_max_],
        "feature_range": [float(scaler.feature_range[0]), float(scaler.feature_range[1])],
    }

    plots_catalog = []
    for fname, meta in ALLOWED_PLOT_FILES.items():
        if (ARTIFACTS_DIR / fname).exists():
            plots_catalog.append({
                "filename": fname,
                "url": f"/api/plots/{fname}",
                **meta,
            })

    return {
        "device": str(device),
        "eda": _load_json_artifact("eda_summary.json"),
        "test_metrics": _load_json_artifact("test_metrics.json"),
        "training_summary": _load_json_artifact("training_summary.json"),
        "scaler": scaler_meta,
        "reference_samples": {
            "normal": SAMPLE_NORMAL_WINDOW,
            "anomaly": SAMPLE_ANOMALY_WINDOW,
        },
        "plots": plots_catalog,
    }


@app.get("/api/plots/{filename}", tags=["Dashboard"])
def get_plot_artifact(filename: str):
    """
    Serves strictly allowlisted PNG visualization plates from artifacts/.
    Model weights (.pt), scalers (.joblib), and arbitrary paths are always rejected.
    """
    if filename not in ALLOWED_PLOT_FILES:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Plot artifact not found.")

    plot_path = ARTIFACTS_DIR / filename
    if not plot_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Plot file missing on disk.")

    return FileResponse(path=str(plot_path), media_type="image/png")


# Mount the zero-build Web UI at /ui if present (keeps GET / JSON intact)
if WEB_DIR.exists():
    app.mount("/ui", StaticFiles(directory=str(WEB_DIR), html=True), name="ui")
