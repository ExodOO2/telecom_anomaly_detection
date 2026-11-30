/**
 * Typed HTTP API client for the Telecom QoS Anomaly Detection FastAPI microservice.
 * Captures X-Process-Time-Ms server timing headers cleanly alongside JSON payloads.
 */

const API_BASE = "";

async function requestJson(path, options = {}) {
  const t0 = performance.now();
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  const clientMs = performance.now() - t0;
  const serverHeader = response.headers.get("X-Process-Time-Ms");
  const serverMs = serverHeader !== null ? parseFloat(serverHeader) : null;

  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const errBody = await response.json();
      detail = errBody.detail || detail;
    } catch {
      // Ignore non-JSON error payloads
    }
    throw new Error(detail);
  }

  const data = await response.json();
  return { data, serverMs, clientMs };
}

export async function fetchHealth() {
  return requestJson("/health", { method: "GET" });
}

export async function fetchDashboardData() {
  return requestJson("/api/dashboard-data", { method: "GET" });
}

export async function postPredict({ cell_name, threshold = 0.5, window }) {
  return requestJson("/predict", {
    method: "POST",
    body: JSON.stringify({
      cell_name,
      threshold,
      window: window.map((step) => ({
        PRBUsageDL: Number(step.PRBUsageDL),
        meanThr_DL: Number(step.meanThr_DL),
        meanUE_DL: Number(step.meanUE_DL),
      })),
    }),
  });
}

export async function postBatchPredict(requests) {
  const cleanRequests = requests.map((req) => ({
    cell_name: req.cell_name,
    threshold: req.threshold ?? 0.5,
    window: req.window.map((step) => ({
      PRBUsageDL: Number(step.PRBUsageDL),
      meanThr_DL: Number(step.meanThr_DL),
      meanUE_DL: Number(step.meanUE_DL),
    })),
  }));

  return requestJson("/predict/batch", {
    method: "POST",
    body: JSON.stringify({ requests: cleanRequests }),
  });
}
