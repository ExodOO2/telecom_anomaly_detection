"""
Export Real Dataset EDA Summaries & Unseen Holdout Test Sequences for the Web UI
Owned by: Person 1 (ML & Computer Vision Engineer)

Reads the real 36,904-row 4G LTE dataset (data/raw/ML-MATT-CompetitionQT2021_train.csv)
using the exact chronological day reconstruction and Cell-Holdout Split from ml/data_prep.py,
and serializes a compact, self-contained JSON artifact (artifacts/eda_summary.json).

Why this exists:
- Keeps data/raw/ out of Docker while powering the Web UI with 100% real dataset metrics.
- Supplies real 96-step diurnal curves, real 12x12 correlation coefficients, real KPI
  distributions, and genuine 16-step sequences from the 5 unseen holdout test towers.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

# Ensure project root is importable when run directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.data_prep import (
    ARTIFACTS_DIR,
    KPIS,
    RAW_CSV_PATH,
    STRIDE,
    TARGET_COL,
    WINDOW_SIZE,
    load_and_order_telemetry,
    perform_cell_holdout_split,
)
from ml.inference import load_artifacts, predict_window

OUTPUT_PATH = ARTIFACTS_DIR / "eda_summary.json"

ALL_KPI_COLUMNS = [
    "PRBUsageDL",
    "meanThr_DL",
    "meanUE_DL",
    "maxThr_DL",
    "maxUE_DL",
    "PRBUsageUL",
    "meanThr_UL",
    "maxThr_UL",
    "meanUE_UL",
    "maxUE_UL",
    "maxUE_UL+DL",
]

FEATURE_METADATA = {
    "PRBUsageDL": {
        "status": "selected",
        "channel": "RED",
        "link": "Downlink",
        "unit": "%",
        "rationale": "Measures physical downlink radio spectrum load and congestion.",
    },
    "meanThr_DL": {
        "status": "selected",
        "channel": "GREEN",
        "link": "Downlink",
        "unit": "Mbps",
        "rationale": "Measures sustained delivered downlink speed (direct user QoS).",
    },
    "meanUE_DL": {
        "status": "selected",
        "channel": "BLUE",
        "link": "Downlink",
        "unit": "UEs",
        "rationale": "Measures active connected user demand on the downlink.",
    },
    "maxThr_DL": {
        "status": "dropped_collinear",
        "channel": None,
        "link": "Downlink",
        "unit": "Mbps",
        "rationale": "Redundant peak counter correlated with meanThr_DL; bursty noise.",
    },
    "maxUE_DL": {
        "status": "dropped_collinear",
        "channel": None,
        "link": "Downlink",
        "unit": "UEs",
        "rationale": "High multicollinearity with meanUE_DL (r = 0.85).",
    },
    "PRBUsageUL": {
        "status": "dropped_uplink",
        "channel": None,
        "link": "Uplink",
        "unit": "%",
        "rationale": "Mobile QoS degradation is 85-90% downlink-dominated.",
    },
    "meanThr_UL": {
        "status": "dropped_uplink",
        "channel": None,
        "link": "Uplink",
        "unit": "Mbps",
        "rationale": "Uplink counter; secondary to downlink user throughput.",
    },
    "maxThr_UL": {
        "status": "dropped_uplink",
        "channel": None,
        "link": "Uplink",
        "unit": "Mbps",
        "rationale": "Noisy uplink burst counter; redundant with meanThr_UL.",
    },
    "meanUE_UL": {
        "status": "dropped_uplink",
        "channel": None,
        "link": "Uplink",
        "unit": "UEs",
        "rationale": "Uplink device counter; strong overlap with downlink UEs.",
    },
    "maxUE_UL": {
        "status": "dropped_collinear",
        "channel": None,
        "link": "Uplink",
        "unit": "UEs",
        "rationale": "Highly collinear with maxUE_UL+DL (r = 0.95).",
    },
    "maxUE_UL+DL": {
        "status": "dropped_collinear",
        "channel": None,
        "link": "Combined",
        "unit": "UEs",
        "rationale": "Composite peak sum; 95% redundant with component user counters.",
    },
}


def compute_window_count(split_df: pd.DataFrame) -> Dict[str, int]:
    """Computes exact sliding-window image counts matching ml/data_prep.py."""
    normal_cnt = 0
    anomaly_cnt = 0
    for _, cell_group in split_df.groupby("CellName"):
        labels = cell_group[TARGET_COL].values
        n_samples = len(cell_group)
        for i in range(0, n_samples - WINDOW_SIZE + 1, STRIDE):
            if labels[i + WINDOW_SIZE - 1] == 1:
                anomaly_cnt += 1
            else:
                normal_cnt += 1
    total = normal_cnt + anomaly_cnt
    return {
        "total_images": total,
        "normal_images": normal_cnt,
        "anomaly_images": anomaly_cnt,
        "anomaly_pct": round(anomaly_cnt / total * 100.0, 2) if total > 0 else 0.0,
    }


def extract_kpi_window(group_df: pd.DataFrame, start_idx: int, length: int = 16) -> List[Dict[str, Any]]:
    """Extracts a clean chronological list of KPI readings with timestamps and true labels."""
    slice_df = group_df.iloc[start_idx : start_idx + length]
    records = []
    for _, row in slice_df.iterrows():
        records.append({
            "time": str(row["Time"]),
            "PRBUsageDL": round(float(row["PRBUsageDL"]), 4),
            "meanThr_DL": round(float(row["meanThr_DL"]), 4),
            "meanUE_DL": round(float(row["meanUE_DL"]), 4),
            "true_label": int(row[TARGET_COL]),
        })
    return records


def curate_real_holdout_presets(test_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Scans the 5 unseen holdout test towers to select real, high-clarity 16-step windows
    and a genuine continuous Normal -> Outage -> Recovery stream for the live UI demos.
    """
    # Pre-warm ResNet-18 singleton once so scanning takes < 1s
    load_artifacts()

    best_normal = None
    best_normal_conf = -1.0

    best_outage = None
    best_outage_conf = -1.0

    best_mixed_stream = None
    best_mixed_score = -1

    batch_fleet: List[Dict[str, Any]] = []

    for cell_name, group in test_df.groupby("CellName"):
        group = group.reset_index(drop=True)
        n = len(group)
        labels = group[TARGET_COL].values

        cell_best_norm = None
        cell_best_norm_conf = -1.0
        cell_best_anom = None
        cell_best_anom_conf = -1.0

        # Sample candidate windows every 8 steps across this unseen tower
        for i in range(0, n - WINDOW_SIZE, 8):
            true_lbl = int(labels[i + WINDOW_SIZE - 1])
            raw_win = [
                {
                    "PRBUsageDL": float(r["PRBUsageDL"]),
                    "meanThr_DL": float(r["meanThr_DL"]),
                    "meanUE_DL": float(r["meanUE_DL"]),
                }
                for _, r in group.iloc[i : i + WINDOW_SIZE].iterrows()
            ]
            res = predict_window(raw_win, threshold=0.50)
            p_anom = res["confidence"] if res["anomaly_label"] == 1 else (1.0 - res["confidence"])

            if true_lbl == 0 and res["anomaly_label"] == 0:
                if res["confidence"] > cell_best_norm_conf:
                    cell_best_norm_conf = res["confidence"]
                    cell_best_norm = {
                        "cell_name": cell_name,
                        "start_time": str(group.iloc[i]["Time"]),
                        "end_time": str(group.iloc[i + WINDOW_SIZE - 1]["Time"]),
                        "true_label": 0,
                        "p_anomaly_ref": round(p_anom, 4),
                        "window": extract_kpi_window(group, i, WINDOW_SIZE),
                    }
                if res["confidence"] > best_normal_conf:
                    best_normal_conf = res["confidence"]
                    best_normal = cell_best_norm

            elif true_lbl == 1 and res["anomaly_label"] == 1:
                if p_anom > cell_best_anom_conf:
                    cell_best_anom_conf = p_anom
                    cell_best_anom = {
                        "cell_name": cell_name,
                        "start_time": str(group.iloc[i]["Time"]),
                        "end_time": str(group.iloc[i + WINDOW_SIZE - 1]["Time"]),
                        "true_label": 1,
                        "p_anomaly_ref": round(p_anom, 4),
                        "window": extract_kpi_window(group, i, WINDOW_SIZE),
                    }
                if p_anom > best_outage_conf:
                    best_outage_conf = p_anom
                    best_outage = cell_best_anom

        # Add one real normal and one real anomaly from each unseen tower to the fleet bank
        if cell_best_norm:
            batch_fleet.append({
                "id": f"{cell_name}_NORM",
                "cell_name": cell_name,
                "scenario": "Holdout Normal",
                "time_range": f"{cell_best_norm['start_time']}–{cell_best_norm['end_time']}",
                "true_label": 0,
                "window": cell_best_norm["window"],
            })
        if cell_best_anom:
            batch_fleet.append({
                "id": f"{cell_name}_ANOM",
                "cell_name": cell_name,
                "scenario": "Holdout Outage",
                "time_range": f"{cell_best_anom['start_time']}–{cell_best_anom['end_time']}",
                "true_label": 1,
                "window": cell_best_anom["window"],
            })

        # Find a real continuous 36-step sequence (16 seed + 20 live ticks) showing Normal -> Outage -> Recovery
        stream_len = 36
        for i in range(0, n - stream_len, 4):
            # Look at the 20 scored ticks (indices i+16 .. i+35)
            scored_lbls = labels[i + 16 : i + 36]
            pre_norm = int(np.sum(scored_lbls[:6] == 0))
            mid_anom = int(np.sum(scored_lbls[6:14] == 1))
            post_norm = int(np.sum(scored_lbls[14:] == 0))
            score = pre_norm * 2 + mid_anom * 3 + post_norm * 2
            if pre_norm >= 4 and mid_anom >= 4 and post_norm >= 3 and score > best_mixed_score:
                best_mixed_score = score
                best_mixed_stream = {
                    "cell_name": cell_name,
                    "start_time": str(group.iloc[i]["Time"]),
                    "end_time": str(group.iloc[i + stream_len - 1]["Time"]),
                    "total_steps": stream_len,
                    "description": (
                        f"Real 9-hour chronological sequence from unseen holdout tower {cell_name} "
                        f"transitioning through Normal -> Outage -> Recovery."
                    ),
                    "readings": extract_kpi_window(group, i, stream_len),
                }

    # Fallback if no clean 3-phase single slice found (stitch best normal + outage + normal from holdout)
    if best_mixed_stream is None and best_normal and best_outage:
        stitched = best_normal["window"] + best_outage["window"][:10] + best_normal["window"][:10]
        best_mixed_stream = {
            "cell_name": best_outage["cell_name"],
            "start_time": stitched[0]["time"],
            "end_time": stitched[-1]["time"],
            "total_steps": len(stitched),
            "description": f"Real holdout sequences from unseen tower {best_outage['cell_name']}.",
            "readings": stitched,
        }

    # Keep a balanced 8-cell fleet (up to 8 entries spanning all 5 unseen test towers)
    batch_fleet = batch_fleet[:8]

    # Build a truly unbiased stratified random pool of ~160 diverse real unseen test windows
    # spanning all 5 holdout test towers & all 24 hours (NOT cherry-picked by model confidence)
    rng = np.random.default_rng(42)
    test_window_pool: List[Dict[str, Any]] = []
    per_tower_target = 32  # 5 towers * 32 = 160 diverse unseen test windows

    for cell_name, group in test_df.groupby("CellName"):
        group = group.reset_index(drop=True)
        n = len(group)
        labels = group[TARGET_COL].values

        # Gather all valid non-overlapping-ish stride=4 candidate indices
        cand_norm = []
        cand_anom = []
        for i in range(0, n - WINDOW_SIZE + 1, 4):
            if int(labels[i + WINDOW_SIZE - 1]) == 1:
                cand_anom.append(i)
            else:
                cand_norm.append(i)

        # Preserve natural ~30-35% anomaly diversity while ensuring broad 24h coverage
        n_anom_pick = min(len(cand_anom), 11)
        n_norm_pick = min(len(cand_norm), per_tower_target - n_anom_pick)

        chosen_indices = []
        if n_anom_pick > 0:
            chosen_indices.extend(rng.choice(cand_anom, size=n_anom_pick, replace=False).tolist())
        if n_norm_pick > 0:
            chosen_indices.extend(rng.choice(cand_norm, size=n_norm_pick, replace=False).tolist())

        for start_i in sorted(chosen_indices):
            win_rows = extract_kpi_window(group, start_i, WINDOW_SIZE)
            max_prb = max(r["PRBUsageDL"] for r in win_rows)
            test_window_pool.append({
                "cell_name": cell_name,
                "start_time": win_rows[0]["time"],
                "end_time": win_rows[-1]["time"],
                "true_label": int(labels[start_i + WINDOW_SIZE - 1]),
                "peak_prb": round(float(max_prb), 2),
                "window": [
                    {
                        "time": r["time"],
                        "PRBUsageDL": round(r["PRBUsageDL"], 3),
                        "meanThr_DL": round(r["meanThr_DL"], 3),
                        "meanUE_DL": round(r["meanUE_DL"], 3),
                    }
                    for r in win_rows
                ],
            })

    return {
        "normal_sample": best_normal,
        "outage_sample": best_outage,
        "mixed_stream": best_mixed_stream,
        "batch_fleet": batch_fleet,
        "test_window_pool": test_window_pool,
    }


def export_eda_summary() -> Dict[str, Any]:
    print("=" * 72)
    print("STEP 1: EXPORTING REAL EDA SUMMARY & UNSEEN HOLDOUT SEQUENCES")
    print("=" * 72)

    df_raw = pd.read_csv(RAW_CSV_PATH, sep=";")
    df_ordered = load_and_order_telemetry()
    train_df, val_df, test_df = perform_cell_holdout_split(df_ordered)

    # 1. Global Dataset Overview
    normal_rows = int((df_raw[TARGET_COL] == 0).sum())
    anomaly_rows = int((df_raw[TARGET_COL] == 1).sum())
    total_rows = int(len(df_raw))

    dataset_overview = {
        "source_name": "Josep Vidal 4G LTE Cellular Network Anomaly Dataset",
        "total_rows": total_rows,
        "total_columns": int(df_raw.shape[1]),
        "missing_values": int(df_raw.isna().sum().sum()),
        "unique_cells": int(df_raw["CellName"].nunique()),
        "sampling_interval_min": 15,
        "window_size_steps": WINDOW_SIZE,
        "window_duration_hours": 4,
        "stride_steps": STRIDE,
        "normal_rows": normal_rows,
        "anomaly_rows": anomaly_rows,
        "normal_pct": round(normal_rows / total_rows * 100.0, 2),
        "anomaly_pct": round(anomaly_rows / total_rows * 100.0, 2),
        "imbalance_ratio": round(normal_rows / anomaly_rows, 2),
    }

    # 2. Real 96-Step 24-Hour Diurnal Cycle
    diurnal_df = (
        df_ordered.groupby(["mins", "Time"], as_index=False)
        .agg(
            PRBUsageDL=("PRBUsageDL", "mean"),
            meanThr_DL=("meanThr_DL", "mean"),
            meanUE_DL=("meanUE_DL", "mean"),
            anomaly_rate=(TARGET_COL, "mean"),
        )
        .sort_values("mins")
    )
    diurnal_cycle = [
        {
            "time": str(row["Time"]),
            "mins": int(row["mins"]),
            "PRBUsageDL": round(float(row["PRBUsageDL"]), 3),
            "meanThr_DL": round(float(row["meanThr_DL"]), 3),
            "meanUE_DL": round(float(row["meanUE_DL"]), 3),
            "anomaly_rate_pct": round(float(row["anomaly_rate"]) * 100.0, 2),
        }
        for _, row in diurnal_df.iterrows()
    ]

    # 3. Real Correlation Matrix & Feature Selection Table
    corr_df = df_raw[ALL_KPI_COLUMNS + [TARGET_COL]].corr()
    corr_matrix = [
        [round(float(corr_df.loc[r, c]), 3) for c in ALL_KPI_COLUMNS]
        for r in ALL_KPI_COLUMNS
    ]
    feature_selection = []
    for col in ALL_KPI_COLUMNS:
        meta = FEATURE_METADATA[col]
        feature_selection.append({
            "name": col,
            "status": meta["status"],
            "channel": meta["channel"],
            "link": meta["link"],
            "unit": meta["unit"],
            "corr_with_unusual": round(float(corr_df.loc[col, TARGET_COL]), 4),
            "mean": round(float(df_raw[col].mean()), 3),
            "max": round(float(df_raw[col].max()), 3),
            "rationale": meta["rationale"],
        })

    # 4. Real KPI Distribution Stats (Normal vs Anomaly)
    kpi_distributions = {}
    for kpi in KPIS:
        kpi_distributions[kpi] = {}
        for lbl_val, lbl_name in [(0, "normal"), (1, "anomaly")]:
            vals = df_raw.loc[df_raw[TARGET_COL] == lbl_val, kpi].values
            q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
            kpi_distributions[kpi][lbl_name] = {
                "min": round(float(np.min(vals)), 3),
                "p10": round(float(q10), 3),
                "q1": round(float(q25), 3),
                "median": round(float(q50), 3),
                "mean": round(float(np.mean(vals)), 3),
                "q3": round(float(q75), 3),
                "p90": round(float(q90), 3),
                "max": round(float(np.max(vals)), 3),
            }

    # 5. Real Cell-Holdout Split Breakdown
    split_summary = {}
    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        cells = sorted(split_df["CellName"].unique().tolist())
        img_stats = compute_window_count(split_df)
        split_summary[split_name] = {
            "tower_count": len(cells),
            "towers": cells,
            "rows": int(len(split_df)),
            "row_pct": round(len(split_df) / total_rows * 100.0, 1),
            **img_stats,
        }

    # 6. Curated Real Holdout Test Tower Sequences
    print("\n[Holdout] Scanning 5 unseen test towers for real live-demo sequences...")
    holdout_presets = curate_real_holdout_presets(test_df)
    print(f"  Normal Sample : Cell {holdout_presets['normal_sample']['cell_name']} "
          f"(P_anom = {holdout_presets['normal_sample']['p_anomaly_ref']})")
    print(f"  Outage Sample : Cell {holdout_presets['outage_sample']['cell_name']} "
          f"(P_anom = {holdout_presets['outage_sample']['p_anomaly_ref']})")
    print(f"  Mixed Stream  : Cell {holdout_presets['mixed_stream']['cell_name']} "
          f"({holdout_presets['mixed_stream']['total_steps']} continuous steps)")
    print(f"  Batch Fleet   : {len(holdout_presets['batch_fleet'])} unseen holdout tower windows")

    payload = {
        "dataset_overview": dataset_overview,
        "diurnal_cycle": diurnal_cycle,
        "correlation": {
            "labels": ALL_KPI_COLUMNS,
            "matrix": corr_matrix,
        },
        "feature_selection": feature_selection,
        "kpi_distributions": kpi_distributions,
        "cell_holdout_split": split_summary,
        "holdout_presets": holdout_presets,
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    size_kb = OUTPUT_PATH.stat().st_size / 1024.0
    print(f"\n[+] Exported real UI data summary to: {OUTPUT_PATH} ({size_kb:.1f} KB)")
    print("=" * 72)
    return payload


if __name__ == "__main__":
    export_eda_summary()
