from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from database import (
    bulk_delete_predictions,
    delete_prediction,
    get_dashboard_stats,
    get_prediction_by_id,
    get_predictions,
    init_db,
    insert_prediction,
)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

FORECAST_FILE = BASE_DIR / "artifacts" / "sku_forecasts.csv"
METRICS_FILE = BASE_DIR / "artifacts" / "metrics.json"
HISTORY_FILE = BASE_DIR / "artifacts" / "history.csv"
DASHBOARD_FILE = BASE_DIR / "inventory_dashboard.html"


# --------------------------------------------------
# LOAD FORECAST DATA
# --------------------------------------------------

if not FORECAST_FILE.exists():
    raise RuntimeError(
        "Missing artifacts/sku_forecasts.csv. "
        "Add the generated forecast CSV before deployment."
    )

forecasts = pd.read_csv(FORECAST_FILE)

required_columns = [
    "sku",
    "desc",
    "forecast_date",
    "forecast_next_day",
    "forecast_horizon",
    "sale_probability",
    "method",
    "avg_daily",
    "resid_std",
]

missing_columns = [
    col for col in required_columns
    if col not in forecasts.columns
]

if missing_columns:
    raise RuntimeError(
        f"Missing columns in forecast CSV: {missing_columns}"
    )

forecasts["stock_code"] = forecasts["sku"].astype(int)
forecasts["desc"] = forecasts["desc"].fillna("").astype(str)
forecasts = forecasts.drop(columns=["sku"]).set_index("desc", drop=False)

# Precalculate catalog-level baseline stockout risk distribution
_def_lead = 3
_def_z = 1.65
_ltd = forecasts["forecast_next_day"] * _def_lead
_ss = _def_z * forecasts["resid_std"] * np.sqrt(_def_lead)
_rop = _ltd + _ss
_sim_on_hand = forecasts["avg_daily"] * 5
_cat_risk_arr = np.where(
    _sim_on_hand < _ltd,
    "HIGH",
    np.where(_sim_on_hand < _rop, "MEDIUM", "LOW"),
)
CATALOG_RISK_COUNTS = {
    "HIGH": int((_cat_risk_arr == "HIGH").sum()),
    "MEDIUM": int((_cat_risk_arr == "MEDIUM").sum()),
    "LOW": int((_cat_risk_arr == "LOW").sum()),
}


def build_model_intelligence() -> Dict[str, Any]:
    """Load evaluation metrics from artifacts/metrics.json and fit final Linear Regression map."""
    metrics_data: Dict[str, Any] = {}
    if METRICS_FILE.exists():
        with open(METRICS_FILE, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)

    best_regressor = metrics_data.get("best_regressor", "Decision Tree (depth 3)")
    regression_raw = metrics_data.get("regression", {})
    classification_raw = metrics_data.get("classification", {})

    regression_models: List[Dict[str, Any]] = []
    for name, vals in regression_raw.items():
        regression_models.append({
            "model": name,
            "mae": round(float(vals.get("MAE", 0.0)), 3),
            "rmse": round(float(vals.get("RMSE", 0.0)), 3),
            "is_best": name == best_regressor,
        })
    regression_models.sort(key=lambda item: item["rmse"])

    acc = float(classification_raw.get("Accuracy", 0.0))
    prec = float(classification_raw.get("Precision", 0.0))
    rec_score = float(classification_raw.get("Recall", 0.0))
    f1 = float(classification_raw.get("F1", 0.0))
    base_acc = float(classification_raw.get("Baseline accuracy (always 'no sale')", 0.0))

    lr_map: Dict[str, Any] = {
        "equation": "Linear regression data unavailable",
        "features": ["yesterday", "two_days_ago", "avg_last_3_days", "avg_so_far", "weekday"],
        "coefficients": {},
        "intercept": 0.0,
        "slope": 0.0,
        "fit_intercept": 0.0,
        "r2_stock_level": 0.0,
        "correlation": 0.0,
        "modeled_stock_codes": 0,
        "points": [],
        "trend_line": [],
        "ideal_line": [],
    }

    if HISTORY_FILE.exists():
        hist_df = pd.read_csv(HISTORY_FILE)
        hist_df["date"] = pd.to_datetime(hist_df["date"])
        wide = hist_df.pivot_table(index="date", columns="sku", values="qty", aggfunc="sum").fillna(0)
        n_days = len(wide)
        sale_days = (wide > 0).sum()
        keep = sale_days[sale_days >= 3].index

        rows: List[pd.DataFrame] = []
        for code in keep:
            s = wide[code]
            rows.append(
                pd.DataFrame(
                    {
                        "stock_code": int(code),
                        "day_no": range(n_days),
                        "qty": s.values,
                        "yesterday": s.shift(1).values,
                        "two_days_ago": s.shift(2).values,
                        "avg_last_3_days": s.shift(1).rolling(3).mean().values,
                        "avg_so_far": s.shift(1).expanding().mean().values,
                        "weekday": s.index.dayofweek,
                    }
                )
            )

        if rows:
            data = pd.concat(rows).dropna().reset_index(drop=True)
            features = ["yesterday", "two_days_ago", "avg_last_3_days", "avg_so_far", "weekday"]
            split = n_days - 4
            train_df = data[data["day_no"] < split]
            test_df = data[data["day_no"] >= split]

            # Fit OLS Linear Regression on train split to generate out-of-sample test predictions
            X_train = np.column_stack([np.ones(len(train_df)), train_df[features].values])
            beta_train, *_ = np.linalg.lstsq(X_train, train_df["qty"].values, rcond=None)
            X_test = np.column_stack([np.ones(len(test_df)), test_df[features].values])
            test_pred = np.clip(X_test @ beta_train, 0, None)

            # Fit final OLS Linear Regression across all available history
            X_all = np.column_stack([np.ones(len(data)), data[features].values])
            beta_final, *_ = np.linalg.lstsq(X_all, data["qty"].values, rcond=None)
            intercept_final = float(beta_final[0])
            coef_map = {feat: round(float(val), 4) for feat, val in zip(features, beta_final[1:])}

            names_map = dict(zip(forecasts["stock_code"], forecasts["desc"]))
            agg_df = (
                pd.DataFrame(
                    {
                        "stock_code": test_df["stock_code"].values,
                        "actual": test_df["qty"].values,
                        "predicted": test_pred,
                    }
                )
                .groupby("stock_code", as_index=False)
                .mean()
            )
            agg_df["product"] = agg_df["stock_code"].map(names_map).fillna("Unknown Item")
            agg_df = agg_df.sort_values("actual", ascending=False).reset_index(drop=True)

            x_vals = agg_df["actual"].values
            y_vals = agg_df["predicted"].values
            corr = float(np.corrcoef(x_vals, y_vals)[0, 1]) if len(x_vals) > 1 else 0.0

            # Fit 2D linear regression best-fit line across actual vs LR predicted
            X_2d = np.column_stack([np.ones(len(x_vals)), x_vals])
            b2d, *_ = np.linalg.lstsq(X_2d, y_vals, rcond=None)
            fit_intercept = float(b2d[0])
            slope = float(b2d[1])
            y_fit = fit_intercept + slope * x_vals
            ss_res = float(np.sum((y_vals - y_fit) ** 2))
            ss_tot = float(np.sum((y_vals - np.mean(y_vals)) ** 2))
            r2_stock = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

            max_x = float(max(np.max(x_vals), np.max(y_vals), 1.0))
            max_x_ceil = float(int(np.ceil(max_x)))

            points = [
                {
                    "stock_code": int(r.stock_code),
                    "product": str(r.product),
                    "actual": round(float(r.actual), 2),
                    "predicted": round(float(r.predicted), 2),
                    "actual_int": max(0, int(round(float(r.actual)))),
                    "predicted_int": max(1, int(round(float(r.predicted)))),
                }
                for r in agg_df.itertuples()
            ]

            eq = (
                f"ŷ = {coef_map['yesterday']:+.2f}·yesterday "
                f"{coef_map['two_days_ago']:+.2f}·two_days_ago "
                f"{coef_map['avg_last_3_days']:+.2f}·avg_3d "
                f"{coef_map['avg_so_far']:+.2f}·avg_so_far "
                f"{coef_map['weekday']:+.2f}·weekday "
                f"{intercept_final:+.2f}"
            )

            lr_map = {
                "equation": eq,
                "features": features,
                "coefficients": coef_map,
                "intercept": round(intercept_final, 4),
                "slope": round(slope, 4),
                "fit_intercept": round(fit_intercept, 4),
                "r2_stock_level": round(r2_stock, 3),
                "correlation": round(corr, 3),
                "modeled_stock_codes": int(len(agg_df)),
                "total_catalog_items": int(len(forecasts)),
                "points": points,
                "trend_line": [
                    {"x": 0.0, "y": round(max(0.0, fit_intercept), 2)},
                    {"x": max_x_ceil, "y": round(max(0.0, fit_intercept + slope * max_x_ceil), 2)},
                ],
                "ideal_line": [
                    {"x": 0.0, "y": 0.0},
                    {"x": max_x_ceil, "y": max_x_ceil},
                ],
            }

    return {
        "best_regressor": best_regressor,
        "classifier_model": "Logistic Regression (StandardScaler)",
        "fallback_model": "Average daily sales (< 3 sale days)",
        "regression_models": regression_models,
        "classification": {
            "accuracy": round(acc, 4),
            "accuracy_pct": int(round(acc * 100)),
            "precision": round(prec, 4),
            "precision_pct": int(round(prec * 100)),
            "recall": round(rec_score, 4),
            "recall_pct": int(round(rec_score * 100)),
            "f1": round(f1, 4),
            "f1_pct": int(round(f1 * 100)),
            "baseline_accuracy_pct": int(round(base_acc * 100)),
        },
        "linear_regression_map": lr_map,
    }


MODEL_INTELLIGENCE = build_model_intelligence()


# --------------------------------------------------
# LIFESPAN & DB SEEDING
# --------------------------------------------------

def seed_initial_history_if_empty() -> None:
    """Pre-seed database with a few realistic prediction records if empty."""
    stats = get_dashboard_stats(len(forecasts), CATALOG_RISK_COUNTS)
    if stats["total_saved_records"] > 0:
        return

    sample_items = [
        {"product": "Cool Lip", "on_hand": 25, "lead": 3},
        {"product": "Fresh Samosa", "on_hand": 90, "lead": 3},
        {"product": "Fortune Mustard Oil 1ltr", "on_hand": 18, "lead": 4},
        {"product": "Krushi Toor Dal 500 Gms", "on_hand": 8, "lead": 3},
        {"product": "MDH degi mirch 100 gm", "on_hand": 65, "lead": 2},
        {"product": "Maggi Noodles 280g", "on_hand": 12, "lead": 3},
    ]

    for item in sample_items:
        try:
            row = find_product(item["product"])
            next_day_pred = max(1, int(round(float(row.forecast_next_day))))
            horizon_7_pred = max(1, int(round(float(row.forecast_horizon))))
            lead_demand = max(1, int(round(next_day_pred * item["lead"])))
            safety_stock = max(1, int(round(1.65 * float(row.resid_std) * np.sqrt(item["lead"]))))
            reorder_point = lead_demand + safety_stock
            on_hand = max(0, int(round(float(item["on_hand"]))))
            if on_hand < lead_demand:
                risk = "HIGH"
            elif on_hand < reorder_point:
                risk = "MEDIUM"
            else:
                risk = "LOW"

            suggested_order = int(
                np.ceil(max(horizon_7_pred + safety_stock - on_hand, 0))
            )

            insert_prediction({
                "product_name": row.desc,
                "stock_code": int(row.stock_code),
                "current_stock": on_hand,
                "lead_time_days": item["lead"],
                "forecast_date": str(row.forecast_date),
                "forecast_next_day": next_day_pred,
                "forecast_7_days": horizon_7_pred,
                "sale_probability": float(row.sale_probability),
                "lead_time_demand": lead_demand,
                "safety_stock": safety_stock,
                "reorder_point": reorder_point,
                "stockout_risk": risk,
                "suggested_order": suggested_order,
                "forecast_method": f"Precomputed Stock Model ({row.method})",
            })
        except Exception:
            continue


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize MySQL database and tables
    init_db()
    seed_initial_history_if_empty()
    yield


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Grocery Demand Pulse API",
    description=(
        "Public API for next-day grocery demand forecasts, "
        "stockout-risk calculations, and persistent prediction history."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# REQUEST / RESPONSE MODELS
# --------------------------------------------------

class PredictRequest(BaseModel):
    product: str = Field(..., description="Product description or Stock Code")


class StockoutRequest(BaseModel):
    product: str = Field(..., description="Product description or Stock Code")
    on_hand: Optional[float] = Field(default=None, ge=0, description="On-hand inventory quantity")
    lead_time_days: int = Field(default=3, ge=1, le=60, description="Supplier lead time in days")


class CreatePredictionRequest(BaseModel):
    product: str = Field(..., description="Product description or Stock Code")
    on_hand: Optional[float] = Field(
        default=None,
        ge=0,
        description="Current stock on-hand quantity. If omitted, simulated default is used."
    )
    lead_time_days: int = Field(
        default=3,
        ge=1,
        le=60,
        description="Supplier lead time in days"
    )


class BulkDeleteRequest(BaseModel):
    ids: List[int] = Field(..., min_length=1, description="List of record IDs to delete")


# --------------------------------------------------
# PRODUCT SEARCH HELPER
# --------------------------------------------------

def find_product(product: str) -> pd.Series:
    """Find a product record by description or numeric Stock Code."""
    clean_p = product.strip()
    key = clean_p.casefold()

    matches = forecasts[forecasts["desc"].str.casefold() == key]

    if matches.empty and clean_p.isdigit():
        matches = forecasts[forecasts["stock_code"] == int(clean_p)]

    if matches.empty:
        # Partial match fallback if exact match wasn't found
        partial = forecasts[forecasts["desc"].str.contains(clean_p, case=False, na=False, regex=False)]
        if not partial.empty:
            return partial.iloc[0]

        raise HTTPException(
            status_code=404,
            detail=f"Product '{product}' not found. Use GET /search to find products.",
        )

    return matches.iloc[0]


# --------------------------------------------------
# FRONTEND DASHBOARD ROUTES
# --------------------------------------------------

NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


@app.get("/")
def root():
    """Serve the single-page dashboard HTML."""
    if not DASHBOARD_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Frontend dashboard HTML file not found."
        )
    return FileResponse(path=DASHBOARD_FILE, media_type="text/html", headers=NO_CACHE_HEADERS)


@app.get("/dashboard")
def dashboard():
    """Serve the single-page dashboard HTML."""
    if not DASHBOARD_FILE.exists():
        raise HTTPException(
            status_code=404,
            detail="Dashboard HTML file not found."
        )
    return FileResponse(path=DASHBOARD_FILE, media_type="text/html", headers=NO_CACHE_HEADERS)


# --------------------------------------------------
# HEALTH & METRICS ENDPOINTS
# --------------------------------------------------

@app.get("/health")
def health():
    """Health check endpoint confirming API status and dataset information."""
    return {
        "status": "ok",
        "project": "Grocery Demand Pulse",
        "version": "2.0.0",
        "products": int(len(forecasts)),
        "forecast_date": str(forecasts["forecast_date"].iloc[0]),
        "source": "precomputed Stock Code forecasts",
        "database": "mysql (persistent)",
    }


@app.get("/api/dashboard-stats")
def dashboard_stats():
    """Return live dashboard overview cards stats from database and catalog."""
    return get_dashboard_stats(
        total_products_count=len(forecasts),
        catalog_risks=CATALOG_RISK_COUNTS
    )


@app.get("/api/model-metrics")
def model_metrics():
    """Return ML model selection, error scores, accuracy, precision, and final Linear Regression map data."""
    return MODEL_INTELLIGENCE


# --------------------------------------------------
# PREDICTION HISTORY ENDPOINTS (CRUD)
# --------------------------------------------------

@app.get("/api/history")
def list_history(
    search: Optional[str] = Query(default=None, description="Search product name or Stock Code"),
    risk: Optional[str] = Query(default=None, description="Filter risk: HIGH, MEDIUM, LOW"),
    date_from: Optional[str] = Query(default=None, description="Start date filter YYYY-MM-DD"),
    date_to: Optional[str] = Query(default=None, description="End date filter YYYY-MM-DD"),
    sort: str = Query(default="desc", pattern="^(asc|desc)$", description="Sort order by date"),
    page: int = Query(default=1, ge=1, description="Page number"),
    limit: int = Query(default=10, ge=1, le=200, description="Records per page"),
):
    """Retrieve paginated prediction history with search and filtering."""
    return get_predictions(
        search=search,
        risk=risk,
        date_from=date_from,
        date_to=date_to,
        sort_order=sort,
        page=page,
        limit=limit,
    )


@app.get("/api/history/{record_id}")
def get_history_record(record_id: int):
    """Retrieve a single saved prediction record by its ID."""
    record = get_prediction_by_id(record_id)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record #{record_id} not found."
        )
    return record


@app.delete("/api/history/{record_id}")
def delete_history_record(record_id: int):
    """Permanently delete a single saved prediction record."""
    deleted = delete_prediction(record_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction record #{record_id} not found."
        )
    return {
        "status": "success",
        "message": f"Prediction record #{record_id} permanently deleted.",
        "id": record_id,
    }


@app.post("/api/history/bulk-delete")
def bulk_delete_history_records(req: BulkDeleteRequest):
    """Permanently delete multiple selected prediction records."""
    deleted_count = bulk_delete_predictions(req.ids)
    return {
        "status": "success",
        "message": f"Successfully deleted {deleted_count} record(s).",
        "deleted_count": deleted_count,
        "requested_ids": req.ids,
    }


@app.post("/api/predictions", status_code=status.HTTP_201_CREATED)
def generate_and_save_prediction(req: CreatePredictionRequest):
    """
    Generate demand forecast, compute stockout risk, persist result into database,
    and return the saved prediction record.
    """
    row = find_product(req.product)

    on_hand = (
        max(0, int(round(float(req.on_hand))))
        if req.on_hand is not None
        else max(1, int(round(float(row.avg_daily) * 5)))
    )

    next_day_pred = max(1, int(round(float(row.forecast_next_day))))
    horizon_7_pred = max(1, int(round(float(row.forecast_horizon))))
    lead_demand = max(1, int(round(next_day_pred * req.lead_time_days)))
    safety_stock = max(1, int(round(1.65 * float(row.resid_std) * np.sqrt(req.lead_time_days))))
    reorder_point = lead_demand + safety_stock

    if on_hand < lead_demand:
        risk = "HIGH"
    elif on_hand < reorder_point:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    suggested_order = int(
        np.ceil(max(horizon_7_pred + safety_stock - on_hand, 0))
    )

    method_label = f"Precomputed Stock Model ({row.method})"

    record = insert_prediction({
        "product_name": row.desc,
        "stock_code": int(row.stock_code),
        "current_stock": on_hand,
        "lead_time_days": req.lead_time_days,
        "forecast_date": str(row.forecast_date),
        "forecast_next_day": next_day_pred,
        "forecast_7_days": horizon_7_pred,
        "sale_probability": float(row.sale_probability),
        "lead_time_demand": lead_demand,
        "safety_stock": safety_stock,
        "reorder_point": reorder_point,
        "stockout_risk": risk,
        "suggested_order": suggested_order,
        "forecast_method": method_label,
    })

    return {
        "status": "success",
        "message": "Prediction generated and saved permanently to database.",
        "record": record,
    }


# --------------------------------------------------
# PRODUCTS & SEARCH ENDPOINTS
# --------------------------------------------------

@app.get("/products")
def products(
    limit: int = Query(default=20, ge=1, le=1000)
):
    """Return top products sorted by next-day forecast."""
    data = forecasts.sort_values(
        "forecast_next_day",
        ascending=False
    ).head(limit)

    return [
        {
            "stock_code": int(row.stock_code),
            "product": row.desc,
            "forecast_next_day": max(1, int(round(float(row.forecast_next_day)))),
            "forecast_7_days": max(1, int(round(float(row.forecast_horizon)))),
            "avg_daily": max(1, int(round(float(row.avg_daily)))),
        }
        for row in data.itertuples()
    ]


@app.get("/search")
def search(
    q: str = Query(..., min_length=1),
    limit: int = Query(default=20, ge=1, le=200)
):
    """Find products and Stock Codes matching search query."""
    clean_q = q.strip()
    if clean_q.isdigit():
        hits = forecasts[forecasts["stock_code"].astype(str).str.contains(clean_q)]
    else:
        hits = forecasts[
            forecasts["desc"].str.contains(clean_q, case=False, na=False, regex=False)
        ]

    hits = hits.head(limit)
    return [
        {
            "stock_code": int(row.stock_code),
            "product": row.desc,
            "avg_daily": max(1, int(round(float(row.avg_daily)))),
            "forecast_next_day": max(1, int(round(float(row.forecast_next_day)))),
        }
        for row in hits.itertuples()
    ]


# --------------------------------------------------
# LEGACY / COMPATIBILITY PREDICTION ENDPOINTS
# --------------------------------------------------

@app.get("/predict")
def predict_get(
    product: str = Query(..., description="Product description or Stock Code")
):
    """GET prediction for product."""
    row = find_product(product)
    return {
        "stock_code": int(row.stock_code),
        "product": row.desc,
        "forecast_date": str(row.forecast_date),
        "forecast_next_day": max(1, int(round(float(row.forecast_next_day)))),
        "forecast_7_days": max(1, int(round(float(row.forecast_horizon)))),
        "sale_probability_pct": max(1, int(round(float(row.sale_probability) * 100))),
        "method": str(row.method),
    }


@app.post("/predict")
def predict_post(req: PredictRequest):
    """POST prediction for product."""
    row = find_product(req.product)
    return {
        "stock_code": int(row.stock_code),
        "product": row.desc,
        "forecast_date": str(row.forecast_date),
        "forecast_next_day": max(1, int(round(float(row.forecast_next_day)))),
        "forecast_7_days": max(1, int(round(float(row.forecast_horizon)))),
        "sale_probability_pct": max(1, int(round(float(row.sale_probability) * 100))),
        "method": str(row.method),
    }


@app.post("/stockout-risk")
def stockout_risk(req: StockoutRequest):
    """Calculate stockout risk given inventory and lead time parameters."""
    row = find_product(req.product)

    on_hand = (
        max(0, int(round(float(req.on_hand))))
        if req.on_hand is not None
        else max(1, int(round(float(row.avg_daily) * 5)))
    )

    next_day_pred = max(1, int(round(float(row.forecast_next_day))))
    horizon_7_pred = max(1, int(round(float(row.forecast_horizon))))
    lead_demand = max(1, int(round(next_day_pred * req.lead_time_days)))
    safety_stock = max(1, int(round(1.65 * float(row.resid_std) * np.sqrt(req.lead_time_days))))
    reorder_point = lead_demand + safety_stock

    if on_hand < lead_demand:
        risk = "HIGH"
    elif on_hand < reorder_point:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    suggested_order = int(
        np.ceil(max(horizon_7_pred + safety_stock - on_hand, 0))
    )

    return {
        "stock_code": int(row.stock_code),
        "product": row.desc,
        "on_hand": on_hand,
        "on_hand_is_simulated": req.on_hand is None,
        "lead_time_demand": lead_demand,
        "safety_stock": safety_stock,
        "reorder_point": reorder_point,
        "risk": risk,
        "suggested_order": suggested_order,
    }


@app.get("/forecasts")
def all_forecasts(
    limit: int = Query(default=100, ge=1, le=1000)
):
    """Return table of Stock Code forecasts as clean whole numbers."""
    data = forecasts.sort_values(
        "forecast_next_day",
        ascending=False
    ).head(limit)

    return [
        {
            "stock_code": int(row.stock_code),
            "desc": row.desc,
            "sales_days": int(row.sales_days) if pd.notna(row.sales_days) else 0,
            "total_qty": max(0, int(round(float(row.total_qty)))) if pd.notna(row.total_qty) else 0,
            "avg_daily": max(1, int(round(float(row.avg_daily)))),
            "method": str(row.method),
            "forecast_next_day": max(1, int(round(float(row.forecast_next_day)))),
            "sale_probability_pct": max(1, int(round(float(row.sale_probability) * 100))),
            "forecast_horizon": max(1, int(round(float(row.forecast_horizon)))),
            "forecast_date": str(row.forecast_date),
        }
        for row in data.itertuples()
    ]
