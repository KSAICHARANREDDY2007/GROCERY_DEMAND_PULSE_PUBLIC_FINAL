# Grocery Demand Pulse — AI-Powered Demand Forecasting & Inventory Intelligence

A modern, production-ready, single-page grocery demand forecasting and inventory intelligence application built with **FastAPI**, **MySQL**, and vanilla **HTML5 / CSS3 / JavaScript** with **Chart.js**.

---

## Key Features

1. **Single-Page SaaS Architecture**:
   - Live demand forecasting without page reloads or navigation.
   - Real-time stockout risk calculation (High, Medium, Low).
   - Dynamic safety stock and reorder point (ROP) calculation.
   - Interactive Chart.js visualizations for demand and inventory buffers.

2. **Persistent Database Storage (MySQL)**:
   - Dedicated InnoDB table `prediction_history` with indexed queries.
   - Persists all predictions, inventory parameters, and model outputs.
   - Survives server restarts and container rebuilds.
   - Configured via environment variables (`MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`) or `.env`.

3. **Complete CRUD History Management**:
   - Paginated history table with live search and risk filtering.
   - Date range filters and ascending/descending sort.
   - Detailed inspection modal showing full inputs and outputs.
   - Permanent individual record deletion and bulk deletion with safe confirmation dialogs.

4. **100% Backward-Compatible API**:
   - Preserves all original endpoints (`/health`, `/products`, `/search`, `/predict`, `/stockout-risk`, `/forecasts`).

---

## Local Setup & Run

### 1. Prerequisites
- Python 3.10+ (tested up to Python 3.14)
- Pip

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Start the Application
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### 4. Access the Dashboard
- **Web Dashboard**: `http://localhost:8000/` or `http://localhost:8000/dashboard`
- **Interactive OpenAPI Docs**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/health`

---

## Automated Acceptance Testing
Run the comprehensive end-to-end verification test suite:
```bash
python test_e2e.py
```
This tests:
1. Endpoint health and stats calculation.
2. Generating predictions with custom inventory inputs.
3. Database insertion and index retrieval.
4. Data persistence across server restarts.
5. Inspecting record details.
6. Permanent record deletion and 404 verification.
7. Bulk record deletion.

---

## Render Deployment Instructions

### Option A: Render Blueprint (Using `render.yaml`)
1. Push your repository to GitHub.
2. In [Render Dashboard](https://dashboard.render.com), click **New +** → **Blueprint**.
3. Select your repository. Render automatically reads `render.yaml`.
4. Click **Apply**.

### Option B: Manual Web Service Setup
1. In Render Dashboard, click **New +** → **Web Service**.
2. Connect your GitHub repository.
3. Configure settings:
   - **Name**: `grocery-demand-pulse`
   - **Environment**: `Python`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path**: `/health`
4. **MySQL Environment Variables**:
   - Set `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, and `MYSQL_DATABASE` (or `MYSQL_URL`).
5. Click **Create Web Service**.

---

## API Documentation

### History & Persistence Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/dashboard-stats` | Returns overview metrics (predictions count, catalog size, risk counts). |
| `GET` | `/api/history` | Paginated prediction history (`search`, `risk`, `date_from`, `date_to`, `sort`, `page`, `limit`). |
| `GET` | `/api/history/{record_id}` | Retrieve full details of a saved prediction record. |
| `POST` | `/api/predictions` | Generate forecast, compute stockout risk, persist in MySQL, and return saved record. |
| `DELETE` | `/api/history/{record_id}` | Permanently delete a prediction record. |
| `POST` | `/api/history/bulk-delete` | Delete multiple records by ID list (`{"ids": [...]}`). |

### Existing Forecast Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | API and model status check. |
| `GET` | `/products` | Top products by forecasted demand. |
| `GET` | `/search?q=...` | Search products by name or SKU. |
| `GET` / `POST` | `/predict` | Raw next-day and 7-day demand predictions. |
| `POST` | `/stockout-risk` | Compute stockout risk given inventory and lead-time. |
| `GET` | `/forecasts` | Full SKU forecast dataset. |
