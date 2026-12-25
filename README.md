# Grocery Demand Pulse

**AI/ML-powered Grocery Demand Forecasting & Inventory Intelligence**

🌐 **Website:** [Open Grocery Demand Pulse](YOUR_WEBSITE_URL)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![MySQL](https://img.shields.io/badge/MySQL-4479A1?logo=mysql&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black)
![Status](https://img.shields.io/badge/Status-Active%20Development-orange)

## Overview

Grocery Demand Pulse is a full-stack, machine learning-powered demand forecasting and inventory intelligence application designed to help grocery retailers make informed replenishment decisions.

The system combines historical sales data, SKU-level demand forecasting, inventory planning, stockout-risk analysis, a REST API, persistent database storage, and an interactive dashboard to answer three practical questions:

- What products are likely to be in demand?
- When might inventory run out?
- How much stock should be ordered?

The project aims to convert raw grocery sales data into actionable inventory insights, reducing reliance on manual estimation and helping retailers plan stock more effectively.

> **Development status:** Grocery Demand Pulse is currently a development-stage prototype. It is actively being improved toward market readiness and is not yet production-ready. The included forecasts are historical examples, not live operational predictions.

## Problem Statement

Grocery stores need to maintain the right balance between product availability and overstocking. Understocking can lead to missed sales and customer dissatisfaction, whereas overstocking can increase storage costs, product expiry, and waste.

Traditional inventory management often relies on manual decisions or simple historical averages. Grocery Demand Pulse explores a data-driven approach by combining machine learning with inventory management calculations and making the results accessible through a single dashboard.

## Key Features

- **Product-level demand forecasting:** Next-day and seven-day demand estimates for individual SKUs.
- **Product search:** Search grocery items by product name or numeric stock code.
- **Stockout-risk classification:** Classify products into High, Medium, or Low risk based on stock, forecast demand, and supplier lead time.
- **Safety stock calculation:** Estimate inventory buffers using forecast uncertainty.
- **Reorder point calculation:** Identify inventory levels where replenishment should be considered.
- **Suggested order quantities:** Calculate the number of units to replenish based on expected demand and available stock.
- **What-if analysis:** Explore how changes in stock or supplier delays affect risk and inventory coverage.
- **Interactive dashboard:** Visualize demand patterns, inventory indicators, prediction results, risk distributions, and model performance using charts.
- **Persistent prediction history:** Save and retrieve records from a MySQL database, with search, date and risk filtering, sorting, and pagination.
- **Purchase-order CSV export:** Export replenishment recommendations with estimated INR costs for review. This does not submit actual purchase orders.
- **Model intelligence:** Display evaluation metrics, regression-model comparisons, and classifier diagnostics.
- **REST API:** Provide structured access to prediction, inventory analysis, product search, and history endpoints.

## Technology Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| Programming language | Python | Machine learning, data analysis, backend logic |
| Machine learning | scikit-learn | Regression, classification, preprocessing, evaluation |
| Algorithms | Linear Regression, Decision Tree Regressor, Logistic Regression | Demand forecasting and sale/no-sale experiments |
| Data processing | pandas, NumPy | Dataset preprocessing, aggregation, feature engineering, mathematical calculations |
| Model development | Jupyter Notebook | Reproducible training and experiments |
| Data visualization | Matplotlib | Model evaluation and analysis |
| Backend framework | FastAPI | REST API and backend services |
| API server | Uvicorn | ASGI application server |
| Input validation | Pydantic | Request models and validation |
| Database | MySQL (InnoDB) | Persistent prediction history |
| Database connectivity | PyMySQL | Python-to-MySQL connection and database operations |
| Frontend | HTML5, CSS3, JavaScript | Interactive single-page dashboard |
| Interactive charts | Chart.js | Forecast and inventory visualizations |
| Configuration | python-dotenv, environment variables | Database configuration and secret management |
| Deployment configuration | Render | Python web-service blueprint and deployment configuration |
| Version control | Git, GitHub | Source code and project documentation |

## System Architecture

```mermaid
flowchart TD
    A[Historical Grocery Sales CSV] --> B[Data Cleaning and SKU Aggregation]
    B --> C[Feature Engineering]
    C --> D[Model Training and Evaluation]
    D --> E[Next-Day and Seven-Day Forecast Artifacts]
    E --> F[FastAPI Backend]
    G[Product, Current Stock and Supplier Lead Time] --> F
    F --> H[Inventory and Stockout-Risk Calculations]
    H --> I[(MySQL Prediction History)]
    F --> J[Interactive Dashboard]
    I --> J
    J --> K[Replenishment Review and CSV Export]
```

## How Grocery Demand Pulse Works

### 1. Dataset and Data Preprocessing

The current historical dataset contains:

| Attribute | Details |
| --- | --- |
| Transaction records | 2,415 |
| Unique products | 866 |
| Observed sales dates | 19 |
| Date range | October 31 – November 19, 2026 |

The dataset includes transaction dates, SKU descriptions, quantities sold, and net sales amounts (including tax).

The ML pipeline cleans and aggregates sales into daily product-level demand. It uses quantity sold as the prediction target, reuses the existing numeric SKU mapping, and clips negative quantities to zero for modelling while preserving the original transaction audit.

November 9 is absent from the dataset and is not assumed to be a confirmed zero-sale day.

### 2. Feature Engineering

The notebook creates features using previous observations to reduce look-ahead leakage. These include:

- Previous one-observation demand (lag 1)
- Previous two-observation demand (lag 2)
- Rolling mean of the previous three observations
- Rolling mean of the previous seven observations
- Overall historical average demand
- Weekday information

These features represent historical demand patterns and are used to predict future quantities.

### 3. Machine Learning and Forecasting

The project evaluates Linear Regression and Decision Tree Regression using chronological validation. The final model for the current dataset is Linear Regression, selected on validation MAE.

The model generates forecasts for the next day and the following seven calendar days. Forecasts are recursive: predictions from earlier days are used as input when forecasting subsequent days.

A separate class-balanced Logistic Regression experiment evaluates the likelihood of a sale occurring. The forecast catalog itself uses the historical proportion of observations containing sales as its sale-probability field.

The notebook generates forecast CSVs, evaluation reports, model-comparison results, prediction diagnostics, and error-analysis artifacts.

The FastAPI application serves the precomputed forecast artifacts, rather than retraining the model whenever a user requests a prediction.

### 4. Inventory Intelligence

After selecting a product, the user can provide:

- Current inventory quantity
- Supplier lead time in days

The system combines these inputs with the demand forecast to calculate the following metrics.

| Metric | Calculation |
| --- | --- |
| Lead-time demand | Next-day forecast × supplier lead time |
| Safety stock | 1.65 × validation residual standard deviation × √lead time |
| Reorder point | Lead-time demand + safety stock |
| Suggested order quantity | max(seven-day forecast + safety stock − current stock, 0) |

The implementation rounds or clamps quantities to whole units where appropriate.

### 5. Stockout Risk Assessment

| Risk | Condition | Meaning |
| --- | --- | --- |
| High | Current stock < lead-time demand | Inventory may run out before replenishment arrives |
| Medium | Current stock ≥ lead-time demand but < reorder point | Expected demand is covered, but the safety buffer is insufficient |
| Low | Current stock ≥ reorder point | Expected demand and safety stock are covered under the model assumptions |

**Illustrative example:**

If a product has a daily demand forecast of 10 units, a seven-day forecast of 70 units, a supplier lead time of 3 days, a safety stock of 5 units, and current stock of 25 units:

- Lead-time demand = 30 units
- Reorder point = 35 units
- Stockout risk = High
- Suggested order = 50 units

When current stock is not supplied, the application uses a simulated stock value derived from historical demand. These estimates do not represent actual stock availability.

### 6. Backend and Database

The backend is developed using FastAPI and acts as the communication layer between the frontend, forecast artifacts, and database.

When a prediction is generated, FastAPI validates the input, retrieves demand forecasts, computes inventory metrics, and saves the result to the MySQL `prediction_history` table.

Each saved record contains:

- Product name and stock code
- Current stock and supplier lead time
- Forecast date
- Next-day and seven-day forecasts
- Historical sale-probability signal
- Lead-time demand
- Safety stock and reorder point
- Stockout risk and suggested order quantity
- Forecast method and creation timestamp

The database uses indexes to support search, filtering, sorting, and efficient retrieval of prediction history. Individual and bulk deletion are also supported.

### 7. Frontend Dashboard

The frontend is built using HTML, CSS, JavaScript, and Chart.js. It communicates with FastAPI endpoints to display predictions and retrieve data without requiring a separate frontend build.

The dashboard includes:

- Inventory overview cards
- Product search and forecast generation
- Forecast charts and inventory risk indicators
- Stock-depletion and supplier-delay simulations
- Model performance and evaluation metrics
- Saved prediction history and record details
- Purchase-order CSV export

## Model Performance

The following results come from the evaluation artifacts included in the repository. MAE and RMSE are measured in units of demand, where lower values are better.

### Chronological Validation

| Model | MAE | RMSE |
| --- | ---: | ---: |
| Linear Regression | 1.596 | 5.313 |
| Decision Tree Regressor | 1.667 | 6.004 |

### Held-Out Recursive Test

| Model / Baseline | MAE | RMSE |
| --- | ---: | ---: |
| Linear Regression | 1.935 | 8.340 |
| Same as yesterday | 2.089 | 9.438 |
| Historical average | 1.819 | 8.423 |

Linear Regression achieved lower test RMSE than the comparison baselines, while the historical average achieved lower MAE. The results demonstrate the importance of benchmarking ML approaches against simpler methods.

The separate validation classification experiment achieved:

| Metric | Result |
| --- | ---: |
| Accuracy | 44.87% |
| Precision | 29.20% |
| Recall | 75.60% |
| F1 Score | 42.12% |
| Always-no-sale baseline accuracy | 73.46% |

These results are preliminary and highlight opportunities for improvement, particularly with a limited historical dataset and intermittent product sales. They are not claims of commercial forecasting accuracy.

## Project Structure

```text
GROCERY_DEMAND_PULSE_PUBLIC_FINAL/
├── README.md
├── render.yaml
└── Grocery_Demand_Pulse_FINAL/
    ├── app.py
    ├── database.py
    ├── inventory_dashboard.html
    ├── Grocery_Demand_Pulse.ipynb
    ├── grocery_sales_updated_datewise.csv
    ├── artifacts/
    │   ├── sku_forecasts.csv
    │   ├── metrics.json
    │   ├── model_comparison.csv
    │   ├── validation_model_comparison.csv
    │   ├── classifier_scores.csv
    │   └── additional evaluation artifacts
    ├── requirements.txt
    ├── requirements-training.txt
    ├── .env.example
    ├── FINAL_BUILD_REPORT.md
    └── README_DEPLOY.md
```

The root Render Blueprint uses the first-level `Grocery_Demand_Pulse_FINAL/` directory as the application root.

## Installation and Local Setup

### Prerequisites

- Python 3.10 or later
- pip
- A running MySQL instance
- A web browser

### Clone and install

```bash
git clone https://github.com/KSAICHARANREDDY2007/GROCERY_DEMAND_PULSE_PUBLIC_FINAL.git
cd GROCERY_DEMAND_PULSE_PUBLIC_FINAL/Grocery_Demand_Pulse_FINAL
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the runtime dependencies:

```bash
pip install -r requirements.txt
```

### Database Configuration

Copy `.env.example` to `.env` and configure your own development MySQL database.

```dotenv
MYSQL_HOST=127.0.0.1
MYSQL_PORT=3306
MYSQL_USER=your_dev_user
MYSQL_PASSWORD=your_dev_password
MYSQL_DATABASE=grocery_demand_pulse
MYSQL_SSL=false
```

The application initializes its prediction-history table on startup and may seed sample records if the table is empty. Use a disposable development database with appropriate permissions. Never commit actual credentials or the `.env` file.

### Run the Application

```bash
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

| Resource | URL |
| --- | --- |
| Dashboard | http://127.0.0.1:8000/ |
| Swagger / API Documentation | http://127.0.0.1:8000/docs |
| Health Check | http://127.0.0.1:8000/health |

Chart.js is served via a CDN, so chart rendering requires network access unless the library is hosted locally.

### Retrain the Model

```bash
pip install -r requirements-training.txt
jupyter notebook
```

Open `Grocery_Demand_Pulse.ipynb` and execute its cells in sequence. Ensure the historical source data and stable SKU mapping are available. Review the generated forecast date, model metrics, and artifact schema before restarting the backend.

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | API and forecast catalog status |
| GET | `/products` | Product catalog ordered by demand |
| GET | `/search?q=...` | Search products |
| GET / POST | `/predict` | Retrieve product demand forecast |
| POST | `/stockout-risk` | Calculate inventory and stockout risk without saving |
| GET | `/forecasts` | Retrieve forecast catalog |
| GET | `/api/model-metrics` | Model evaluation data |
| GET | `/api/dashboard-stats` | Dashboard and inventory statistics |
| POST | `/api/predictions` | Generate and save prediction |
| GET | `/api/history` | Retrieve, filter and paginate prediction history |
| GET | `/api/history/{record_id}` | View individual prediction |
| DELETE | `/api/history/{record_id}` | Delete individual prediction |
| POST | `/api/history/bulk-delete` | Delete selected prediction records |

Example API request:

```bash
curl -X POST http://127.0.0.1:8000/stockout-risk \
  -H 'Content-Type: application/json' \
  -d '{"product":"Fresh Samosa","on_hand":25,"lead_time_days":3}'
```

## Deployment

The repository includes a Render Blueprint for deploying the FastAPI application as a Python web service. It specifies the application root, dependency installation, Uvicorn start command, environment variables and health-check route.

Production database credentials must be configured securely through environment variables. The current configuration does not establish that the latest build is deployed or that production readiness has been achieved.

## Current Limitations

- The current dataset covers only 19 observed sales dates.
- The bundled forecasts begin on November 20, 2026; they are historical and require refreshed input data for current operational predictions.
- Forecast accuracy needs additional validation across longer periods, multiple stores, seasons, promotions, and changing demand patterns.
- Inventory values may be simulated when actual stock information is unavailable.
- Purchase-order costs displayed in the dashboard are estimates.
- The project requires stronger authentication, authorization, testing, monitoring, and security before public production use.

## Roadmap Toward Market Readiness

- [ ] Expand historical sales data across stores, products, promotions, and seasons.
- [ ] Improve forecasting algorithms and evaluate additional models against reliable baselines.
- [ ] Improve treatment of intermittent demand, missing data, and newly introduced products.
- [ ] Build automated sales and inventory ingestion and scheduled forecast updates.
- [ ] Integrate real supplier lead times, product costs, and warehouse stock information.
- [ ] Improve inventory recommendations through validated replenishment policies.
- [ ] Add user authentication, role-based authorization, and tenant isolation.
- [ ] Harden API security, CORS configuration, database access, and secret management.
- [ ] Add comprehensive automated backend, database, and frontend testing.
- [ ] Establish monitoring, backup, recovery, and reliable deployment processes.
- [ ] Validate the system through representative retail pilots before claiming measurable business impact.

## Vision

The long-term goal of Grocery Demand Pulse is to develop a dependable, scalable inventory intelligence platform that helps grocery retailers make more informed demand forecasting and replenishment decisions using machine learning, data analytics, and real-time operational information.

The project is currently under active development, with a focus on improving model reliability, system functionality, deployment stability, and readiness for real-world retail applications.
