"""
Database persistence layer for Grocery Demand Pulse.
Provides MySQL-backed storage for prediction history using PyMySQL.
"""

from __future__ import annotations

import math
import os
import re
import ssl
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse

import pymysql
import pymysql.cursors
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
# Load environment variables from deploy folder or workspace root .env if present
load_dotenv(BASE_DIR / ".env")
load_dotenv(BASE_DIR.parent / ".env")


def get_db_config() -> Dict[str, Any]:
    """Resolve MySQL connection parameters from MYSQL_* or MYSQL_URL/DATABASE_URL env vars."""
    url = os.getenv("MYSQL_URL") or os.getenv("DATABASE_URL")
    if url and url.startswith("mysql"):
        parsed = urlparse(url)
        db_name = parsed.path.lstrip("/") or os.getenv("MYSQL_DATABASE", "grocery_demand_pulse")
        return {
            "host": parsed.hostname or "127.0.0.1",
            "port": parsed.port or 3306,
            "user": unquote(parsed.username or "root"),
            "password": unquote(parsed.password or ""),
            "database": db_name,
        }

    return {
        "host": os.getenv("MYSQL_HOST", "127.0.0.1"),
        "port": int(os.getenv("MYSQL_PORT", "3306")),
        "user": os.getenv("MYSQL_USER", "root"),
        "password": os.getenv("MYSQL_PASSWORD", ""),
        "database": os.getenv("MYSQL_DATABASE", "grocery_demand_pulse"),
    }


def _validate_db_name(db_name: str) -> str:
    """Validate database identifier to prevent SQL injection in DDL statements."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", db_name):
        raise ValueError(
            f"Invalid MYSQL_DATABASE name '{db_name}'. Use only letters, numbers, hyphens, and underscores."
        )
    return db_name


def _get_ssl_config() -> Optional[Dict[str, Any]]:
    """Build PyMySQL SSL options when MYSQL_SSL is enabled for cloud MySQL hosts."""
    ssl_flag = os.getenv("MYSQL_SSL", "").strip().lower()
    url = (os.getenv("MYSQL_URL") or os.getenv("DATABASE_URL") or "").lower()
    use_ssl = ssl_flag in {"1", "true", "yes", "required"} or "ssl-mode=required" in url or "ssl=true" in url
    if not use_ssl:
        return None
    ca_path = os.getenv("MYSQL_SSL_CA", "").strip()
    if ca_path:
        return {"ca": ca_path}
    ctx = ssl.create_default_context()
    return {"ssl": ctx}


def get_db_connection(include_db: bool = True) -> pymysql.connections.Connection:
    """Create a PyMySQL connection configured with DictCursor, utf8mb4, and optional SSL."""
    cfg = get_db_config()
    kwargs: Dict[str, Any] = {
        "host": cfg["host"],
        "port": cfg["port"],
        "user": cfg["user"],
        "password": cfg["password"],
        "charset": "utf8mb4",
        "cursorclass": pymysql.cursors.DictCursor,
        "autocommit": False,
        "connect_timeout": 10,
    }
    ssl_cfg = _get_ssl_config()
    if ssl_cfg:
        kwargs["ssl"] = ssl_cfg.get("ssl", ssl_cfg)
    if include_db:
        kwargs["database"] = _validate_db_name(cfg["database"])
    return pymysql.connect(**kwargs)


def init_db() -> None:
    """Ensure the MySQL database, prediction_history table, and indexes exist."""
    cfg = get_db_config()
    db_name = _validate_db_name(cfg["database"])

    try:
        conn = get_db_connection(include_db=True)
    except pymysql.err.OperationalError as exc:
        # 1049 = Unknown database; create it when connecting to a fresh MySQL server
        if exc.args and exc.args[0] == 1049:
            server_conn = get_db_connection(include_db=False)
            try:
                with server_conn.cursor() as cursor:
                    cursor.execute(
                        f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                        "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
                    )
                server_conn.commit()
            finally:
                server_conn.close()
            conn = get_db_connection(include_db=True)
        else:
            raise

    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    product_name VARCHAR(255) NOT NULL,
                    stock_code BIGINT NOT NULL,
                    current_stock INT NOT NULL,
                    lead_time_days INT NOT NULL,
                    forecast_date VARCHAR(32) NOT NULL,
                    forecast_next_day INT NOT NULL,
                    forecast_7_days INT NOT NULL,
                    sale_probability DOUBLE NOT NULL,
                    lead_time_demand INT NOT NULL,
                    safety_stock INT NOT NULL,
                    reorder_point INT NOT NULL,
                    stockout_risk VARCHAR(16) NOT NULL,
                    suggested_order INT NOT NULL,
                    forecast_method VARCHAR(128) NOT NULL,
                    created_at VARCHAR(64) NOT NULL,
                    INDEX idx_pred_stock_code (stock_code),
                    INDEX idx_pred_created_at (created_at),
                    INDEX idx_pred_stockout_risk (stockout_risk),
                    INDEX idx_pred_product (product_name)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
                """
            )
            # Migrate legacy `sku` column & index -> `stock_code` while keeping product code values intact
            cursor.execute("SHOW COLUMNS FROM prediction_history LIKE 'sku';")
            has_old_sku = cursor.fetchone() is not None
            cursor.execute("SHOW COLUMNS FROM prediction_history LIKE 'stock_code';")
            has_stock_code = cursor.fetchone() is not None
            if has_old_sku and not has_stock_code:
                cursor.execute(
                    "ALTER TABLE prediction_history CHANGE COLUMN sku stock_code BIGINT NOT NULL;"
                )
            cursor.execute("SHOW INDEX FROM prediction_history WHERE Key_name = 'idx_pred_sku';")
            if cursor.fetchone() is not None:
                cursor.execute("DROP INDEX idx_pred_sku ON prediction_history;")
            cursor.execute("SHOW INDEX FROM prediction_history WHERE Key_name = 'idx_pred_stock_code';")
            if cursor.fetchone() is None:
                cursor.execute("CREATE INDEX idx_pred_stock_code ON prediction_history(stock_code);")
            cursor.execute("SHOW COLUMNS FROM prediction_history LIKE 'service_z';")
            if cursor.fetchone() is not None:
                cursor.execute("ALTER TABLE prediction_history DROP COLUMN service_z;")
            # Ensure existing DOUBLE prediction/stock columns are migrated to whole-number INT
            cursor.execute(
                """
                UPDATE prediction_history
                SET current_stock = GREATEST(0, ROUND(current_stock)),
                    forecast_next_day = GREATEST(1, ROUND(forecast_next_day)),
                    forecast_7_days = GREATEST(1, ROUND(forecast_7_days)),
                    lead_time_demand = GREATEST(1, ROUND(lead_time_demand)),
                    safety_stock = GREATEST(1, ROUND(safety_stock)),
                    reorder_point = GREATEST(1, ROUND(reorder_point)),
                    suggested_order = GREATEST(0, ROUND(suggested_order))
                WHERE id > 0;
                """
            )
            cursor.execute(
                """
                ALTER TABLE prediction_history
                    MODIFY COLUMN current_stock INT NOT NULL,
                    MODIFY COLUMN forecast_next_day INT NOT NULL,
                    MODIFY COLUMN forecast_7_days INT NOT NULL,
                    MODIFY COLUMN lead_time_demand INT NOT NULL,
                    MODIFY COLUMN safety_stock INT NOT NULL,
                    MODIFY COLUMN reorder_point INT NOT NULL;
                """
            )
        conn.commit()
    finally:
        conn.close()


def insert_prediction(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Insert a generated prediction into prediction_history.
    Returns the newly created record dictionary including its generated ID.
    """
    created_at = data.get("created_at") or datetime.now(timezone.utc).isoformat()
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO prediction_history (
                    product_name,
                    stock_code,
                    current_stock,
                    lead_time_days,
                    forecast_date,
                    forecast_next_day,
                    forecast_7_days,
                    sale_probability,
                    lead_time_demand,
                    safety_stock,
                    reorder_point,
                    stockout_risk,
                    suggested_order,
                    forecast_method,
                    created_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                """,
                (
                    str(data["product_name"]),
                    int(data.get("stock_code") if data.get("stock_code") is not None else data["sku"]),
                    max(0, int(round(float(data["current_stock"])))),
                    max(1, int(data["lead_time_days"])),
                    str(data["forecast_date"]),
                    max(1, int(round(float(data["forecast_next_day"])))),
                    max(1, int(round(float(data["forecast_7_days"])))),
                    round(float(data["sale_probability"]), 4),
                    max(1, int(round(float(data["lead_time_demand"])))),
                    max(1, int(round(float(data["safety_stock"])))),
                    max(1, int(round(float(data["reorder_point"])))),
                    str(data["stockout_risk"]).upper(),
                    max(0, int(round(float(data["suggested_order"])))),
                    str(data.get("forecast_method", "Precomputed Stock Model")),
                    created_at,
                ),
            )
            record_id = cursor.lastrowid
        conn.commit()
        return get_prediction_by_id(int(record_id))  # type: ignore
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _format_record(row: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize numeric prediction fields to clean whole integers for API responses."""
    rec = dict(row)
    code_val = int(rec.get("stock_code") if rec.get("stock_code") is not None else rec.pop("sku"))
    rec.pop("sku", None)
    rec["stock_code"] = code_val
    rec["current_stock"] = max(0, int(round(float(rec["current_stock"]))))
    rec["lead_time_days"] = max(1, int(rec["lead_time_days"]))
    rec["forecast_next_day"] = max(1, int(round(float(rec["forecast_next_day"]))))
    rec["forecast_7_days"] = max(1, int(round(float(rec["forecast_7_days"]))))
    rec["lead_time_demand"] = max(1, int(round(float(rec["lead_time_demand"]))))
    rec["safety_stock"] = max(1, int(round(float(rec["safety_stock"]))))
    rec["reorder_point"] = max(1, int(round(float(rec["reorder_point"]))))
    rec["suggested_order"] = max(0, int(round(float(rec["suggested_order"]))))
    return rec


def get_prediction_by_id(record_id: int) -> Optional[Dict[str, Any]]:
    """Retrieve a single prediction by its primary key ID."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "SELECT * FROM prediction_history WHERE id = %s;",
                (record_id,),
            )
            row = cursor.fetchone()
            return _format_record(row) if row else None
    finally:
        conn.close()


def get_predictions(
    search: Optional[str] = None,
    risk: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    sort_order: str = "desc",
    page: int = 1,
    limit: int = 10,
) -> Dict[str, Any]:
    """
    Search, filter, sort, and paginate prediction history records.
    """
    conn = get_db_connection()
    try:
        conditions: List[str] = []
        params: List[Any] = []

        if search and search.strip():
            term = f"%{search.strip()}%"
            conditions.append("(product_name LIKE %s OR CAST(stock_code AS CHAR) LIKE %s)")
            params.extend([term, term])

        if risk and risk.strip() and risk.upper() in {"HIGH", "MEDIUM", "LOW"}:
            conditions.append("UPPER(stockout_risk) = %s")
            params.append(risk.strip().upper())

        if date_from and date_from.strip():
            conditions.append("created_at >= %s")
            params.append(f"{date_from.strip()}T00:00:00")

        if date_to and date_to.strip():
            conditions.append("created_at <= %s")
            params.append(f"{date_to.strip()}T23:59:59")

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

        with conn.cursor() as cursor:
            count_sql = f"SELECT COUNT(*) AS total FROM prediction_history {where_clause};"
            cursor.execute(count_sql, tuple(params))
            total_count = int(cursor.fetchone()["total"])

            valid_sort = "ASC" if sort_order.strip().lower() == "asc" else "DESC"
            page = max(1, page)
            limit = max(1, min(limit, 200))
            offset = (page - 1) * limit

            query_sql = f"""
                SELECT * FROM prediction_history
                {where_clause}
                ORDER BY created_at {valid_sort}, id {valid_sort}
                LIMIT %s OFFSET %s;
            """
            query_params = params + [limit, offset]
            cursor.execute(query_sql, tuple(query_params))
            rows = cursor.fetchall()

        pages = max(1, math.ceil(total_count / limit)) if total_count > 0 else 1

        return {
            "items": [_format_record(r) for r in rows],
            "total": total_count,
            "page": page,
            "limit": limit,
            "pages": pages,
        }
    finally:
        conn.close()


def delete_prediction(record_id: int) -> bool:
    """Permanently delete a record by ID. Returns True if deleted, False if not found."""
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                "DELETE FROM prediction_history WHERE id = %s;",
                (record_id,),
            )
            deleted = cursor.rowcount > 0
        conn.commit()
        return deleted
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def bulk_delete_predictions(record_ids: List[int]) -> int:
    """Permanently delete multiple records by ID list. Returns count of deleted records."""
    if not record_ids:
        return 0
    clean_ids = [int(i) for i in record_ids]
    conn = get_db_connection()
    try:
        placeholders = ",".join("%s" for _ in clean_ids)
        with conn.cursor() as cursor:
            cursor.execute(
                f"DELETE FROM prediction_history WHERE id IN ({placeholders});",
                tuple(clean_ids),
            )
            deleted_count = cursor.rowcount
        conn.commit()
        return deleted_count
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_dashboard_stats(
    total_products_count: int,
    catalog_risks: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    Calculate overview metrics from MySQL database records.
    If database records exist, risk counts reflect saved prediction analyses;
    otherwise falls back to baseline catalog risk distribution.
    """
    cfg = get_db_config()
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("SELECT COUNT(*) AS total_saved FROM prediction_history;")
            total_saved = int(cursor.fetchone()["total_saved"])

            cursor.execute(
                """
                SELECT UPPER(stockout_risk) AS risk, COUNT(*) AS count
                FROM prediction_history
                GROUP BY UPPER(stockout_risk);
                """
            )
            db_risks: Dict[str, int] = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
            for r in cursor.fetchall():
                risk_key = r["risk"]
                if risk_key in db_risks:
                    db_risks[risk_key] = int(r["count"])

        if total_saved > 0:
            high_count = db_risks["HIGH"]
            med_count = db_risks["MEDIUM"]
            low_count = db_risks["LOW"]
        else:
            cat = catalog_risks or {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
            high_count = cat.get("HIGH", 0)
            med_count = cat.get("MEDIUM", 0)
            low_count = cat.get("LOW", 0)

        return {
            "total_predictions": total_saved,
            "total_saved_records": total_saved,
            "total_products_analysed": total_products_count,
            "high_stockout_risk": high_count,
            "medium_stockout_risk": med_count,
            "low_stockout_risk": low_count,
            "database_type": "MySQL (Persistent)",
            "database_name": cfg["database"],
            "database_path": f"{cfg['host']}:{cfg['port']}/{cfg['database']}",
        }
    finally:
        conn.close()
