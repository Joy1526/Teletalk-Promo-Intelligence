import oracledb
import pandas as pd
import streamlit as st
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool
import os

# ── Credentials ────────────────────────────────────────────────────────────────
def _get_creds():
    user     = st.secrets.get("ORACLE_USER",     os.getenv("ORACLE_USER",     "sys"))
    password = st.secrets.get("ORACLE_PASSWORD",  os.getenv("ORACLE_PASSWORD",  ""))
    dsn      = st.secrets.get("ORACLE_DSN",       os.getenv("ORACLE_DSN",       "localhost:1521/freepdb1"))
    return user, password, dsn

def get_engine():
    user, password, dsn = _get_creds()
    if user.upper() == "SYS":
        def creator():
            return oracledb.connect(user=user, password=password, dsn=dsn,
                                    mode=oracledb.AUTH_MODE_SYSDBA)
        return create_engine("oracle+oracledb://", creator=creator, poolclass=NullPool)
    return create_engine(f"oracle+oracledb://{user}:{password}@{dsn}", poolclass=NullPool)

def get_connection():
    user, password, dsn = _get_creds()
    if user.upper() == "SYS":
        return oracledb.connect(user=user, password=password, dsn=dsn,
                                mode=oracledb.AUTH_MODE_SYSDBA)
    return oracledb.connect(user=user, password=password, dsn=dsn)

# ── DATE_KEY range for April (4473–4502) ──────────────────────────────────────
APRIL_MIN_KEY = 4473
APRIL_MAX_KEY = 4502

# Real column names
NUMERIC_FEATURES = [
    "VOICE_PAYG_REVENUE", "VOICE_RECURRING_REVENUE", "VOICE_REVENUE",
    "MO_DURATION_MINS", "MT_DURATION_MINS", "MO_CALL_COUNT", "MT_CALL_COUNT",
    "DATA_PAYG_REVENUE", "DATA_BUNDLE_REVENUE", "DATA_REVENUE", "DATA_USAGE_MB",
    "SMS_PAYG_REVENUE", "SMS_BUNDLE_REVENUE", "SMS_REVENUE",
    "MO_SMS_COUNT", "MT_SMS_COUNT", "COMBO_BUNDLE_REVENUE", "RECHARGE_AMOUNT",
    "ACTIVE_DAYS",
]
CATEGORICAL_FEATURES = ["PRODUCT_ID"]


# ── Aggregation SQL (one row per MSISDN across all April days) ────────────────
AGGREGATE_SQL = """
    SELECT
        MSISDN,
        MAX(PRODUCT_ID)                  AS PRODUCT_ID,
        SUM(VOICE_PAYG_REVENUE)          AS VOICE_PAYG_REVENUE,
        SUM(VOICE_RECURRING_REVENUE)     AS VOICE_RECURRING_REVENUE,
        SUM(VOICE_REVENUE)               AS VOICE_REVENUE,
        SUM(MO_DURATION_MINS)            AS MO_DURATION_MINS,
        SUM(MT_DURATION_MINS)            AS MT_DURATION_MINS,
        SUM(MO_CALL_COUNT)               AS MO_CALL_COUNT,
        SUM(MT_CALL_COUNT)               AS MT_CALL_COUNT,
        SUM(DATA_PAYG_REVENUE)           AS DATA_PAYG_REVENUE,
        SUM(DATA_BUNDLE_REVENUE)         AS DATA_BUNDLE_REVENUE,
        SUM(DATA_REVENUE)                AS DATA_REVENUE,
        SUM(DATA_USAGE_MB)               AS DATA_USAGE_MB,
        SUM(SMS_PAYG_REVENUE)            AS SMS_PAYG_REVENUE,
        SUM(SMS_BUNDLE_REVENUE)          AS SMS_BUNDLE_REVENUE,
        SUM(SMS_REVENUE)                 AS SMS_REVENUE,
        SUM(MO_SMS_COUNT)                AS MO_SMS_COUNT,
        SUM(MT_SMS_COUNT)                AS MT_SMS_COUNT,
        SUM(COMBO_BUNDLE_REVENUE)        AS COMBO_BUNDLE_REVENUE,
        SUM(RECHARGE_AMOUNT)             AS RECHARGE_AMOUNT,
        COUNT(DISTINCT DATE_KEY)         AS ACTIVE_DAYS,
        MAX(PDR_DATE_KEY)                AS LAST_PDR_DATE_KEY
    FROM DWH_USER.SUBSCRIBER_USAGE_ANALYSIS
    WHERE DATE_KEY BETWEEN {min_key} AND {max_key}
    GROUP BY MSISDN
"""


@st.cache_data(show_spinner=False, ttl=3600)
def load_april_data(sample_size: int = 100_000) -> pd.DataFrame:
    """
    Load April subscriber data aggregated per MSISDN.
    Uses SAMPLE clause for speed on 95M row table.
    sample_size: approximate number of unique MSISDNs to return.
    If sample_size >= 3_200_000 → load full dataset (no SAMPLE clause).
    """
    approx_unique = 3_200_000
    full_load = sample_size >= approx_unique

    if full_load:
        sql = AGGREGATE_SQL.format(min_key=APRIL_MIN_KEY, max_key=APRIL_MAX_KEY)
    else:
        sql = f"""
            SELECT *
            FROM (
                {AGGREGATE_SQL.format(min_key=APRIL_MIN_KEY, max_key=APRIL_MAX_KEY)}
                ORDER BY DBMS_RANDOM.VALUE
            )
            FETCH FIRST {sample_size} ROWS ONLY
        """
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(text(sql), conn)
    df.columns = [c.upper() for c in df.columns]
    return df


@st.cache_data(show_spinner=False)
def load_summary_stats() -> dict:
    """
    Exact unique subscriber count + averaged metrics per subscriber.
    Uses a subquery to aggregate per MSISDN first, then averages.
    """
    sql = """
        SELECT
            COUNT(*)                         AS unique_msisdn,
            ROUND(AVG(total_recharge), 2)    AS avg_recharge,
            ROUND(AVG(total_data_mb), 2)     AS avg_data_mb,
            ROUND(AVG(total_voice_min), 2)   AS avg_voice_min
        FROM (
            SELECT
                MSISDN,
                SUM(RECHARGE_AMOUNT)    AS total_recharge,
                SUM(DATA_USAGE_MB)      AS total_data_mb,
                SUM(MO_DURATION_MINS)   AS total_voice_min
            FROM DWH_USER.SUBSCRIBER_USAGE_ANALYSIS
            WHERE DATE_KEY BETWEEN 4473 AND 4502
            GROUP BY MSISDN
        )
    """
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(text(sql), conn)
    return df.iloc[0].to_dict()


@st.cache_data(show_spinner=False, ttl=3600)
def load_segment_distribution() -> pd.DataFrame:
    """Product ID distribution via 1% sample."""
    sql = """
        SELECT PRODUCT_ID, COUNT(DISTINCT MSISDN) AS CNT
        FROM DWH_USER.SUBSCRIBER_USAGE_ANALYSIS SAMPLE(1)
        GROUP BY PRODUCT_ID
        ORDER BY CNT DESC
        FETCH FIRST 15 ROWS ONLY
    """
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(text(sql), conn)
    df.columns = [c.upper() for c in df.columns]
    return df


@st.cache_data(show_spinner=False, ttl=3600)
def load_daily_trend() -> pd.DataFrame:
    """Daily revenue and usage trend across the 30 April days."""
    sql = """
        SELECT
            DATE_KEY,
            COUNT(DISTINCT MSISDN)   AS SUBSCRIBERS,
            SUM(RECHARGE_AMOUNT)     AS TOTAL_RECHARGE,
            SUM(DATA_USAGE_MB)       AS TOTAL_DATA_MB,
            SUM(VOICE_REVENUE)       AS TOTAL_VOICE_REV
        FROM DWH_USER.SUBSCRIBER_USAGE_ANALYSIS
        WHERE DATE_KEY BETWEEN 4473 AND 4502
        GROUP BY DATE_KEY
        ORDER BY DATE_KEY
    """
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(text(sql), conn)
    df.columns = [c.upper() for c in df.columns]
    return df


def get_subscriber_row(msisdn: str) -> pd.DataFrame:
    """Fetch and aggregate all April records for a single MSISDN."""
    sql = """
        SELECT
            MSISDN,
            MAX(PRODUCT_ID)              AS PRODUCT_ID,
            SUM(VOICE_PAYG_REVENUE)      AS VOICE_PAYG_REVENUE,
            SUM(VOICE_RECURRING_REVENUE) AS VOICE_RECURRING_REVENUE,
            SUM(VOICE_REVENUE)           AS VOICE_REVENUE,
            SUM(MO_DURATION_MINS)        AS MO_DURATION_MINS,
            SUM(MT_DURATION_MINS)        AS MT_DURATION_MINS,
            SUM(MO_CALL_COUNT)           AS MO_CALL_COUNT,
            SUM(MT_CALL_COUNT)           AS MT_CALL_COUNT,
            SUM(DATA_PAYG_REVENUE)       AS DATA_PAYG_REVENUE,
            SUM(DATA_BUNDLE_REVENUE)     AS DATA_BUNDLE_REVENUE,
            SUM(DATA_REVENUE)            AS DATA_REVENUE,
            SUM(DATA_USAGE_MB)           AS DATA_USAGE_MB,
            SUM(SMS_PAYG_REVENUE)        AS SMS_PAYG_REVENUE,
            SUM(SMS_BUNDLE_REVENUE)      AS SMS_BUNDLE_REVENUE,
            SUM(SMS_REVENUE)             AS SMS_REVENUE,
            SUM(MO_SMS_COUNT)            AS MO_SMS_COUNT,
            SUM(MT_SMS_COUNT)            AS MT_SMS_COUNT,
            SUM(COMBO_BUNDLE_REVENUE)    AS COMBO_BUNDLE_REVENUE,
            SUM(RECHARGE_AMOUNT)         AS RECHARGE_AMOUNT,
            COUNT(DISTINCT DATE_KEY)     AS ACTIVE_DAYS,
            MAX(PDR_DATE_KEY)            AS LAST_PDR_DATE_KEY
        FROM DWH_USER.SUBSCRIBER_USAGE_ANALYSIS
        WHERE MSISDN = :msisdn
          AND DATE_KEY BETWEEN 4473 AND 4502
        GROUP BY MSISDN
    """
    engine = get_engine()
    with engine.connect() as conn:
        df = pd.read_sql(text(sql), conn, params={"msisdn": msisdn})
    df.columns = [c.upper() for c in df.columns]
    return df
