import streamlit as st
import json
import os
from utils.db import load_summary_stats

CACHE_FILE = os.path.join(os.path.dirname(__file__), "..", "cache", "dashboard_stats.json")


def _load_from_file():
    """Load stats from local JSON cache file."""
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r") as f:
            return json.load(f)
    return None


def _save_to_file(stats: dict):
    """Save stats to local JSON cache file."""
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    # Convert all values to native Python types for JSON serialization
    clean = {k: (float(v) if hasattr(v, 'item') else v) for k, v in stats.items()}
    with open(CACHE_FILE, "w") as f:
        json.dump(clean, f, indent=2)


def show():
    st.markdown("""
    <div class='header-banner'>
        <div class='header-title'>📊 Data Dashboard</div>
        <div class='header-sub'>April · DATE_KEY 4473–4502 · 30 Days · DWH_USER.SUBSCRIBER_USAGE_ANALYSIS</div>
    </div>
    """, unsafe_allow_html=True)

    def g(d, *keys):
        for k in keys:
            v = d.get(k) or d.get(k.lower()) or d.get(k.upper())
            if v is not None:
                return v
        return 0

    # Try local file first
    stats = _load_from_file()

    if stats is None:
        # First time ever — fetch from Oracle and save locally
        with st.spinner("Fetching from Oracle (one-time only, saving locally)…"):
            try:
                stats = load_summary_stats()
                _save_to_file(stats)
                st.success("✅ Stats saved locally — future loads will be instant.")
            except Exception as e:
                st.error(f"DB error: {e}")
                return
    else:
        st.caption("📁 Loaded from local cache. Click below to refresh from Oracle.")
        if st.button("🔄 Refresh from Oracle"):
            try:
                with st.spinner("Fetching fresh data from Oracle…"):
                    stats = load_summary_stats.clear() or load_summary_stats()
                    _save_to_file(stats)
                st.success("✅ Refreshed and saved.")
                st.rerun()
            except Exception as e:
                st.error(f"DB error: {e}")

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value' style='font-size:1.5rem;'>~{int(g(stats,'unique_msisdn','UNIQUE_MSISDN')):,}</div>
        <div class='metric-label'>Total Subscribers</div>
    </div>""", unsafe_allow_html=True)
    c2.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value'>৳{float(g(stats,'avg_recharge','AVG_RECHARGE')):,.0f}</div>
        <div class='metric-label'>Avg Recharge / Subscriber</div>
    </div>""", unsafe_allow_html=True)
    c3.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value'>{float(g(stats,'avg_data_mb','AVG_DATA_MB')):,.0f} MB</div>
        <div class='metric-label'>Avg Data / Subscriber</div>
    </div>""", unsafe_allow_html=True)
    c4.markdown(f"""
    <div class='metric-card'>
        <div class='metric-value'>{float(g(stats,'avg_voice_min','AVG_VOICE_MIN')):,.0f} min</div>
        <div class='metric-label'>Avg Voice / Subscriber</div>
    </div>""", unsafe_allow_html=True)
