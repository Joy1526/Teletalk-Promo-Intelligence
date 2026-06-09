import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.db import load_april_data, get_subscriber_row
from utils.ml_pipeline import load_best_model, predict_promo
from utils.offer_matcher import load_offers, match_offers_for_subscriber, format_offer_cards_html
import io

PLOTLY_THEME = dict(
    paper_bgcolor="#0a0f1e",
    plot_bgcolor="#111827",
    font=dict(family="Rajdhani, sans-serif", color="#e2e8f0"),
    xaxis=dict(gridcolor="#1e3a5f", linecolor="#1e3a5f"),
    yaxis=dict(gridcolor="#1e3a5f", linecolor="#1e3a5f"),
    margin=dict(l=20, r=20, t=40, b=20),
)


def show():
    st.markdown("""
    <div class='header-banner'>
        <div class='header-title'>🎯 Predict & Recommend</div>
        <div class='header-sub'>Run best model on May data · Generate MSISDN target list · Match offers</div>
    </div>
    """, unsafe_allow_html=True)

    model_name, pipeline, feature_cols = load_best_model()

    if pipeline is None:
        st.warning("⚠️  No trained model found. Please go to **⚙️ Train Models** first.")
        return

    st.success(f"✅ Loaded: **{model_name}** from `models/best_model.pkl`")
    offers_df = load_offers()

    tab1, tab2 = st.tabs(["📋 Bulk Predict (May Data)", "🔍 Single MSISDN Lookup"])

    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 1: Bulk prediction
    # ═══════════════════════════════════════════════════════════════════════════
    with tab1:
        st.markdown("<div class='section-header'>Bulk Prediction on May Data</div>",
                    unsafe_allow_html=True)

        col1, col2 = st.columns([2, 1])
        with col1:
            upload = st.file_uploader(
                "Upload May data (CSV or XLSX) — or use April DB sample below",
                type=["csv", "xlsx"],
            )
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            use_april_sample = st.checkbox("Use April DB sample (demo)", value=False)
            sample_n = st.number_input("Sample rows", min_value=1000,
                                       max_value=500_000, value=50_000, step=5000)

        if st.button("▶  RUN PREDICTION", width="stretch"):
            with st.spinner("Running predictions…"):
                # Load data
                if upload is not None:
                    if upload.name.endswith(".csv"):
                        may_df = pd.read_csv(upload)
                    else:
                        may_df = pd.read_excel(upload)
                    may_df.columns = [c.strip().upper() for c in may_df.columns]
                elif use_april_sample:
                    may_df = load_april_data(sample_size=int(sample_n))
                else:
                    st.info("Please upload May data or enable the April sample checkbox.")
                    st.stop()

                # Predict
                result_df = predict_promo(may_df, pipeline, feature_cols)
                promo_list = result_df[result_df["PROMO_NEEDED"] == 1].copy()

                st.session_state["bulk_results"] = result_df
                st.session_state["promo_list"]   = promo_list

        if "bulk_results" in st.session_state:
            result_df  = st.session_state["bulk_results"]
            promo_list = st.session_state["promo_list"]

            # Metrics
            total   = len(result_df)
            n_promo = len(promo_list)
            pct     = n_promo / total * 100 if total else 0

            c1, c2, c3 = st.columns(3)
            c1.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value'>{total:,}</div>
                <div class='metric-label'>Total Subscribers</div>
            </div>""", unsafe_allow_html=True)
            c2.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value' style='color:#ff6b35;'>{n_promo:,}</div>
                <div class='metric-label'>Promo Needed</div>
            </div>""", unsafe_allow_html=True)
            c3.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value' style='color:#00ff88;'>{total-n_promo:,}</div>
                <div class='metric-label'>Not Needed</div>
            </div>""", unsafe_allow_html=True)

            # Pie chart
            st.markdown("<br>", unsafe_allow_html=True)
            col_l, col_r = st.columns(2)
            with col_l:
                fig = go.Figure(go.Pie(
                    labels=["Promo Needed", "Not Needed"],
                    values=[n_promo, total - n_promo],
                    hole=0.55,
                    marker=dict(colors=["#ff6b35", "#00ff88"],
                                line=dict(color="#0a0f1e", width=2)),
                ))
                fig.update_layout(title=f"Prediction Split ({pct:.1f}% targeted)",
                                  showlegend=True,
                                  legend=dict(bgcolor="#0a0f1e"),
                                  **PLOTLY_THEME)
                st.plotly_chart(fig, width="stretch")

            with col_r:
                fig2 = go.Figure(go.Histogram(
                    x=result_df["PROMO_PROB"],
                    nbinsx=30,
                    marker_color="#7c3aed",
                    opacity=0.8,
                ))
                fig2.update_layout(title="Probability Distribution", **PLOTLY_THEME)
                st.plotly_chart(fig2, width="stretch")

            # Table preview
            st.markdown("<div class='section-header'>Target MSISDN List (Top 500 by confidence)</div>",
                        unsafe_allow_html=True)
            show_df = promo_list.sort_values("PROMO_PROB", ascending=False).head(500)
            st.dataframe(show_df, width="stretch", hide_index=True)

            # Download
            csv_bytes = promo_list.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇  Download Full MSISDN List (CSV)",
                data=csv_bytes,
                file_name="promo_target_msisdn_may.csv",
                mime="text/csv",
                width="stretch",
            )

    # ═══════════════════════════════════════════════════════════════════════════
    # TAB 2: Single MSISDN
    # ═══════════════════════════════════════════════════════════════════════════
    with tab2:
        st.markdown("<div class='section-header'>Single Subscriber Lookup</div>",
                    unsafe_allow_html=True)

        msisdn_input = st.text_input("Enter MSISDN", placeholder="8801XXXXXXXXX",
                                     max_chars=13)

        if st.button("🔍  LOOK UP", width="content") and msisdn_input:
            with st.spinner("Fetching subscriber data…"):
                try:
                    sub_df = get_subscriber_row(msisdn_input.strip())
                    if sub_df.empty:
                        st.error("MSISDN not found in database.")
                    else:
                        sub = sub_df.iloc[0]
                        pred_df = predict_promo(sub_df, pipeline, feature_cols)
                        pred = pred_df.iloc[0]

                        # Header result
                        if pred["PROMO_NEEDED"] == 1:
                            prob = pred["PROMO_PROB"]
                            st.markdown(f"""
                            <div style='background:#ff6b3515; border:1px solid #ff6b35;
                                        border-radius:10px; padding:1.2rem 1.5rem; margin-bottom:1rem;'>
                                <span style='font-family:Rajdhani,sans-serif; font-size:1.3rem;
                                             font-weight:700; color:#ff6b35;'>
                                    ⚠️  PROMO NEEDED &nbsp;·&nbsp;
                                </span>
                                <span style='font-family:JetBrains Mono,monospace; color:#e2e8f0;'>
                                    Confidence: {prob:.1%}
                                </span>
                            </div>""", unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div style='background:#00ff8815; border:1px solid #00ff88;
                                        border-radius:10px; padding:1.2rem 1.5rem; margin-bottom:1rem;'>
                                <span style='font-family:Rajdhani,sans-serif; font-size:1.3rem;
                                             font-weight:700; color:#00ff88;'>
                                    ✓  NOT NEEDED &nbsp;·&nbsp; No promo required
                                </span>
                            </div>""", unsafe_allow_html=True)

                        # Subscriber profile
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.markdown("<div class='section-header' style='font-size:1rem;'>Usage Profile</div>",
                                        unsafe_allow_html=True)
                            display_fields = [
                                ("Recharge Amount", "RECHARGE_AMOUNT", "৳"),
                                ("Data Usage", "DATA_USAGE_MB", " MB"),
                                ("Voice Revenue", "VOICE_REVENUE", "৳"),
                                ("Data Revenue", "DATA_REVENUE", "৳"),
                                ("MO Duration", "MO_DURATION_MINS", " min"),
                                ("MO Call Count", "MO_CALL_COUNT", ""),
                                ("SMS Count", "MO_SMS_COUNT", ""),
                                ("Bundle Revenue", "COMBO_BUNDLE_REVENUE", "৳"),
                                ("Product ID", "PRODUCT_ID", ""),
                            ]
                            for label, col, unit in display_fields:
                                val = sub.get(col, "—")
                                if val is not None and str(val) != "nan":
                                    st.markdown(
                                        f"<div style='display:flex; justify-content:space-between; "
                                        f"padding:0.3rem 0; border-bottom:1px solid #1e3a5f;'>"
                                        f"<span style='color:#64748b; font-size:0.85rem;'>{label}</span>"
                                        f"<span style='font-family:JetBrains Mono,monospace; "
                                        f"font-size:0.85rem; color:#e2e8f0;'>{unit}{val}</span>"
                                        f"</div>",
                                        unsafe_allow_html=True,
                                    )

                        with col_b:
                            if pred["PROMO_NEEDED"] == 1 and not offers_df.empty:
                                st.markdown("<div class='section-header' style='font-size:1rem;'>Recommended Offers</div>",
                                            unsafe_allow_html=True)
                                matched = match_offers_for_subscriber(sub, top_n=3)
                                st.markdown(format_offer_cards_html(matched), unsafe_allow_html=True)
                            elif offers_df.empty:
                                st.warning("offers_dim.xlsx not loaded.")
                            else:
                                st.info("No promo offer needed for this subscriber.")

                except Exception as e:
                    st.error(f"Lookup failed: {e}")
