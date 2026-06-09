import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.figure_factory as ff
import numpy as np
from utils.db import load_april_data
from utils.ml_pipeline import engineer_label, train_all_models, NUMERIC_FEATURES, CATEGORICAL_FEATURES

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
        <div class='header-title'>⚙️ Model Training</div>
        <div class='header-sub'>Label Engineering · Feature Pipeline · Logistic Regression / Random Forest / XGBoost / LightGBM</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Config sidebar ────────────────────────────────────────────────────────
    with st.expander("⚡ Training Configuration", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            sample_size = st.selectbox(
                "Training sample size",
                [50_000, 100_000, 200_000, 500_000, 1_000_000, 3_200_000],
                index=1,
                format_func=lambda x: (
                    f"{x:,} — Fast test" if x == 50_000 else
                    f"{x:,} — Recommended" if x == 200_000 else
                    f"{x:,} — Full dataset (30+ min)" if x == 3_200_000 else
                    f"{x:,}"
                ),
                help="3,200,000 = all ~3.2M April subscribers. Warning: may take 30+ minutes."
            )
        with col2:
            test_split = st.slider("Test split %", 10, 40, 20) / 100
        with col3:
            st.markdown("<br>", unsafe_allow_html=True)
            show_label_dist = st.checkbox("Preview label distribution", value=True)

    # ── Label preview ─────────────────────────────────────────────────────────
    if show_label_dist:
        st.markdown("<div class='section-header'>Label Engineering Preview</div>", unsafe_allow_html=True)
        st.markdown("""
        <div style='background:#111827; border:1px solid #1e3a5f; border-radius:8px; padding:1rem; margin-bottom:1rem;'>
            <div style='font-family:Rajdhani,sans-serif; color:#00d4ff; font-size:1rem; margin-bottom:0.5rem;'>
                📋 Labeling Rules
            </div>
            <div style='font-family:JetBrains Mono,monospace; font-size:0.78rem; color:#94a3b8; line-height:1.8;'>
                If <b style='color:#00ff88;'>2 or more</b> of the following conditions are true:<br>
                &nbsp;&nbsp;• RECHARGE_AMOUNT ≤ 25th percentile<br>
                &nbsp;&nbsp;• DATA_USAGE_MB ≤ 25th percentile<br>
                &nbsp;&nbsp;• VOICE_REVENUE ≤ 25th percentile<br>
                &nbsp;&nbsp;• COMBO_BUNDLE_REVENUE = 0 (no bundle bought)<br>
                → Label: <span style='color:#ff6b35;'>special_promo_needed</span> (1)&nbsp;|&nbsp;
                  else: <span style='color:#00ff88;'>not_needed</span> (0)
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Train button ──────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🚀  START TRAINING", width="stretch"):
        _run_training(sample_size, test_split)

    # ── Show cached results if available ─────────────────────────────────────
    if "training_results" in st.session_state:
        _display_results(st.session_state["training_results"],
                         st.session_state["best_model_name"])


def _run_training(sample_size, test_split):
    logs = []

    def log(msg, color="#00ff88"):
        logs.append(f'<span style="color:{color};">{msg}</span>')

    progress = st.progress(0, text="Initialising…")
    log_box  = st.empty()

    try:
        # Step 1: Load data
        progress.progress(10, text="Loading April data from Oracle…")
        log("► Connecting to DWH_USER.SUBSCRIBER_USAGE_ANALYSIS…")
        log_box.markdown(f"<div class='log-box'>{'<br>'.join(logs)}</div>",
                         unsafe_allow_html=True)

        df = load_april_data(sample_size=sample_size)
        log(f"► Loaded {len(df):,} rows · {df.shape[1]} columns")
        progress.progress(25, text="Engineering labels…")
        log_box.markdown(f"<div class='log-box'>{'<br>'.join(logs)}</div>",
                         unsafe_allow_html=True)

        # Step 2: Labels
        df = engineer_label(df)
        promo_pct = df["PROMO_NEEDED"].mean() * 100
        log(f"► Labels: {promo_pct:.1f}% promo_needed · {100-promo_pct:.1f}% not_needed")
        progress.progress(40, text="Training models…")
        log_box.markdown(f"<div class='log-box'>{'<br>'.join(logs)}</div>",
                         unsafe_allow_html=True)

        # Step 3: Train
        log("► Training: Logistic Regression, Random Forest, XGBoost, LightGBM…")
        log_box.markdown(f"<div class='log-box'>{'<br>'.join(logs)}</div>",
                         unsafe_allow_html=True)

        results, best_name, _ = train_all_models(df, test_size=test_split)
        progress.progress(90, text="Saving best model…")

        log(f"✓ Training complete! Best model: <b style='color:#00d4ff;'>{best_name}</b>  "
            f"F1={results[best_name]['f1']:.4f}", "#00d4ff")
        log_box.markdown(f"<div class='log-box'>{'<br>'.join(logs)}</div>",
                         unsafe_allow_html=True)

        # Cache results
        st.session_state["training_results"]  = results
        st.session_state["best_model_name"]   = best_name
        st.session_state["label_distribution"] = df["PROMO_NEEDED"].value_counts().to_dict()
        progress.progress(100, text="Done ✓")
        st.success(f"✅ Best model: **{best_name}** saved to `models/best_model.pkl`")

    except Exception as e:
        st.error(f"Training failed: {e}")
        st.exception(e)


def _display_results(results: dict, best_name: str):
    st.markdown("<div class='section-header'>Model Comparison</div>", unsafe_allow_html=True)

    # ── Metrics table ──────────────────────────────────────────────────────────
    rows = []
    for name, r in results.items():
        rows.append({
            "Model": name,
            "Accuracy":  r["accuracy"],
            "Precision": r["precision"],
            "Recall":    r["recall"],
            "F1 Score":  r["f1"],
            "Best": "⭐" if name == best_name else "",
        })
    metrics_df = pd.DataFrame(rows).sort_values("F1 Score", ascending=False)
    st.dataframe(
        metrics_df.style
            .highlight_max(subset=["Accuracy", "Precision", "Recall", "F1 Score"],
                           color="#00d4ff22")
            .format({"Accuracy": "{:.4f}", "Precision": "{:.4f}",
                     "Recall": "{:.4f}", "F1 Score": "{:.4f}"}),
        width="stretch",
        hide_index=True,
    )

    # ── Bar chart comparison ───────────────────────────────────────────────────
    col_l, col_r = st.columns(2)
    with col_l:
        fig = go.Figure()
        metrics = ["accuracy", "precision", "recall", "f1"]
        colors  = ["#00d4ff", "#00ff88", "#ff6b35", "#7c3aed"]
        for metric, color in zip(metrics, colors):
            fig.add_trace(go.Bar(
                name=metric.capitalize(),
                x=list(results.keys()),
                y=[results[m][metric] for m in results],
                marker_color=color,
                opacity=0.85,
            ))
        fig.update_layout(barmode="group", title="All Metrics by Model",
                          legend=dict(bgcolor="#0a0f1e"), **PLOTLY_THEME)
        st.plotly_chart(fig, width="stretch")

    with col_r:
        # Confusion matrix for best model
        cm = results[best_name]["confusion"]
        cm_arr = np.array(cm)
        fig2 = ff.create_annotated_heatmap(
            z=cm_arr,
            x=["not_needed", "promo_needed"],
            y=["not_needed", "promo_needed"],
            colorscale=[[0, "#111827"], [1, "#00d4ff"]],
            annotation_text=cm_arr.astype(str),
        )
        fig2.update_layout(
            title=f"Confusion Matrix — {best_name}",
            **PLOTLY_THEME
        )
        st.plotly_chart(fig2, width="stretch")

    # ── Classification report ─────────────────────────────────────────────────
    with st.expander(f"📋 Full Classification Report — {best_name}"):
        report = results[best_name]["report"]
        report_rows = []
        for cls in ["0", "1", "macro avg", "weighted avg"]:
            if cls in report:
                r = report[cls]
                report_rows.append({
                    "Class": "not_needed" if cls == "0" else
                             "promo_needed" if cls == "1" else cls,
                    "Precision": round(r.get("precision", 0), 4),
                    "Recall":    round(r.get("recall", 0), 4),
                    "F1-Score":  round(r.get("f1-score", 0), 4),
                    "Support":   int(r.get("support", 0)),
                })
        st.dataframe(pd.DataFrame(report_rows), width="stretch", hide_index=True)
