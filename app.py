import streamlit as st

st.set_page_config(
    page_title="Teletalk Promo Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - dark telecom theme
st.markdown("""
<style>
/* Hide Streamlit auto-generated top navigation */
[data-testid="stSidebarNav"] {
    display: none !important;
}
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@400;600;700&family=JetBrains+Mono:wght@400;600&family=Inter:wght@300;400;500&display=swap');

:root {
    --bg-primary: #0a0f1e;
    --bg-card: #111827;
    --bg-panel: #1a2235;
    --accent-cyan: #00d4ff;
    --accent-green: #00ff88;
    --accent-orange: #ff6b35;
    --accent-purple: #7c3aed;
    --text-primary: #e2e8f0;
    --text-muted: #64748b;
    --border: #1e3a5f;
}

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1526 0%, #0a0f1e 100%) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: var(--text-primary) !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
}

h1, h2, h3 {
    font-family: 'Rajdhani', sans-serif !important;
    letter-spacing: 1px;
}

.stButton > button {
    background: linear-gradient(135deg, #00d4ff22, #7c3aed33) !important;
    border: 1px solid var(--accent-cyan) !important;
    color: var(--accent-cyan) !important;
    font-family: 'Rajdhani', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    letter-spacing: 1px !important;
    border-radius: 6px !important;
    padding: 0.5rem 1.5rem !important;
    transition: all 0.3s ease !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #00d4ff44, #7c3aed55) !important;
    box-shadow: 0 0 20px #00d4ff44 !important;
    transform: translateY(-1px) !important;
}

.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.2rem 1.5rem;
    position: relative;
    overflow: hidden;
}

.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: var(--accent-cyan);
}

.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2rem;
    font-weight: 600;
    color: var(--accent-cyan);
}

.metric-label {
    font-family: 'Rajdhani', sans-serif;
    font-size: 0.85rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-top: 0.2rem;
}

.section-header {
    font-family: 'Rajdhani', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: var(--accent-cyan);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
    text-transform: uppercase;
    letter-spacing: 2px;
}

.status-badge {
    display: inline-block;
    padding: 0.2rem 0.7rem;
    border-radius: 20px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
}

.badge-needed {
    background: #ff6b3520;
    border: 1px solid var(--accent-orange);
    color: var(--accent-orange);
}

.badge-not-needed {
    background: #00ff8820;
    border: 1px solid var(--accent-green);
    color: var(--accent-green);
}

.stDataFrame {
    background: var(--bg-card) !important;
}

div[data-testid="metric-container"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem;
}

.stSelectbox > div > div {
    background: var(--bg-panel) !important;
    border-color: var(--border) !important;
    color: var(--text-primary) !important;
}

.stTextInput > div > div > input {
    background: var(--bg-panel) !important;
    border-color: var(--border) !important;
    color: var(--text-primary) !important;
    font-family: 'JetBrains Mono', monospace !important;
}

.stProgress > div > div > div {
    background: linear-gradient(90deg, var(--accent-cyan), var(--accent-purple)) !important;
}

.header-banner {
    background: linear-gradient(135deg, #0d1f3c 0%, #1a0a3e 50%, #0a1f2e 100%);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}

.header-banner::after {
    content: '📡';
    position: absolute;
    right: 2rem;
    top: 50%;
    transform: translateY(-50%);
    font-size: 3rem;
    opacity: 0.15;
}

.header-title {
    font-family: 'Rajdhani', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    color: var(--accent-cyan);
    letter-spacing: 3px;
    text-transform: uppercase;
    margin: 0;
}

.header-sub {
    font-family: 'Inter', sans-serif;
    font-size: 0.85rem;
    color: var(--text-muted);
    margin-top: 0.3rem;
}

.log-box {
    background: #050a14;
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 1rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: var(--accent-green);
    max-height: 250px;
    overflow-y: auto;
}
</style>
""", unsafe_allow_html=True)

# Sidebar navigation
with st.sidebar:
    st.markdown("""
    <div style='padding: 1rem 0; border-bottom: 1px solid #1e3a5f; margin-bottom: 1.5rem;'>
        <div style='font-family: Rajdhani, sans-serif; font-size: 1.5rem; font-weight: 700;
                    color: #00d4ff; letter-spacing: 3px;'>TELETALK</div>
        <div style='font-family: Inter, sans-serif; font-size: 0.7rem; color: #64748b;
                    letter-spacing: 2px; text-transform: uppercase;'>Promo Intelligence v1.0</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🏠  Dashboard", "⚙️  Train Models", "🎯  Predict & Recommend", "💬  AI Chatbot"],
        label_visibility="collapsed"
    )

# Route pages
if page == "🏠  Dashboard":
    from pages import dashboard
    dashboard.show()
elif page == "⚙️  Train Models":
    from pages import train
    train.show()
elif page == "🎯  Predict & Recommend":
    from pages import predict
    predict.show()
elif page == "💬  AI Chatbot":
    from pages import chatbot
    chatbot.show()
