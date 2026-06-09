import pandas as pd
import numpy as np
import streamlit as st
import os

OFFERS_PATH = os.path.join(os.path.dirname(__file__), "..", "Offers_dim.xlsx")

# Offer types in the file:
# Data (262), Combo (82), Main Offer (67), FNF (26), Video (14),
# Voice (10), Others (9), Tariff (6), SMS (3), ...

# Types we actually recommend (ignore Employee Balance, RBT_Service etc.)
RECOMMENDABLE_TYPES = {"Data", "Voice", "Combo", "SMS", "FNF", "Video"}


@st.cache_data(show_spinner=False)
def load_offers() -> pd.DataFrame:
    if not os.path.exists(OFFERS_PATH):
        st.warning("Offers_dim.xlsx not found in project folder.")
        return pd.DataFrame()
    df = pd.read_excel(OFFERS_PATH)
    df.columns = [c.strip().upper().replace(" ", "_") for c in df.columns]
    return df


def _score_offers(offers: pd.DataFrame, sub: pd.Series) -> pd.DataFrame:
    """
    Score every offer 0-100 based on subscriber usage profile.

    Scoring rules per offer type:
    ┌─────────────┬────────────────────────────────────────────────────┐
    │ OFFER_TYPE  │ Score drivers                                      │
    ├─────────────┼────────────────────────────────────────────────────┤
    │ Data        │ DATA_USAGE_MB (higher = better match)              │
    │ Voice       │ MO_DURATION_MINS + MO_CALL_COUNT                   │
    │ SMS         │ MO_SMS_COUNT                                       │
    │ Combo       │ all usage low OR mixed usage                       │
    │ FNF         │ high call count (frequent caller)                  │
    │ Video       │ high data usage                                    │
    └─────────────┴────────────────────────────────────────────────────┘
    """
    data_mb   = float(sub.get("DATA_USAGE_MB",    0) or 0)
    voice_min = float(sub.get("MO_DURATION_MINS", 0) or 0)
    sms_count = float(sub.get("MO_SMS_COUNT",     0) or 0)
    call_cnt  = float(sub.get("MO_CALL_COUNT",    0) or 0)
    recharge  = float(sub.get("RECHARGE_AMOUNT",  0) or 0)
    active_d  = float(sub.get("ACTIVE_DAYS",      0) or 0)

    # Normalize each metric 0–1 using soft caps
    norm_data  = min(data_mb   / 5000, 1.0)   # 5 GB = max
    norm_voice = min(voice_min / 500,  1.0)   # 500 min = max
    norm_sms   = min(sms_count / 200,  1.0)   # 200 SMS = max
    norm_calls = min(call_cnt  / 100,  1.0)   # 100 calls = max
    norm_active = min(active_d / 30,   1.0)   # 30 days = max

    # Inactivity score (high = very inactive)
    inactive_score = 1.0 - norm_active

    # Mixed usage score (combo is good when nothing dominates)
    total_norm = norm_data + norm_voice + norm_sms
    if total_norm > 0:
        dominance = max(norm_data, norm_voice, norm_sms) / total_norm
        mixed_score = 1.0 - dominance   # low dominance = high mixed
    else:
        mixed_score = 1.0               # all zero = inactive = combo

    offers = offers.copy()

    def score_row(offer_type: str) -> float:
        t = str(offer_type).strip()
        if t == "Data":
            # Data users get high score; video users also count
            return round((norm_data * 0.8 + norm_active * 0.2) * 100, 1)
        elif t == "Voice":
            return round((norm_voice * 0.7 + norm_calls * 0.2 + norm_active * 0.1) * 100, 1)
        elif t == "SMS":
            return round((norm_sms * 0.8 + norm_active * 0.2) * 100, 1)
        elif t == "Combo":
            # Combo is best for inactive or mixed-usage subscribers
            return round((mixed_score * 0.5 + inactive_score * 0.3 + norm_active * 0.2) * 100, 1)
        elif t == "FNF":
            # FNF = Friends & Family — high call count
            return round((norm_calls * 0.7 + norm_voice * 0.2 + norm_active * 0.1) * 100, 1)
        elif t == "Video":
            return round((norm_data * 0.9 + norm_active * 0.1) * 100, 1)
        else:
            return 10.0  # low base score for unknown types

    offers["RELEVANCE_SCORE"] = offers["OFFER_TYPE"].apply(score_row)
    return offers


def match_offers_for_subscriber(sub: pd.Series, top_n: int = 3) -> pd.DataFrame:
    """
    Return top_n offers ranked by relevance score for this subscriber.
    Only recommends from RECOMMENDABLE_TYPES.
    Falls back to Combo if nothing scores above 20.
    """
    offers = load_offers()
    if offers.empty:
        return pd.DataFrame()

    # Filter to recommendable types only
    filtered = offers[offers["OFFER_TYPE"].isin(RECOMMENDABLE_TYPES)].copy()
    if filtered.empty:
        filtered = offers.copy()

    # Score all offers
    scored = _score_offers(filtered, sub)

    # Sort by score descending
    scored = scored.sort_values("RELEVANCE_SCORE", ascending=False)

    # If top score is very low (subscriber has zero usage), force Combo
    top_score = scored["RELEVANCE_SCORE"].iloc[0] if len(scored) > 0 else 0
    if top_score < 20:
        combo = scored[scored["OFFER_TYPE"] == "Combo"]
        if not combo.empty:
            scored = pd.concat([combo, scored]).drop_duplicates(subset=["OFFERING_ID"])

    return scored.head(top_n).reset_index(drop=True)


def format_offers_for_llm(offers_df: pd.DataFrame) -> str:
    """Format offers as a clean text block for the LLM system prompt."""
    if offers_df.empty:
        return "No matching offers found."
    lines = []
    for _, row in offers_df.iterrows():
        score = row.get("RELEVANCE_SCORE", "")
        score_str = f" | Score: {score}/100" if score != "" else ""
        lines.append(
            f"  - [{row['OFFER_TYPE']}] {row['OFFERING_NAME']} "
            f"(ID: {row['OFFERING_ID']}{score_str})"
        )
    return "\n".join(lines)


def format_offer_cards_html(offers_df: pd.DataFrame) -> str:
    """Return HTML cards with relevance score bar for Streamlit display."""
    if offers_df.empty:
        return "<p style='color:#64748b;'>No matching offers found.</p>"

    colors = ["#00d4ff", "#00ff88", "#ff6b35"]
    cards = []
    for i, (_, row) in enumerate(offers_df.iterrows()):
        color = colors[i % len(colors)]
        score = float(row.get("RELEVANCE_SCORE", 0))
        score_color = (
            "#00ff88" if score >= 70 else
            "#f59e0b" if score >= 40 else
            "#ff6b35"
        )

        cards.append(f"""
        <div style='background:#111827; border:1px solid {color}33;
                    border-left:3px solid {color}; border-radius:8px;
                    padding:1rem 1.2rem; margin-bottom:0.8rem;'>
            <div style='display:flex; justify-content:space-between; align-items:center;'>
                <span style='font-family:Rajdhani,sans-serif; font-size:1.1rem;
                             font-weight:700; color:{color};'>{row['OFFERING_NAME']}</span>
                <span style='font-family:JetBrains Mono,monospace; font-size:0.8rem;
                             color:#64748b; background:#1a2235; padding:0.2rem 0.6rem;
                             border-radius:4px;'>ID: {row['OFFERING_ID']}</span>
            </div>
            <div style='display:flex; justify-content:space-between;
                        align-items:center; margin-top:0.5rem;'>
                <span style='font-size:0.75rem; color:#64748b; text-transform:uppercase;
                             letter-spacing:1px;'>{row['OFFER_TYPE']}</span>
                <span style='font-family:JetBrains Mono,monospace; font-size:0.8rem;
                             color:{score_color}; font-weight:700;'>
                    {score:.0f}/100
                </span>
            </div>
            <div style='margin-top:0.4rem; background:#1a2235;
                        border-radius:4px; height:4px; overflow:hidden;'>
                <div style='height:100%; width:{score}%;
                            background:linear-gradient(90deg, {color}, {score_color});
                            border-radius:4px;'></div>
            </div>
        </div>
        """.strip())
    return "\n".join(cards)
