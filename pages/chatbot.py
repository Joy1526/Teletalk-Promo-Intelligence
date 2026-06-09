import streamlit as st
import os
from groq import Groq
from utils.db import get_subscriber_row
from utils.ml_pipeline import load_best_model, predict_promo
from utils.offer_matcher import load_offers, match_offers_for_subscriber, format_offers_for_llm, format_offer_cards_html


def show():
    st.markdown("""
    <div class='header-banner'>
        <div class='header-title'>💬 AI Chatbot</div>
        <div class='header-sub'>LLaMA-3.3-70b · Groq · Subscriber-aware offer recommendations from Offers_dim.xlsx</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Init ──────────────────────────────────────────────────────────────────
    groq_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))
    if not groq_key:
        st.error("GROQ_API_KEY not set in .streamlit/secrets.toml")
        return

    client = Groq(api_key=groq_key)
    model_name, pipeline, feature_cols = load_best_model()
    offers_df = load_offers()

    # ── Session state ─────────────────────────────────────────────────────────
    if "chat_history"        not in st.session_state:
        st.session_state.chat_history = []
    if "active_msisdn"       not in st.session_state:
        st.session_state.active_msisdn = None
    if "subscriber_context"  not in st.session_state:
        st.session_state.subscriber_context = ""
    if "matched_offers_html" not in st.session_state:
        st.session_state.matched_offers_html = ""

    # ── MSISDN lookup panel ───────────────────────────────────────────────────
    with st.expander("🔎 Load Subscriber (enter MSISDN)", expanded=True):
        col1, col2 = st.columns([3, 1])
        with col1:
            msisdn_input = st.text_input(
                "MSISDN", placeholder="8801XXXXXXXXX",
                key="chatbot_msisdn", label_visibility="collapsed"
            )
        with col2:
            load_btn = st.button("Load", use_container_width=False)

        if load_btn and msisdn_input.strip():
            if pipeline is None:
                st.warning("No trained model found. Go to Train Models first.")
            else:
                with st.spinner("Fetching subscriber from Oracle…"):
                    try:
                        sub_df = get_subscriber_row(msisdn_input.strip())
                        if sub_df.empty:
                            st.error("MSISDN not found in database.")
                        else:
                            sub  = sub_df.iloc[0]
                            pred_df = predict_promo(sub_df, pipeline, feature_cols)
                            pred = pred_df.iloc[0]

                            promo_needed = int(pred["PROMO_NEEDED"])
                            promo_prob   = float(pred["PROMO_PROB"])

                            # Match offers
                            matched = match_offers_for_subscriber(sub, top_n=3)
                            offers_text = format_offers_for_llm(matched)
                            offers_html = format_offer_cards_html(matched)

                            # Build LLM context
                            ctx = (
                                f"Subscriber MSISDN: {msisdn_input.strip()}\n"
                                f"Product ID: {sub.get('PRODUCT_ID', 'Unknown')}\n"
                                f"Active days in April: {sub.get('ACTIVE_DAYS', 0)} out of 30\n"
                                f"Total recharge (April): {sub.get('RECHARGE_AMOUNT', 0):.2f} BDT\n"
                                f"Total data usage: {sub.get('DATA_USAGE_MB', 0):.2f} MB\n"
                                f"Total voice revenue: {sub.get('VOICE_REVENUE', 0):.2f} BDT\n"
                                f"MO call duration: {sub.get('MO_DURATION_MINS', 0):.2f} min\n"
                                f"MO call count: {sub.get('MO_CALL_COUNT', 0)}\n"
                                f"MT call count: {sub.get('MT_CALL_COUNT', 0)}\n"
                                f"MO SMS count: {sub.get('MO_SMS_COUNT', 0)}\n"
                                f"Data revenue: {sub.get('DATA_REVENUE', 0):.2f} BDT\n"
                                f"SMS revenue: {sub.get('SMS_REVENUE', 0):.2f} BDT\n"
                                f"Combo bundle revenue: {sub.get('COMBO_BUNDLE_REVENUE', 0):.2f} BDT\n"
                                f"\nML Prediction: {'PROMO NEEDED' if promo_needed else 'NOT NEEDED'} "
                                f"(confidence: {promo_prob:.1%})\n"
                                f"\nMatched offers from Offers_dim.xlsx:\n{offers_text}\n"
                            )

                            st.session_state.active_msisdn      = msisdn_input.strip()
                            st.session_state.subscriber_context = ctx
                            st.session_state.matched_offers_html = offers_html
                            st.success(f"✅ Loaded {msisdn_input.strip()}")

                    except Exception as e:
                        st.error(f"Error: {e}")

    # ── Show loaded subscriber info ────────────────────────────────────────────
    if st.session_state.active_msisdn:
        st.markdown(
            f"<div style='background:#111827; border:1px solid #1e3a5f; border-radius:8px; "
            f"padding:0.8rem 1.2rem; margin-bottom:0.5rem;'>"
            f"<span style='color:#64748b; font-size:0.8rem;'>ACTIVE SUBSCRIBER</span><br>"
            f"<span style='font-family:JetBrains Mono,monospace; color:#00d4ff; font-size:1rem;'>"
            f"{st.session_state.active_msisdn}</span>"
            f"</div>",
            unsafe_allow_html=True
        )

        # Show matched offers as cards
        if st.session_state.matched_offers_html:
            st.markdown("<div style='font-family:Rajdhani,sans-serif; font-size:0.85rem; "
                        "color:#64748b; text-transform:uppercase; letter-spacing:2px; "
                        "margin-bottom:0.5rem;'>Recommended Offers</div>",
                        unsafe_allow_html=True)
            st.markdown(st.session_state.matched_offers_html, unsafe_allow_html=True)

    # ── Chat history ──────────────────────────────────────────────────────────
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"], avatar="📡" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])

    # ── Chat input ────────────────────────────────────────────────────────────
    user_input = st.chat_input(
        "Ask about this subscriber, the offers, or why they need a promo…"
    )

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        # System prompt
        system_prompt = (
            "You are the Teletalk Promo Intelligence Assistant — an AI assistant "
            "for Bangladesh's state telecom operator Teletalk.\n\n"
            "Your job: Help the marketing team understand which subscribers need "
            "promotional offers and WHY, based on their April usage data.\n\n"
            "You have access to:\n"
            "- The subscriber's full April usage profile (recharge, data, voice, SMS, active days)\n"
            "- An ML model prediction (promo needed or not, with confidence %)\n"
            "- Matched offers from Teletalk's Offers_dim.xlsx catalog\n\n"
            "When answering:\n"
            "- Always explain WHY a subscriber needs or doesn't need a promo based on their data\n"
            "- Reference specific offer names from the matched offers list\n"
            "- Be concise and professional\n"
            "- Use simple language — the user may be a marketing executive, not technical\n"
            "- Always respond in English only\n"
            "- Don't write things like confidence\n"
        )

        if st.session_state.subscriber_context:
            system_prompt += (
                "\n\nCurrently loaded subscriber data:\n"
                + st.session_state.subscriber_context
            )
        else:
            system_prompt += (
                "\n\nNo subscriber is currently loaded. "
                "Ask the user to enter an MSISDN to load a subscriber profile."
            )

        messages = [{"role": "system", "content": system_prompt}]
        for h in st.session_state.chat_history[-10:]:
            messages.append({"role": h["role"], "content": h["content"]})

        with st.chat_message("assistant", avatar="📡"):
            placeholder = st.empty()
            full_response = ""
            try:
                stream = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=messages,
                    max_tokens=1024,
                    temperature=0.7,
                    stream=True,
                )
                for chunk in stream:
                    delta = chunk.choices[0].delta.content or ""
                    full_response += delta
                    placeholder.markdown(full_response + "▌")
                placeholder.markdown(full_response)
            except Exception as e:
                full_response = f"Groq error: {e}"
                placeholder.error(full_response)

        st.session_state.chat_history.append(
            {"role": "assistant", "content": full_response}
        )

    # ── Clear ─────────────────────────────────────────────────────────────────
    if st.session_state.chat_history:
        if st.button("🗑 Clear chat"):
            st.session_state.chat_history        = []
            st.session_state.active_msisdn       = None
            st.session_state.subscriber_context  = ""
            st.session_state.matched_offers_html = ""
            st.rerun()
