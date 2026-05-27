import pandas as pd
import streamlit as st

from src.agents.coordinator_agent import CoordinatorAgent
from src.speech_utils import speech_to_text, text_to_speech

st.set_page_config(page_title="Share Trading Bot", layout="wide")

st.title("Share Trading Recommendation Bot")
st.caption("Use text and voice input to interact with the bot")

bot = CoordinatorAgent()
stocks = bot.stock_list()
stocks["display"] = stocks["stock_code"] + " - " + stocks["company_name"]

selected = st.selectbox("Select a listed company", stocks["display"])
stock_code = selected.split(" - ")[0]

question = st.text_area(
    "Type your question",
    height=90,
)

audio = st.audio_input("Optional: record your question")
if audio:
    transcript = speech_to_text(audio.getvalue())
    if transcript:
        st.success(f"Speech recognised: {transcript}")
        question = transcript
    else:
        st.info("Voice was recorded, but speech-to-text is not configured or no text was recognised.")

if st.button("Run Recommendation Bot", type="primary"):
    with st.spinner("Running data, analysis, ML and explanation agents..."):
        result = bot.analyse(stock_code, question)

    analysis = result["analysis"]
    latest = result["stock_data"]["latest"]

    st.markdown(result["explanation"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final action", result["final_action"])
    c2.metric("Fundamental", analysis["fundamental"]["signal"])
    c3.metric("Technical", analysis["technical"]["signal"])
    c4.metric("Stop loss", f"AUD {analysis['risk']['stop_loss']:.2f}")

    st.subheader("Price chart")
    chart_data = result["stock_data"]["prices"].copy()
    chart_data["date"] = pd.to_datetime(chart_data["date"])
    chart_data = chart_data.tail(120).set_index("date")[["close", "ma20", "ma50"]]
    st.line_chart(chart_data)

    spoken = text_to_speech(result["explanation"])
    if spoken:
        st.subheader("Spoken answer")
        st.audio(spoken, format="audio/wav")
