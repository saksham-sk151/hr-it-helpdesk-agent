"""Streamlit screen: type or speak a question, read and hear the answer."""

import hashlib
import logging
import uuid

import streamlit as st

from app import voice
from app.graph import HelpdeskService

logging.basicConfig(level=logging.INFO)
logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
st.set_page_config(page_title="HR/IT Helpdesk", page_icon=":material/support_agent:")

VERDICTS = {
    "injection": "Blocked: prompt injection",
    "off_topic": "Blocked: not an HR/IT question",
    "sensitive_data": "Blocked: private employee data",
    "too_long": "Blocked: question too long",
    "empty": "No question heard",
    "error": "Error",
}


@st.cache_resource(show_spinner="Starting the helpdesk agent...")
def get_service() -> HelpdeskService:
    return HelpdeskService()


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        if message.get("verdict") in VERDICTS:
            st.caption(f":material/shield: {VERDICTS[message['verdict']]}")
        if message.get("pii"):
            st.caption(f":material/visibility_off: Redacted: {', '.join(message['pii'])}")
        if message.get("sources"):
            st.caption("Sources: " + " · ".join(message["sources"]))
        if message.get("steps"):
            with st.expander("Tool calls"):
                for step in message["steps"]:
                    label = " (MCP)" if step["tool"] == "execute_sql" else ""
                    st.markdown(f"**{step['tool']}**{label}")
                    st.json(step["input"])
                    st.code(step["result"], language=None)


def handle(question: str, spoken: bool) -> None:
    with st.spinner("Checking..."):
        reply = service.ask(question, st.session_state.session_id)
    # Show the redacted question, never the raw text.
    asked = reply.question or ("(no question heard)" if reply.verdict == "empty" else "(question not shown)")
    st.session_state.messages += [
        {"role": "user", "text": asked},
        {
            "role": "assistant",
            "text": reply.answer,
            "verdict": reply.verdict,
            "sources": reply.sources,
            "pii": reply.pii,
            "steps": reply.steps,
        },
    ]
    if spoken:
        with st.spinner("Preparing the spoken answer..."):
            st.session_state.speech = voice.synthesise(reply.answer)


st.title("HR/IT Helpdesk")
st.caption("Ask about leave, expenses, remote work, passwords, laptops or VPN.")

st.session_state.setdefault("session_id", str(uuid.uuid4()))
st.session_state.setdefault("messages", [])

try:
    service = get_service()
except Exception as error:
    st.error(f"The agent couldn't start. {error}")
    st.stop()

with st.sidebar:
    st.header("Ask by voice")
    recording = st.audio_input("Record a question")
    if recording:
        audio = recording.getvalue()
        digest = hashlib.sha256(audio).hexdigest()
        if st.session_state.get("last_audio") != digest:  # don't answer the same clip twice
            st.session_state.last_audio = digest
            with st.spinner("Listening..."):
                transcript = voice.transcribe(audio)
            handle(transcript, spoken=True)
    if st.button("New conversation"):
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.pop("speech", None)

if typed := st.chat_input("Type a question, such as: how many leave days does E102 have left?"):
    st.session_state.pop("speech", None)
    handle(typed, spoken=False)

for item in st.session_state.messages:
    show(item)

if speech := st.session_state.get("speech"):
    st.audio(speech, format="audio/wav", autoplay=True)
