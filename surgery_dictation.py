import hashlib
import os

import requests
import streamlit as st


def record_question(topic, default):
    key = "dictated_question_" + topic
    st.session_state.setdefault(key, default)

    if not hasattr(st, "audio_input"):
        st.info("Update Streamlit to enable the microphone. You can type below.")
        return key

    st.caption("Stopping the recording sends your audio to OpenAI for transcription.")
    audio = st.audio_input("Record question", key=key + "_mic")
    if audio is None:
        st.session_state.pop(key + "_last", None)
        return key

    data = audio.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    if st.session_state.get(key + "_last") == digest:
        return key

    token = os.getenv("OPENAI_API_KEY")
    if not token:
        st.warning("Voice input needs OPENAI_API_KEY in the terminal running Streamlit.")
        return key
    if len(data) > 24_000_000:
        st.warning("Please record a shorter question.")
        return key

    st.session_state[key + "_last"] = digest
    try:
        with st.spinner("Transcribing your question..."):
            response = requests.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": "Bearer " + token},
                files={"file": ("question.wav", data, "audio/wav")},
                data={"model": "gpt-4o-mini-transcribe"},
                timeout=(10, 60),
            )
            response.raise_for_status()
            text = response.json()["text"].strip()
        if text:
            st.session_state[key] = text
        else:
            st.warning("No speech was detected. Record again or type below.")
    except (requests.RequestException, ValueError, KeyError, AttributeError) as error:
        st.warning(f"Transcription failed: {error}. Record again or type below.")
    return key
