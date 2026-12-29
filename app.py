"""Step 4: the Streamlit demo app."""
import json
import os
import tempfile

import streamlit as st
import torch

from common import SR, SmallCNN, embed, fix_length, load_audio, load_ecapa, log_mel

st.set_page_config(page_title="My Voice Detector", page_icon="🎙️")


@st.cache_resource
def load_detector():
    with open("results.json") as f:
        results = json.load(f)
    name = results["best"]
    threshold = results[name]["threshold"]
    if name == "cnn":
        model = SmallCNN()
        model.load_state_dict(torch.load("cnn.pt", map_location="cpu"))
        model.eval()
        me = None
    else:
        model = load_ecapa()
        me = torch.load("my_voice.pt", map_location="cpu")
    return name, threshold, model, me


def check_audio_bytes(data, suffix, name, threshold, model, me):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        x = load_audio(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    if len(x) < SR:
        return None, "Too short. Speak for about 3 seconds."
    x = fix_length(x)
    if name == "cnn":
        with torch.no_grad():
            score = torch.sigmoid(model(log_mel(x)[None])).item()
    else:
        score = float(embed(model, x) @ me)
    is_me = score >= threshold
    return (is_me, score), None


name, threshold, model, me = load_detector()

st.title("My Voice Detector")
st.write(f"Record or upload about 3 seconds of speech. Active model: **`{name}`** (needs score `>= {threshold:.2f}`).")

tab_mic, tab_upload = st.tabs(["Record microphone", "Upload audio file"])

audio_data = None
suffix = ".wav"

with tab_mic:
    recorded = st.audio_input("Speak for about 3 seconds")
    if recorded is not None:
        audio_data = recorded.getvalue()
        suffix = ".wav"

with tab_upload:
    uploaded = st.file_uploader("Upload a clip", type=["wav", "mp3", "ogg", "flac"])
    if uploaded is not None:
        audio_data = uploaded.getvalue()
        _, ext = os.path.splitext(uploaded.name)
        suffix = ext or ".wav"

if audio_data is not None:
    st.audio(audio_data)
    with st.spinner("Checking voice..."):
        result, error = check_audio_bytes(audio_data, suffix, name, threshold, model, me)
    if error:
        st.warning(error)
    else:
        is_me, score = result
        if is_me:
            st.success(f"Me (score {score:.2f}, needs {threshold:.2f})")
        else:
            st.error(f"Not me (score {score:.2f}, needs {threshold:.2f})")
        st.progress(max(0.0, min(1.0, score)))
