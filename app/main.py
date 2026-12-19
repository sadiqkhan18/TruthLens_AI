import streamlit as st

st.set_page_config(page_title="TruthLens AI", page_icon="🔍", layout="wide")
st.title("🔍 TruthLens AI")
st.caption("Multimodal detection of real, AI-generated, or manipulated media")
st.info("Setup complete. Detection modules will be added phase by phase.")
c1, c2, c3 = st.columns(3)
c1.metric("Image module", "Not built")
c2.metric("Video module", "Not built")
c3.metric("Audio module", "Not built")
