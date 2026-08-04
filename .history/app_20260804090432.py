import streamlit as st

st.set_page_config(
    page_title="AI Sign Language Translator",
    page_icon="🤟",
    layout="wide"
)

st.title("🤟 AI Sign Language Translator")

st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Gesture", "Waiting...")

with col2:
    st.metric("Confidence", "0 %")

with col3:
    st.metric("Status", "Ready")

st.markdown("---")

st.subheader("📷 Camera")

st.info("Camera integration is coming in the next step.")

start = st.button("▶ Start Camera")
stop = st.button("⏹ Stop Camera")

if start:
    st.success("Camera Started")

if stop:
    st.warning("Camera Stopped")

st.markdown("---")

st.sidebar.title("Project")

st.sidebar.success("AI Sign Language Translator")

st.sidebar.write("Developer")

st.sidebar.info("Aditya Kulkarni")

st.sidebar.markdown("---")

st.sidebar.write("Version 1.0")

st.sidebar.write("Python + MediaPipe + Scikit-Learn")