import streamlit as st

st.set_page_config(
    page_title="AI Sign Language Translator",
    page_icon="🤟",
    layout="wide"
)

st.title("🤟 AI Sign Language Translator")

st.markdown("---")

st.write("### Welcome!")

st.info("""
This application recognizes hand gestures using AI.

### Features
- 🤚 Real-time Hand Detection
- 🧠 AI Gesture Recognition
- 📊 Confidence Score
- ⚡ Fast Prediction
- 🎥 Live Camera (Coming Soon)
""")

st.markdown("---")

st.success("Project Developed by Aditya Kulkarni")