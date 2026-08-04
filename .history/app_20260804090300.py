import streamlit as st

st.set_page_config(
    page_title="AI Sign Language Translator",
    page_icon="🤟",
    layout="wide"
)

# -----------------------
# Header
# -----------------------

st.title("🤟 AI Sign Language Translator")

st.markdown("---")

# -----------------------
# Metrics
# -----------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Gesture",
        value="Waiting..."
    )

with col2:
    st.metric(
        label="Confidence",
        value="0%"
    )

with col3:
    st.metric(
        label="Status",
        value="Camera Off"
    )

st.markdown("---")

# -----------------------
# Camera Placeholder
# -----------------------

st.subheader("📷 Live Camera")

camera_placeholder = st.empty()

camera_placeholder.info(
    "Live camera integration will be added in the next step."
)

st.markdown("---")

# -----------------------
# Sidebar
# -----------------------

st.sidebar.title("Settings")

st.sidebar.write("Project Information")

st.sidebar.success("AI Sign Language Translator")

st.sidebar.write("Developer")

st.sidebar.info("Aditya Kulkarni")

st.sidebar.markdown("---")

st.sidebar.write("Controls")

st.sidebar.write("""
- Start Camera
- Stop Camera
- Exit
""")

st.markdown("---")

st.success("System Ready ✅")