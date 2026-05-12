import streamlit as st
import numpy as np
import pickle
import pandas as pd

st.set_page_config(
    page_title="SignBridge",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=Playfair+Display:wght@700;900&display=swap');
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0.8rem 1.5rem; }
.stApp { background: #f5f0e8; color: #1a1a1a; }
.brand { font-family: 'Playfair Display', serif; font-size: 1.8rem; font-weight: 900; color: #1a1a1a; }
.brand-tag { font-family: 'DM Mono', monospace; font-size: 0.6rem; color: #999; letter-spacing: 2px; }
.stat-box { background: #fff; border: 1.5px solid #1a1a1a; border-radius: 4px; padding: 1rem; box-shadow: 3px 3px 0px #1a1a1a; text-align: center; }
.stat-num { font-size: 2rem; font-weight: 900; color: #e85d26; font-family: 'DM Mono', monospace; }
.stat-label { font-size: 0.65rem; color: #888; letter-spacing: 2px; font-family: 'DM Mono', monospace; }
.info-box { background: #fff; border: 1.5px solid #1a1a1a; border-radius: 4px; padding: 1.2rem; box-shadow: 3px 3px 0px #1a1a1a; margin-top: 0.8rem; font-size: 0.9rem; line-height: 1.7; }
.section-label { font-family: 'DM Mono', monospace; font-size: 0.6rem; letter-spacing: 3px; text-transform: uppercase; color: #bbb; margin-bottom: 0.4rem; border-left: 2px solid #e85d26; padding-left: 0.4rem; }
.signs-wrap { border: 1.5px solid #ddd; border-radius: 3px; padding: 0.6rem 0.8rem; background: #faf7f2; margin-top: 0.3rem; }
.signs-row { font-family: 'DM Mono', monospace; font-size: 0.72rem; color: #666; letter-spacing: 1.5px; line-height: 2; }
.gesture { color: #e85d26; font-weight: 500; }
.step-box { background: #fff; border: 1.5px solid #1a1a1a; border-radius: 4px; padding: 0.6rem 1rem; box-shadow: 2px 2px 0px #1a1a1a; margin-bottom: 0.5rem; font-size: 0.85rem; }
.step-num { color: #e85d26; font-weight: 700; font-family: 'DM Mono', monospace; }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div style="border-bottom: 2px solid #1a1a1a; padding-bottom: 0.6rem; margin-bottom: 1rem; display:flex; justify-content:space-between; align-items:center;">
    <div>
        <div class="brand">🤟 SignBridge</div>
        <div class="brand-tag">REAL-TIME ASL HAND GESTURE TRANSLATOR</div>
    </div>
    <div style="text-align:right; font-family:'DM Mono',monospace; font-size:0.65rem; color:#666;">
        <b style="color:#1a1a1a">IIMT University</b> &nbsp;·&nbsp; BTech AI/ML &nbsp;·&nbsp; 2025–26
    </div>
</div>
""", unsafe_allow_html=True)

# Stats
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown('<div class="stat-box"><div class="stat-num">99.60%</div><div class="stat-label">RF ACCURACY</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="stat-box"><div class="stat-num">96.21%</div><div class="stat-label">LSTM ACCURACY</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="stat-box"><div class="stat-num">31</div><div class="stat-label">SIGN CLASSES</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown('<div class="stat-box"><div class="stat-num">6,200</div><div class="stat-label">TRAINING SAMPLES</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown('<div class="section-label">About This Project</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    <b>SignBridge</b> is a real-time ASL hand gesture recognition system that translates 
    hand signs into text and speech using Computer Vision and Machine Learning.<br><br>
    Over <b>1.8 crore</b> people in India are deaf or hard of hearing. This project 
    bridges the communication gap by recognizing 31 hand gestures in real-time.<br><br>
    <b>Tech Stack:</b> MediaPipe · OpenCV · Random Forest · LSTM · Streamlit · pyttsx3
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">How It Works</div>', unsafe_allow_html=True)
    steps = [
        ("01", "Webcam captures live hand gesture"),
        ("02", "MediaPipe extracts 21 landmarks → 63 features"),
        ("03", "Random Forest classifies the gesture (99.60%)"),
        ("04", "Predicted letter added to word builder"),
        ("05", "Text-to-speech converts sentence to audio"),
    ]
    for num, text in steps:
        st.markdown(f'<div class="step-box"><span class="step-num">{num} —</span> {text}</div>', unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="section-label">Model Comparison</div>', unsafe_allow_html=True)
    df = pd.DataFrame({
        'Model': ['Random Forest', 'LSTM'],
        'Accuracy': ['99.60%', '96.21%'],
        'Training Time': ['~2 min', '~15 min'],
        'Features Used': ['63 landmarks', '63 landmarks'],
        'Best For': ['Real-time use', 'Sequential data']
    })
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Supported Signs</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="signs-wrap">
        <div class="signs-row">A B C D E F G H I J K L M N O P Q R S T U V W X Y Z</div>
        <div class="signs-row"><span class="gesture">THUMBSUP &nbsp;·&nbsp; THUMBSDOWN &nbsp;·&nbsp; CALL &nbsp;·&nbsp; ROCK &nbsp;·&nbsp; STOP</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">Run Locally</div>', unsafe_allow_html=True)
    st.code("""git clone https://github.com/Prerna-016/sign-language-translator
pip install -r requirements.txt
streamlit run 3_app.py""", language="bash")

st.markdown("---")
st.markdown("""
<div style="text-align:center; font-family:'DM Mono',monospace; font-size:0.65rem; color:#aaa;">
    Developed by <b style="color:#1a1a1a">Prerna Singh</b> &nbsp;·&nbsp; BTech AI/ML &nbsp;·&nbsp; IIMT University
    &nbsp;·&nbsp; <a href="https://github.com/Prerna-016/sign-language-translator" style="color:#e85d26;">GitHub Repository</a>
</div>
""", unsafe_allow_html=True)