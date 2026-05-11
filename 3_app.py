import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import pickle
import pyttsx3
import threading
import time

st.set_page_config(
    page_title="SignBridge",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@300;400;500&family=DM+Sans:wght@300;400;500;700&family=Playfair+Display:wght@700;900&display=swap');

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0.8rem 1.5rem; max-width: 1400px; }

.stApp { background: #f5f0e8; color: #1a1a1a; }

.top-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 2px solid #1a1a1a;
    padding-bottom: 0.6rem;
    margin-bottom: 0.8rem;
}
.brand {
    font-family: 'Playfair Display', serif;
    font-size: 1.6rem;
    font-weight: 900;
    color: #1a1a1a;
    line-height: 1;
    letter-spacing: -0.5px;
}
.brand-tag {
    font-family: 'DM Mono', monospace;
    font-size: 0.6rem;
    color: #999;
    letter-spacing: 2px;
    margin-top: 0.15rem;
}
.top-stats {
    text-align: right;
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    color: #666;
    line-height: 1.7;
}
.top-stats b { color: #1a1a1a; }

.section-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.6rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    color: #bbb;
    margin-bottom: 0.4rem;
    border-left: 2px solid #e85d26;
    padding-left: 0.4rem;
}

.pred-box {
    border: 1.5px solid #1a1a1a;
    border-radius: 3px;
    padding: 0.7rem 1rem;
    background: #fff;
    margin-bottom: 0.6rem;
    box-shadow: 3px 3px 0px #1a1a1a;
}
.pred-big {
    font-family: 'Playfair Display', serif;
    font-size: 1.8rem;
    font-weight: 900;
    color: #e85d26;
    line-height: 1;
    letter-spacing: -0.5px;
}
.conf-track {
    background: #f0ebe0;
    height: 5px;
    border-radius: 0;
    margin-top: 0.6rem;
    border: 1px solid #e0d9cc;
    overflow: hidden;
}
.conf-fill {
    height: 100%;
    background: #e85d26;
    transition: width 0.4s ease;
}
.conf-num {
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    color: #aaa;
    margin-top: 0.2rem;
    text-align: right;
}

.word-box {
    border: 1.5px solid #1a1a1a;
    border-radius: 3px;
    padding: 0.7rem 1rem;
    background: #fff;
    margin-bottom: 0.6rem;
    box-shadow: 3px 3px 0px #1a1a1a;
}
.word-big {
    font-family: 'DM Mono', monospace;
    font-size: 1rem;
    font-weight: 500;
    color: #1a1a1a;
    min-height: 1.4rem;
    letter-spacing: 2px;
    word-break: break-all;
}
.sentence-small {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.8rem;
    color: #888;
    margin-top: 0.4rem;
    min-height: 1rem;
    font-style: italic;
}

.stButton > button {
    background: #fff !important;
    border: 1.5px solid #1a1a1a !important;
    color: #1a1a1a !important;
    border-radius: 3px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 0.7rem !important;
    padding: 0.4rem 0.8rem !important;
    box-shadow: 2px 2px 0px #1a1a1a !important;
    transition: all 0.15s !important;
    width: 100% !important;
    letter-spacing: 1px !important;
}
.stButton > button:hover {
    transform: translate(1px, 1px) !important;
    box-shadow: 1px 1px 0px #1a1a1a !important;
    background: #f0ebe0 !important;
}

.speak-wrap > div > button {
    background: #e85d26 !important;
    border: 1.5px solid #1a1a1a !important;
    color: #fff !important;
    box-shadow: 2px 2px 0px #1a1a1a !important;
    font-weight: 500 !important;
}
.speak-wrap > div > button:hover {
    background: #c94d1e !important;
    transform: translate(1px, 1px) !important;
    box-shadow: 1px 1px 0px #1a1a1a !important;
    color: #fff !important;
}

.signs-wrap {
    border: 1.5px solid #ddd;
    border-radius: 3px;
    padding: 0.6rem 0.8rem;
    background: #faf7f2;
    margin-top: 0.3rem;
}
.signs-row {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    color: #666;
    letter-spacing: 1.5px;
    line-height: 1.9;
}
.signs-row .gesture { color: #e85d26; font-weight: 500; }

hr.divider {
    border: none;
    border-top: 1px solid #e0d9cc;
    margin: 0.6rem 0;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    with open("model/sign_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/labels.pkl", "rb") as f:
        labels = pickle.load(f)
    return model, labels

model, labels = load_model()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

def speak(text):
    def _speak():
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=_speak, daemon=True).start()

# Header
st.markdown("""
<div class="top-bar">
    <div>
        <div class="brand">SignBridge</div>
        <div class="brand-tag">Real-time ASL Hand Gesture Translator</div>
    </div>
    <div class="top-stats">
        <b>Random Forest</b> — 99.60% &nbsp;|&nbsp; <b>LSTM</b> — 96.21% &nbsp;|&nbsp; <b>31 classes</b> &nbsp;|&nbsp; <b>6,200</b> samples
    </div>
</div>
""", unsafe_allow_html=True)

col_cam, col_panel = st.columns([3, 2], gap="medium")

with col_cam:
    st.markdown('<div class="section-label">Live Feed</div>', unsafe_allow_html=True)
    run = st.toggle("Camera On", value=True)
    cam_container = st.empty()

with col_panel:
    pred_placeholder = st.empty()
    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Word Builder</div>', unsafe_allow_html=True)
    word_placeholder = st.empty()

    b1, b2 = st.columns(2)
    with b1:
        space_btn = st.button("Add Space  ␣")
    with b2:
        clear_btn = st.button("Clear  ✕")

    st.markdown('<div class="speak-wrap">', unsafe_allow_html=True)
    speak_btn = st.button("🔊  Speak Sentence", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Supported Signs</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="signs-wrap">
        <div class="signs-row">A B C D E F G H I J K L M N O P Q R S T U V W X Y Z</div>
        <div class="signs-row">
            <span class="gesture">THUMBSUP &nbsp; THUMBSDOWN &nbsp; CALL &nbsp; ROCK &nbsp; STOP</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

if "word" not in st.session_state:
    st.session_state.word = ""
if "sentence" not in st.session_state:
    st.session_state.sentence = ""

if space_btn:
    st.session_state.sentence += st.session_state.word + " "
    st.session_state.word = ""
if clear_btn:
    st.session_state.word = ""
    st.session_state.sentence = ""
if speak_btn and (st.session_state.sentence or st.session_state.word):
    speak(st.session_state.sentence + st.session_state.word)

cap = cv2.VideoCapture(0)
last_letter = ""
last_time = time.time()

while run:
    ret, frame = cap.read()
    if not ret:
        st.error("Webcam not found!")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    prediction = "—"
    confidence = 0.0

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(
            frame, hand, mp_hands.HAND_CONNECTIONS,
            mp_draw.DrawingSpec(color=(232, 93, 38), thickness=2, circle_radius=4),
            mp_draw.DrawingSpec(color=(26, 26, 26), thickness=2)
        )

        features = [c for lm in hand.landmark for c in [lm.x, lm.y, lm.z]]
        proba = model.predict_proba([features])[0]
        confidence = float(max(proba))
        prediction = labels[np.argmax(proba)]

        if prediction == last_letter and confidence > 0.80:
            if time.time() - last_time > 2:
                st.session_state.word += prediction
                last_time = time.time()
        else:
            last_letter = prediction
            last_time = time.time()

        cv2.putText(frame, f"{prediction}  {confidence*100:.0f}%",
                    (12, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (232, 93, 38), 2)

    cam_container.image(frame, channels="BGR", use_container_width=True)

    conf_pct = int(confidence * 100)
    pred_placeholder.markdown(f"""
    <div class="section-label">Detected Sign</div>
    <div class="pred-box">
        <div class="pred-big">{prediction}</div>
        <div class="conf-track"><div class="conf-fill" style="width:{conf_pct}%"></div></div>
        <div class="conf-num">confidence &nbsp;{conf_pct}%</div>
    </div>
    """, unsafe_allow_html=True)

    word_placeholder.markdown(f"""
    <div class="word-box">
        <div class="word-big">{st.session_state.word if st.session_state.word else '&nbsp;'}</div>
        <div class="sentence-small">{st.session_state.sentence if st.session_state.sentence else 'sentence will appear here...'}</div>
    </div>
    """, unsafe_allow_html=True)

cap.release()