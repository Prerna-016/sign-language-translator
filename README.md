# 🤟 SignBridge — Real-time ASL Sign Language Translator

A real-time American Sign Language (ASL) hand gesture recognition system that translates hand gestures into text and speech using computer vision and machine learning.

---

## 📌 Project Overview

| Detail | Info |
|---|---|
| **Project Type** | BTech Final Year Project (AI/ML) |
| **Domain** | Computer Vision + Machine Learning |
| **Models Used** | Random Forest, LSTM |
| **Best Accuracy** | 99.60% (Random Forest) |
| **Classes** | 31 (A–Z + 5 gestures) |
| **Training Samples** | 6,200 |

---

## 🎯 Problem Statement

Over 1.8 crore people in India are deaf or mute. Communication between hearing-impaired individuals and others remains a major barrier. This project bridges that gap by translating ASL hand gestures into text and speech in real-time.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| **MediaPipe** | Real-time hand landmark detection (21 points) |
| **OpenCV** | Webcam feed processing |
| **Random Forest** | Primary classification model |
| **LSTM (TensorFlow)** | Deep learning comparison model |
| **Streamlit** | Web application interface |
| **pyttsx3** | Text-to-speech output |

---

## 📊 Results

| Model | Accuracy |
|---|---|
| Random Forest | **99.60%** |
| LSTM | **96.21%** |

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/Prerna-016/sign-language-translator.git

# 2. Install dependencies
pip install mediapipe==0.10.11 opencv-python scikit-learn streamlit numpy pandas pyttsx3 seaborn matplotlib protobuf==3.20.3

# 3. Run the app
streamlit run 3_app.py
```

---

## ✋ Supported Signs

**Alphabets:** A B C D E F G H I J K L M N O P Q R S T U V W X Y Z

**Gestures:** THUMBSUP · THUMBSDOWN · CALL · ROCK · STOP

---

## 📁 Project Structure


sign-language-translator/
├── 1_collect_data.py      # Data collection script
├── 2_train_model.py       # Random Forest training
├── 3_app.py               # Streamlit web application
├── 4_lstm_model.py        # LSTM model training
├── fix_data.py            # Dataset balancing utility
├── data/                  # Collected landmark data
└── model/                 # Saved models and plots
