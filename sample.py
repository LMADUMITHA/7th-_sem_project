import streamlit as st
import torch
from inference import predict
from gradcam import generate_gradcam_single
from model import create_model
import os
from PIL import Image
from torchvision import transforms
import time
import random
from gtts import gTTS
import speech_recognition as sr
import difflib  # ✅ fuzzy matching for speech test

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Alzheimer's Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
    <style>
        .main { background-color: #f5f7fa; }
        .stButton>button {
            background-color: #852153;
            color: white;
            border-radius: 8px;
            height: 3em;
            width: 100%;
            font-weight: bold;
        }
        .card {
            background-color: white;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
            margin-bottom: 20px;
            text-align: center;
        }
        .header {
            font-size: 36px;
            font-weight: bold;
            color: #852153;
            text-align: center;
            margin-bottom: 10px;
        }
        .patient-card {
            background: white;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0px 4px 10px rgba(0,0,0,0.1);
            margin-top: 10px;
            line-height: 1.8;
        }
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# Sidebar Navigation
# -----------------------------
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Home", "Reaction Time Test", "Speech Memory Test", "Speech Repetition Test"]
)

# -----------------------------
# Load Model (for Home page)
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = create_model(num_classes=4)
model_path = os.path.join("models", "alzheimer_model.pth")
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# -----------------------------
# Helper: Play TTS
# -----------------------------
def play_tts(text, filename="tts_output.mp3"):
    tts = gTTS(text)
    tts.save(filename)
    audio_file = open(filename, "rb")
    audio_bytes = audio_file.read()
    st.audio(audio_bytes, format="audio/mp3")
# -----------------------------
# HOME PAGE - MRI Detection
# -----------------------------
if page == "Home":
    st.header("🧠 Alzheimer's Detection using MRI")
    st.write("Upload an MRI image to analyze for Alzheimer's detection using the trained model.")

    uploaded_file = st.file_uploader("Upload an MRI image", type=["png", "jpg", "jpeg"])
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded MRI", use_column_width=True)

        if st.button("Run Analysis"):
            try:
                # Preprocess and predict
                pred_class, pred_prob = predict(model, image, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
                st.success(f"Predicted Class: {pred_class}, Probability: {pred_prob:.2f}")

                # Grad-CAM visualization
                gradcam_img = generate_gradcam_single(model, image, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
                st.image(gradcam_img, caption="Grad-CAM Heatmap", use_column_width=True)
            except Exception as e:
                st.error(f"Error during analysis: {e}")

# -----------------------------
# REACTION TIME TEST
# -----------------------------
elif page == "Reaction Time Test":
    st.header("⚡ Reaction Time Test")
    st.markdown("Press **Start Test**. After a random delay, the box will turn **green**. Click **Click Now!** as fast as possible.")

    if "reaction_test" not in st.session_state:
        st.session_state.reaction_test = {
            "started": False,
            "reaction_time": None,
            "start_time": None,
            "show_green": False
        }

    state = st.session_state.reaction_test
    box = st.empty()

    if not state["started"]:
        if st.button("Start Test"):
            state["started"] = True
            delay = random.uniform(2, 5)
            st.info("⏳ Wait for it... don't click yet!")
            time.sleep(delay)
            state["show_green"] = True
            state["start_time"] = time.time()
            box.markdown('<div style="background-color:#00FF00; height:100px; border-radius:8px;"></div>', unsafe_allow_html=True)

    if state["started"] and state["show_green"]:
        if st.button("Click Now!"):
            reaction_time = time.time() - state["start_time"]
            state["reaction_time"] = reaction_time
            st.success(f"✅ Your reaction time: {reaction_time:.3f} seconds")
            state["started"] = False
            state["show_green"] = False
            box.empty()

# -----------------------------
# SPEECH MEMORY TEST
# -----------------------------
elif page == "Speech Memory Test":
    st.header("🧠 Speech Memory Recall Test")

    if "memory_test" not in st.session_state:
        st.session_state.memory_test = {
            "word_list": [],
            "test_started": False
        }

    state = st.session_state.memory_test
    recognizer = sr.Recognizer()

    if not state["test_started"]:
        if st.button("Start Memory Test"):
            words = random.sample(
                ["apple", "dog", "car", "house", "river", "chair", "book", "flower", "phone", "tree"],
                5
            )
            state["word_list"] = words
            state["test_started"] = True

            st.write("🔤 Remember these words:")
            st.write(", ".join(words))

            play_tts("Please remember these words: " + ", ".join(words))

            time.sleep(5)
            st.info("Now try to recall the words by speaking them.")

    if state["test_started"]:
        if st.button("Record Response"):
            with sr.Microphone() as source:
                st.write("🎙️ Speak now (5 seconds)...")
                try:
                    audio_data = recognizer.listen(source, timeout=5, phrase_time_limit=5)
                    st.success("✅ Recording finished.")
                    text = recognizer.recognize_google(audio_data).lower()
                    st.write("🗣️ You said:", text)

                    recalled = text.split()
                    correct = sum(1 for w in state["word_list"] if w in recalled)
                    total = len(state["word_list"])
                    score = (correct / total) * 100
                    st.success(f"✅ Recall Score: {correct}/{total} words ({score:.1f}%)")

                except sr.UnknownValueError:
                    st.error("❌ Could not understand your speech.")
                except sr.RequestError:
                    st.error("⚠️ Google API unavailable.")

            state["test_started"] = False

# -----------------------------
# SPEECH REPETITION TEST (with fuzzy matching)
# -----------------------------
elif page == "Speech Repetition Test":
    st.header("🗣️ Speech Repetition Test")

    phrase = "The quick brown fox jumps over the lazy dog."
    recognizer = sr.Recognizer()

    st.info("Listen to the phrase carefully, then repeat it aloud.")
    play_tts(phrase)

    if st.button("Start Recording"):
        with sr.Microphone() as source:
            st.write("🎙️ Speak now (5 seconds)...")
            try:
                audio_data = recognizer.listen(source, timeout=5, phrase_time_limit=5)
                st.success("✅ Recording finished.")
                text = recognizer.recognize_google(audio_data)
                st.write("🗣️ You said:", text)

                # ✅ fuzzy similarity check
                similarity = difflib.SequenceMatcher(None, phrase.lower(), text.lower()).ratio()
                st.write(f"🔎 Similarity Score: {similarity:.2f}")

                if similarity > 0.8:
                    st.success("✅ Excellent! You repeated the phrase correctly.")
                else:
                    st.warning("⚠️ That was different. Try again.")

            except sr.UnknownValueError:
                st.error("❌ Could not understand your speech.")
            except sr.RequestError:
                st.error("⚠️ Google API unavailable.")
