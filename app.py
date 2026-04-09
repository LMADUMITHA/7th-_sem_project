


# import streamlit as st
# import torch
# from inference import predict
# from gradcam import generate_gradcam_single
# from model import create_model
# import os
# from PIL import Image
# import time
# import random
# from gtts import gTTS
# import speech_recognition as sr
# import difflib

# # -----------------------------
# # Page configuration
# # -----------------------------
# st.set_page_config(
#     page_title="Alzheimer's Detection",
#     page_icon="🧠",
#     layout="wide",
#     initial_sidebar_state="expanded"
# )

# # -----------------------------
# # Custom CSS
# # -----------------------------
# st.markdown("""
#     <style>
#         .main { background-color: #f5f7fa; }
#         .stButton>button {
#             background-color: #852153;
#             color: white;
#             border-radius: 8px;
#             height: 3em;
#             width: 100%;
#             font-weight: bold;
#         }
#         .card {
#             background-color: white;
#             padding: 20px;
#             border-radius: 15px;
#             box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
#             margin-bottom: 20px;
#             text-align: center;
#         }
#         .header {
#             font-size: 36px;
#             font-weight: bold;
#             color: #852153;
#             text-align: center;
#             margin-bottom: 10px;
#         }
#     </style>
# """, unsafe_allow_html=True)

# # -----------------------------
# # Sidebar Navigation
# # -----------------------------
# st.sidebar.header("Navigation")
# page = st.sidebar.radio(
#     "Go to",
#     ["Home", "MRI Analysis", "Reaction Time Test", "Speech Memory Test", "Speech Repetition Test"]
# )

# # -----------------------------
# # Load Model
# # -----------------------------
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = create_model(num_classes=4)
# model_path = os.path.join("models", "alzheimer_model.pth")
# if os.path.exists(model_path):
#     model.load_state_dict(torch.load(model_path, map_location=device))
# model = model.to(device)
# model.eval()

# # -----------------------------
# # Helper: Play TTS
# # -----------------------------
# def play_tts(text, filename="tts_output.mp3"):
#     tts = gTTS(text)
#     tts.save(filename)
#     audio_file = open(filename, "rb")
#     audio_bytes = audio_file.read()
#     st.audio(audio_bytes, format="audio/mp3")

# # -----------------------------
# # HOME PAGE
# # -----------------------------
# # -----------------------------
# # HOME PAGE
# # -----------------------------
# if page == "Home":
#     st.header("🏠 Alzheimer's Detection Home")
#     st.write("Welcome to the Alzheimer's Detection System. Use the sidebar to navigate between different tests.")

#     # If user not set, show input form
#     if "user" not in st.session_state:
#         st.subheader("👤 Enter your details")
#         with st.form("user_form"):
#             username = st.text_input("Username")
#             email = st.text_input("Email")
#             phone = st.text_input("Phone")
#             address = st.text_area("Address")
#             submit = st.form_submit_button("Save Details")

#             if submit:
#                 st.session_state.user = {
#                     "username": username,
#                     "email": email,
#                     "phone": phone,
#                     "address": address
#                 }
#                 st.success("✅ User details saved!")

#     # If user exists, show details
#     if "user" in st.session_state:
#         user = st.session_state.user
#         st.subheader("👤 User Details")
#         st.write(f"**Username:** {user['username']}")
#         st.write(f"**Email:** {user['email']}")
#         st.write(f"**Phone:** {user['phone']}")
#         st.write(f"**Address:** {user['address']}")

# # -----------------------------
# # MRI ANALYSIS PAGE
# # -----------------------------
# elif page == "MRI Analysis":
#     st.header("🧠 MRI Brain Scan Analysis")
#     uploaded_file = st.file_uploader("Upload an MRI image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    
#     if uploaded_file is not None:
#         image = Image.open(uploaded_file).convert("RGB")
#         st.image(image, caption="Uploaded MRI", use_container_width=True)

#         if st.button("Run Analysis"):
#             try:
#                 # Save temporary file for predict() & Grad-CAM
#                 temp_path = "temp_mri_image.png"
#                 image.save(temp_path)

#                 # Prediction
#                 pred_class, pred_prob = predict(model, temp_path, device)
#                 st.success(f"Predicted Class: {pred_class}, Probability: {pred_prob:.2f}")

#                 # Grad-CAM
#                 gradcam_img = generate_gradcam_single(model, temp_path, device)
#                 st.image(gradcam_img, caption="Grad-CAM Heatmap", use_container_width=True)
#             except Exception as e:
#                 st.error(f"Error during analysis: {e}")

# # -----------------------------
# # REACTION TIME TEST
# # -----------------------------
# elif page == "Reaction Time Test":
#     st.header("⚡ Reaction Time Test")
#     st.markdown("Press **Start Test**. After a random delay, the box will turn **green**. Click **Click Now!** as fast as possible.")

#     if "reaction_test" not in st.session_state:
#         st.session_state.reaction_test = {"started": False, "reaction_time": None, "start_time": None, "show_green": False}

#     state = st.session_state.reaction_test
#     box = st.empty()

#     if not state["started"]:
#         if st.button("Start Test"):
#             state["started"] = True
#             delay = random.uniform(2, 5)
#             st.info("⏳ Wait for it... don't click yet!")
#             time.sleep(delay)
#             state["show_green"] = True
#             state["start_time"] = time.time()
#             box.markdown('<div style="background-color:#00FF00; height:100px; border-radius:8px;"></div>', unsafe_allow_html=True)

#     if state["started"] and state["show_green"]:
#         if st.button("Click Now!"):
#             reaction_time = time.time() - state["start_time"]
#             state["reaction_time"] = reaction_time
#             st.success(f"✅ Your reaction time: {reaction_time:.3f} seconds")
#             state["started"] = False
#             state["show_green"] = False
#             box.empty()

# # -----------------------------
# # SPEECH MEMORY TEST
# # -----------------------------
# elif page == "Speech Memory Test":
#     st.header("🧠 Speech Memory Recall Test")

#     if "memory_test" not in st.session_state:
#         st.session_state.memory_test = {"word_list": [], "test_started": False}

#     state = st.session_state.memory_test
#     recognizer = sr.Recognizer()

#     if not state["test_started"]:
#         if st.button("Start Memory Test"):
#             words = random.sample(
#                 ["apple", "dog", "car", "house", "river", "chair", "book", "flower", "phone", "tree"],
#                 5
#             )
#             state["word_list"] = words
#             state["test_started"] = True

#             st.write("🔤 Remember these words:")
#             st.write(", ".join(words))

#             play_tts("Please remember these words: " + ", ".join(words))

#             time.sleep(5)
#             st.info("Now try to recall the words by speaking them.")

#     if state["test_started"]:
#         if st.button("Record Response"):
#             with sr.Microphone() as source:
#                 st.write("🎙️ Speak now (5 seconds)...")
#                 try:
#                     audio_data = recognizer.listen(source, timeout=5, phrase_time_limit=5)
#                     st.success("✅ Recording finished.")
#                     text = recognizer.recognize_google(audio_data).lower()
#                     st.write("🗣️ You said:", text)

#                     recalled = text.split()
#                     correct = sum(1 for w in state["word_list"] if w in recalled)
#                     total = len(state["word_list"])
#                     score = (correct / total) * 100
#                     st.success(f"✅ Recall Score: {correct}/{total} words ({score:.1f}%)")
#                 except sr.UnknownValueError:
#                     st.error("❌ Could not understand your speech.")
#                 except sr.RequestError:
#                     st.error("⚠️ Google API unavailable.")

#             state["test_started"] = False

# # -----------------------------
# # SPEECH REPETITION TEST
# # -----------------------------
# elif page == "Speech Repetition Test":
#     st.header("🗣️ Speech Repetition Test")

#     phrase = "The quick brown fox jumps over the lazy dog."
#     recognizer = sr.Recognizer()

#     st.info("Listen to the phrase carefully, then repeat it aloud.")
#     play_tts(phrase)

#     if st.button("Start Recording"):
#         with sr.Microphone() as source:
#             st.write("🎙️ Speak now (5 seconds)...")
#             try:
#                 audio_data = recognizer.listen(source, timeout=5, phrase_time_limit=5)
#                 st.success("✅ Recording finished.")
#                 text = recognizer.recognize_google(audio_data)
#                 st.write("🗣️ You said:", text)

#                 similarity = difflib.SequenceMatcher(None, phrase.lower(), text.lower()).ratio()
#                 st.write(f"🔎 Similarity Score: {similarity:.2f}")

#                 if similarity > 0.8:
#                     st.success("✅ Excellent! You repeated the phrase correctly.")
#                 else:
#                     st.warning("⚠️ That was different. Try again.")

#             except sr.UnknownValueError:
#                 st.error("❌ Could not understand your speech.")
#             except sr.RequestError:
#                 st.error("⚠️ Google API unavailable.")





import streamlit as st
import torch
from inference import predict
from gradcam import generate_gradcam_single
from model import create_model
import os
from PIL import Image
import time
import random
from gtts import gTTS
import speech_recognition as sr
import difflib
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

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
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# Sidebar Navigation
# -----------------------------
st.sidebar.header("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Home", "MRI Analysis", "Reaction Time Test", "Speech Memory Test", "Speech Repetition Test"]
)

# -----------------------------
# Load Model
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
# Helper: Generate PDF Report
# -----------------------------
def generate_pdf():
    user = st.session_state.get("user", {})
    pdf_path = "patient_report.pdf"
    c = canvas.Canvas(pdf_path, pagesize=letter)
    width, height = letter

    c.setFont("Helvetica-Bold", 16)
    c.drawString(200, height - 50, "Alzheimer's Detection Report")

    c.setFont("Helvetica", 12)
    c.drawString(50, height - 100, f"Name: {user.get('username', 'N/A')}")
    c.drawString(50, height - 120, f"Email: {user.get('email', 'N/A')}")
    c.drawString(50, height - 140, f"Phone: {user.get('phone', 'N/A')}")
    c.drawString(50, height - 160, f"Address: {user.get('address', 'N/A')}")

    # MRI Results
    c.drawString(50, height - 200, "MRI Analysis:")
    pred = st.session_state.get("prediction", "Not Available")
    prob = st.session_state.get("confidence", "N/A")
    c.drawString(70, height - 220, f"Predicted Class: {pred}")
    c.drawString(70, height - 240, f"Confidence: {prob}")

    # Reaction Time
    rt = st.session_state.get("reaction_time", "N/A")
    c.drawString(50, height - 280, f"Reaction Time Test: {rt} seconds")

    # Speech Memory
    recall_score = st.session_state.get("memory_score", "N/A")
    c.drawString(50, height - 300, f"Speech Memory Recall Score: {recall_score}")

    # Speech Repetition
    repetition_score = st.session_state.get("repetition_score", "N/A")
    c.drawString(50, height - 320, f"Speech Repetition Similarity: {repetition_score}")

    c.save()
    return pdf_path

# -----------------------------
# HOME PAGE
# -----------------------------
if page == "Home":
    st.header("🏠 Alzheimer's Detection Home")
    st.write("Welcome to the Alzheimer's Detection System. Use the sidebar to navigate between different tests.")

    # If user not set, show input form
    if "user" not in st.session_state:
        st.subheader("👤 Enter your details")
        with st.form("user_form"):
            username = st.text_input("Username")
            email = st.text_input("Email")
            phone = st.text_input("Phone")
            address = st.text_area("Address")
            submit = st.form_submit_button("Save Details")

            if submit:
                st.session_state.user = {
                    "username": username,
                    "email": email,
                    "phone": phone,
                    "address": address
                }
                st.success("✅ User details saved!")

    # If user exists, show details
    if "user" in st.session_state:
        user = st.session_state.user
        st.subheader("👤 User Details")
        st.write(f"**Username:** {user['username']}")
        st.write(f"**Email:** {user['email']}")
        st.write(f"**Phone:** {user['phone']}")
        st.write(f"**Address:** {user['address']}")

        if st.button("📄 Download Patient Report (PDF)"):
            pdf_file = generate_pdf()
            with open(pdf_file, "rb") as f:
                st.download_button("⬇️ Download Report", f, file_name="patient_report.pdf")

# -----------------------------
# MRI ANALYSIS PAGE
# -----------------------------
elif page == "MRI Analysis":
    st.header("🧠 MRI Brain Scan Analysis")
    uploaded_file = st.file_uploader("Upload an MRI image (PNG/JPG)", type=["png", "jpg", "jpeg"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded MRI", use_container_width=True)

        if st.button("Run Analysis"):
            try:
                # Save temporary file for predict() & Grad-CAM
                temp_path = "temp_mri_image.png"
                image.save(temp_path)

                # Prediction
                pred_class, pred_prob = predict(model, temp_path, device)
                st.success(f"Predicted Class: {pred_class}, Probability: {pred_prob:.2f}")

                # Save results to session state
                st.session_state["prediction"] = pred_class
                st.session_state["confidence"] = f"{pred_prob:.2f}%"

                # Grad-CAM
                gradcam_img = generate_gradcam_single(model, temp_path, device)
                st.image(gradcam_img, caption="Grad-CAM Heatmap", use_container_width=True)
            except Exception as e:
                st.error(f"Error during analysis: {e}")

# -----------------------------
# REACTION TIME TEST
# -----------------------------
elif page == "Reaction Time Test":
    st.header("⚡ Reaction Time Test")
    st.markdown("Press **Start Test**. After a random delay, the box will turn **green**. Click **Click Now!** as fast as possible.")

    if "reaction_test" not in st.session_state:
        st.session_state.reaction_test = {"started": False, "reaction_time": None, "start_time": None, "show_green": False}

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
            st.session_state["reaction_time"] = round(reaction_time, 3)
            state["started"] = False
            state["show_green"] = False
            box.empty()

# -----------------------------
# SPEECH MEMORY TEST
# -----------------------------
elif page == "Speech Memory Test":
    st.header("🧠 Speech Memory Recall Test")

    if "memory_test" not in st.session_state:
        st.session_state.memory_test = {"word_list": [], "test_started": False}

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

                    st.session_state["memory_score"] = f"{score:.1f}%"
                except sr.UnknownValueError:
                    st.error("❌ Could not understand your speech.")
                except sr.RequestError:
                    st.error("⚠️ Google API unavailable.")

            state["test_started"] = False

# -----------------------------
# SPEECH REPETITION TEST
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

                similarity = difflib.SequenceMatcher(None, phrase.lower(), text.lower()).ratio()
                st.write(f"🔎 Similarity Score: {similarity:.2f}")

                st.session_state["repetition_score"] = f"{similarity:.2f}"

                if similarity > 0.8:
                    st.success("✅ Excellent! You repeated the phrase correctly.")
                else:
                    st.warning("⚠️ That was different. Try again.")

            except sr.UnknownValueError:
                st.error("❌ Could not understand your speech.")
            except sr.RequestError:
                st.error("⚠️ Google API unavailable.")
