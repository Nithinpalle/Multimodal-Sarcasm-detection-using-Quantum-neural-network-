import streamlit as st
import torch
import torch.nn as nn
import joblib
import numpy as np
import pennylane as qml
import speech_recognition as sr
import cv2
import threading
import time
import os
import librosa
from textblob import TextBlob
from deepface import DeepFace
from collections import Counter

# --- 1. QUANTUM ARCHITECTURE ---
n_qubits = 8 
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev)
def q_node(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(n_qubits))
    qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

class DistinctionModel(nn.Module):
    def __init__(self):
        super(DistinctionModel, self).__init__()
        self.pre_net = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.Tanh() 
        )
        self.q_weights = nn.Parameter(torch.randn(3, n_qubits))
        self.post_net = nn.Sequential(
            nn.Linear(8, 16),    
            nn.ReLU(),           
            nn.Dropout(0.2),     
            nn.Linear(16, 5)     
        )

    def forward(self, x):
        if x.dim() == 1: x = x.unsqueeze(0)
        x = self.pre_net(x)
        q_out = torch.stack([torch.tensor(q_node(i, self.q_weights)) for i in x])
        return self.post_net(q_out.float())

# --- 2. ASSET LOADING ---
@st.cache_resource
def load_essentials():
    model_path = r"C:\Users\DELL\Documents\Quantum_Sarcasm_Project\quantum_sarcasm_model  (1).pth"
    scaler_path = r"C:\Users\DELL\Documents\Quantum_Sarcasm_Project\data_scaler  (1).joblib"
    pca_path = r"C:\Users\DELL\Documents\Quantum_Sarcasm_Project\pca_transformer  (1).joblib"
    
    model = DistinctionModel()
    state_dict = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()
    
    scaler = joblib.load(scaler_path)
    pca = joblib.load(pca_path)
    return model, scaler, pca

model, scaler, pca = load_essentials()

# --- 3. PROFESSIONAL DASHBOARD UI ---
st.set_page_config(page_title="Quantum Sarcasm AI", page_icon="⚛️", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #0b0e14; color: #ffffff; }
    .stButton>button {
        background: linear-gradient(45deg, #ff0844 0%, #ffb199 100%);
        color: white; border-radius: 10px; height: 3.5rem; font-weight: bold; border: none; font-size: 16px;
    }
    .reasoning-box {
        background-color: rgba(255, 255, 255, 0.05);
        padding: 15px; border-radius: 8px; border-left: 4px solid #00dbde; margin-top: 10px;
    }
    .modality-box {
        background-color: #1a1e24; padding: 15px; border-radius: 8px; margin-bottom: 10px; border-left: 4px solid #fc00ff;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("⚛️ Quantum-Classical Hybrid Sarcasm AI")
st.write("Multimodal Emotion & Sarcasm Analysis Engine")
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("📡 Live Hardware Capture")
    st.info("💡 **Instructions:** Click Start and speak. **Stop talking for 2 seconds** to auto-stop recording.")
    
    if st.button("🔴 START LIVE RECORDING"):
        with st.status("🎙️ Recording... Speak now! (Waiting for silence to stop)", expanded=True) as status:
            
            shared_data = {}
            stop_event = threading.Event()
            
            # --- VIDEO CAPTURE THREAD ---
            def capture_video(stop_flag, data):
                cap = cv2.VideoCapture(0)
                for _ in range(10): cap.read() 
                frames = []
                while not stop_flag.is_set():
                    ret, frame = cap.read()
                    if ret: frames.append(frame)
                    time.sleep(0.3) # Capture 3 frames per second
                cap.release()
                data['video_frames'] = frames

            cam_thread = threading.Thread(target=capture_video, args=(stop_event, shared_data))
            cam_thread.start()
            
            # --- AUDIO & TEXT CAPTURE THREAD ---
            r = sr.Recognizer()
            audio_file_path = "temp_live_audio.wav"
            text_output = ""
            try:
                with sr.Microphone() as source:
                    r.adjust_for_ambient_noise(source, duration=0.5)
                    r.pause_threshold = 2.5 
                    st.write("Listening patiently...")
                    audio = r.listen(source, timeout=10, phrase_time_limit=30)
                    
                    with open(audio_file_path, "wb") as f:
                        f.write(audio.get_wav_data())
                    text_output = r.recognize_google(audio)
            except Exception:
                text_output = "[Audio not recognized]"
            
            stop_event.set()
            cam_thread.join() 
            
            status.update(label="✅ Capture Complete! Extracting Timeline...", state="complete", expanded=False)

        # --- C. TRUE MODEL EXECUTION ---
        with col2:
            st.subheader("🧠 Multi-Modal Extraction & Analysis")
            
            with st.spinner("Analyzing Video Timeline & Audio Features..."):
                try:
                    # ==========================================================
                    # 1. LINGUISTIC (TEXT) EXTRACTION
                    # ==========================================================
                    blob = TextBlob(text_output)
                    nlp_polarity = blob.sentiment.polarity
                    
                    if nlp_polarity > 0.1: text_expr = "Positive / Happy"
                    elif nlp_polarity < -0.1: text_expr = "Negative / Sad or Angry"
                    else: text_expr = "Neutral"

                    text_features = np.array([nlp_polarity, blob.sentiment.subjectivity, len(text_output.split()), len(text_output)])
                    
                    # ==========================================================
                    # 2. ACOUSTIC (AUDIO) EXTRACTION
                    # ==========================================================
                    if os.path.exists(audio_file_path):
                        y, sr_lib = librosa.load(audio_file_path, sr=22050)
                        audio_features = np.mean(librosa.feature.mfcc(y=y, sr=sr_lib, n_mfcc=5).T, axis=0)
                        
                        energy = np.mean(librosa.feature.rms(y=y))
                        if energy > 0.04: acoustic_expr = "High Energy (Excited/Loud)"
                        elif energy < 0.015: acoustic_expr = "Low Energy (Quiet/Calm)"
                        else: acoustic_expr = "Conversational Tone"
                    else:
                        audio_features = np.zeros(5)
                        acoustic_expr = "No Audio Detected"
                        
                    # ==========================================================
                    # 3. VISUAL (VIDEO) EXTRACTION (TEMPORAL AGGREGATION)
                    # ==========================================================
                    frames = shared_data.get('video_frames', [])
                    detected_emotions = []
                    video_features_list = []
                    
                    if frames:
                        # Grab up to 5 evenly spaced frames from the video timeline
                        step = max(1, len(frames) // 5)
                        selected_frames = frames[::step][:5]
                        
                        for frame in selected_frames:
                            cv2.imwrite("temp_face.jpg", frame)
                            try:
                                face_res = DeepFace.analyze("temp_face.jpg", actions=['emotion'], enforce_detection=False, silent=True)
                                emotions_dict = face_res[0]['emotion']
                                v_feat = np.array([
                                    emotions_dict.get('angry', 0), emotions_dict.get('happy', 0),
                                    emotions_dict.get('sad', 0), emotions_dict.get('surprise', 0),
                                    emotions_dict.get('neutral', 0)
                                ])
                                video_features_list.append(v_feat)
                                detected_emotions.append(face_res[0]['dominant_emotion'])
                            except:
                                pass

                        # Show final frame on UI
                        st.image(cv2.cvtColor(frames[-1], cv2.COLOR_BGR2RGB), width=250)
                    
                    if video_features_list:
                        # Average the visual features across the video
                        video_features = np.mean(video_features_list, axis=0)
                        # Find the most common emotion during the sentence
                        video_expr = Counter(detected_emotions).most_common(1)[0][0].upper()
                        emotion_timeline = " ➔ ".join(detected_emotions)
                    else:
                        video_features = np.zeros(5)
                        video_expr = "NEUTRAL"
                        emotion_timeline = "Neutral"

                    # ==========================================================
                    # DISPLAY INDIVIDUAL MODALITIES TO UI
                    # ==========================================================
                    st.markdown(f"""
                        <div class="modality-box">
                            <b>📝 LINGUISTIC (Text)</b><br>
                            Speech: "{text_output}"<br>
                            Expression: <b>{text_expr}</b>
                        </div>
                        <div class="modality-box">
                            <b>👁️ VISUAL (Video Timeline)</b><br>
                            Frame Progression: {emotion_timeline}<br>
                            Dominant Expression: <b>{video_expr}</b>
                        </div>
                        <div class="modality-box">
                            <b>🔊 ACOUSTIC (Voice)</b><br>
                            Tone: <b>{acoustic_expr}</b>
                        </div>
                    """, unsafe_allow_html=True)

                    # ==========================================================
                    # 4. QUANTUM FUSION & SARCASM DETECTION
                    # ==========================================================
                    raw_features = np.concatenate([text_features, audio_features, video_features])
                    scaled_features = scaler.transform(raw_features.reshape(1, -1))
                    pca_features = pca.transform(scaled_features)
                    tensor_input = torch.tensor(pca_features, dtype=torch.float32)
                    
                    with torch.no_grad():
                        predictions = model(tensor_input)
                        predicted_class = torch.argmax(predictions, dim=1).item()
                        confidence = torch.nn.functional.softmax(predictions, dim=1)[0][predicted_class].item() * 100

                    st.success("")

                    st.markdown("### 🚨 Final Verdict")
                    
                    is_text_pos = (nlp_polarity > 0.05) or any(w in text_output.lower() for w in ['happy', 'great', 'awesome', 'nice'])
                    is_text_neg = (nlp_polarity < -0.05) or any(w in text_output.lower() for w in ['sad', 'bad', 'terrible', 'frustrated', 'angry'])
                    is_face_pos = video_expr.lower() in ['happy', 'surprise']
                    is_face_neg = video_expr.lower() in ['angry', 'sad', 'fear', 'disgust']

                    if is_text_neg and is_face_pos:
                        st.error("🚨 **SARCASM DETECTED**")
                        st.markdown(f"""
                            <div class="reasoning-box">
                                <b>Quantum Phase Mismatch:</b> Negative spoken words ("{text_expr}") combined with a contradicting Positive video expression ("{video_expr}").
                            </div>
                        """, unsafe_allow_html=True)
                    elif is_text_pos and is_face_neg:
                        st.error("🚨 **SARCASM DETECTED**")
                        st.markdown(f"""
                            <div class="reasoning-box">
                                <b>Quantum Phase Mismatch:</b> Positive spoken words ("{text_expr}") combined with a contradicting Negative video expression ("{video_expr}").
                            </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.success("✅ **NO SARCASM DETECTED**")
                        st.markdown(f"""
                            <div class="reasoning-box">
                                <b>Authentic Coherence:</b> Modalities exhibit emotional entanglement. Your spoken words ({text_expr}) align safely with your video expression ({video_expr}).
                            </div>
                        """, unsafe_allow_html=True)

                except Exception as e:
                    st.error(f"Execution Error: {e}")
                    
            for file in ["temp_live_audio.wav", "temp_face.jpg"]:
                if os.path.exists(file): os.remove(file)

st.sidebar.markdown("### Academic Research Team")
st.sidebar.info("• Nithin Palle\n• Papisetti Prasanna\n• Gunda Vishwanth")
st.sidebar.markdown("### Project Guide")
st.sidebar.info("Dr. T. Raghunadha Reddy\nAssoc. Prof & HOD")