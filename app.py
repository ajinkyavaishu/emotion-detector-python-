import streamlit as st
import cv2
import numpy as np
from face_detection.predict_emotion import detect_face_emotion

# --- Streamlit Page Configuration ---
st.set_page_config(
    page_title="Multimodal Emotion Detection",
    page_icon="🎭",
    layout="centered"
)

# --- CSS for Aesthetics ---
st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 3rem;
        font-weight: bold;
        background: -webkit-linear-gradient(#ff00cc, #333399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-title {
        text-align: center;
        font-size: 1.5rem;
        color: #aaaaaa;
        margin-bottom: 2rem;
    }
    .emotion-box {
        text-align: center;
        padding: 20px;
        border-radius: 10px;
        background-color: #222222;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        margin: 20px 0;
    }
    .emotion-text {
        font-size: 2.5rem;
        font-weight: bold;
        color: #00ffcc;
    }
</style>
""", unsafe_allow_html=True)

# --- Application Header ---
st.markdown('<div class="main-title">Multimodal Emotion Detection System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Detecting emotions from Face, Voice, and Text</div>', unsafe_allow_html=True)

# --- Sidebar / Tabs ---
st.sidebar.title("Navigation")
app_mode = st.sidebar.radio("Select Module:", ["Dashboard (Combine All)", "Face Detection", "Text Detection", "Voice Detection"])

# --- Helper logic for camera ---
if 'camera_active' not in st.session_state:
    st.session_state['camera_active'] = False

# --- Main App Logic ---

if app_mode == "Face Detection":
    st.header("📸 Real-time Face Emotion Detection")
    st.write("Toggle the checkbox to open your webcam and detect emotions.")
    
    # Use a checkbox instead of buttons for a much cleaner Streamlit camera toggle
    camera_active = st.checkbox("Turn Camera On", key="face_cam_toggle")
    
    # Placeholder for video stream
    frame_placeholder = st.empty()
    emotion_placeholder = st.empty()

    if camera_active:
        cap = cv2.VideoCapture(0)
        
        while camera_active:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to grab webcam feed. Please check your camera.")
                break
                
            # Process frame
            # Convert BGR to RGB for Streamlit
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            annotated_frame, emotion = detect_face_emotion(frame_rgb)
            
            # Display frame
            frame_placeholder.image(annotated_frame, channels="RGB", use_container_width=True)
            
            # Display emotion
            emotion_placeholder.markdown(f'''
            <div class="emotion-box">
                Current Emotion:<br>
                <span class="emotion-text">{emotion.upper()}</span>
            </div>
            ''', unsafe_allow_html=True)
            
        cap.release()
    else:
        st.info("Camera is currently stopped. Check the box to start detecting.")

elif app_mode == "Text Detection":
    st.header("✍️ Text Emotion Detection")
    st.write("Enter some text below to analyze its emotional content using our NLP model.")
    
    from text_detection.predict_emotion import predict_text_emotion
    
    user_text = st.text_area("Enter some text here:", "I feel amazing today!")
    if st.button("Analyze Text"):
        if user_text.strip():
            with st.spinner("Analyzing text..."):
                emotion = predict_text_emotion(user_text)
                
            if "Model not found" in emotion:
                st.warning(emotion)
            else:
                st.markdown(f'''
                <div class="emotion-box">
                    Detected Emotion:<br>
                    <span class="emotion-text">{emotion.upper()}</span>
                </div>
                ''', unsafe_allow_html=True)
        else:
            st.warning("Please enter some text to analyze.")

elif app_mode == "Voice Detection":
    st.header("🎤 Voice Emotion Detection")
    st.write("Record your voice for 5 seconds or upload a `.wav` file to analyze speech emotion.")
    
    from voice_detection.predict_emotion import predict_voice_emotion, record_audio
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Record Audio")
        if st.button("🔴 Start Recording (5s)"):
            with st.spinner("Recording... Please speak now."):
                audio_file = record_audio(filename="temp_audio.wav", duration=5)
            st.success("Recording complete!")
            st.audio(audio_file)
            
            with st.spinner("Analyzing audio..."):
                emotion = predict_voice_emotion(audio_file)
                
            if "Model not found" in emotion:
                st.warning(emotion)
            else:
                st.markdown(f'''
                <div class="emotion-box">
                    Detected Emotion:<br>
                    <span class="emotion-text">{emotion.upper()}</span>
                </div>
                ''', unsafe_allow_html=True)
                
    with col2:
        st.subheader("Upload Audio")
        uploaded_file = st.file_uploader("Choose a WAV file", type=['wav'])
        if uploaded_file is not None:
            st.audio(uploaded_file)
            if st.button("Analyze Uploaded Audio"):
                # Save uploaded file temporarily
                with open("temp_uploaded.wav", "wb") as f:
                    f.write(uploaded_file.getbuffer())
                    
                with st.spinner("Analyzing..."):
                    emotion = predict_voice_emotion("temp_uploaded.wav")
                    
                if "Model not found" in emotion:
                    st.warning(emotion)
                else:
                    st.markdown(f'''
                    <div class="emotion-box">
                        Detected Emotion:<br>
                        <span class="emotion-text">{emotion.upper()}</span>
                    </div>
                    ''', unsafe_allow_html=True)

elif app_mode == "Dashboard (Combine All)":
    st.header("📊 Multimodal Emotion Fusion")
    st.write("Provide inputs for Face, Voice, and Text to get a combined final emotion prediction.")
    
    from text_detection.predict_emotion import predict_text_emotion
    from voice_detection.predict_emotion import predict_voice_emotion
    from face_detection.predict_emotion import detect_face_emotion
    from collections import Counter
    from PIL import Image
    
    # 1. Text Input
    st.subheader("1. Text Input")
    user_text = st.text_area("Enter your thoughts:", key="multi_text")
    
    # 2. Face Input
    st.subheader("2. Face Input")
    use_camera = st.checkbox("Turn Camera On")
    face_img = None
    if use_camera:
        face_img = st.camera_input("Take a picture to capture your facial expression")
    else:
        st.info("Camera is off. Check the box above to turn it on.")
    
    # 3. Voice Input
    st.subheader("3. Voice Input")
    voice_file = st.file_uploader("Upload a voice recording (.wav)", type=['wav'], key="multi_voice")
    
    if st.button("Predict Combined Emotion", type="primary"):
        with st.spinner("Running multimodal analysis..."):
            emotions = []
            results = {}
            
            # --- Analyze Text ---
            if user_text.strip():
                text_em = predict_text_emotion(user_text)
                if "Error" not in text_em and "not found" not in text_em:
                    emotions.append(text_em.lower())
                    results['Text'] = text_em.upper()
                else:
                    results['Text'] = "Model Not Trained"
            else:
                results['Text'] = "No Input provided"
                
            # --- Analyze Face ---
            if face_img is not None:
                # Convert uploaded image to OpenCV format
                image = Image.open(face_img)
                img_array = np.array(image)
                # Convert RGB to BGR for OpenCV processing inside detect_face_emotion if needed
                # Actually detect_face_emotion expects RGB anyway in our logic above
                _, face_em = detect_face_emotion(img_array)
                if face_em:
                    emotions.append(face_em.lower())
                    results['Face'] = face_em.upper()
                else:
                    results['Face'] = "Neutral"
            else:
                results['Face'] = "No Image provided"
                
            # --- Analyze Voice ---
            if voice_file is not None:
                with open("temp_multi.wav", "wb") as f:
                    f.write(voice_file.getbuffer())
                voice_em = predict_voice_emotion("temp_multi.wav")
                if "Error" not in voice_em and "not found" not in voice_em:
                    emotions.append(voice_em.lower())
                    results['Voice'] = voice_em.upper()
                else:
                    results['Voice'] = "Model Not Trained"
            else:
                results['Voice'] = "No Audio provided"
                
            # --- Fusion Logic (Majority Vote) ---
            st.divider()
            st.subheader("Individual Results")
            col1, col2, col3 = st.columns(3)
            col1.metric("Face Emotion", results['Face'])
            col2.metric("Text Emotion", results['Text'])
            col3.metric("Voice Emotion", results['Voice'])
            
            st.subheader("Final Decision")
            if len(emotions) > 0:
                # Get the most common emotion
                counts = Counter(emotions)
                most_common = counts.most_common(1)[0][0]
                st.markdown(f'''
                <div class="emotion-box" style="background-color: #331133;">
                    Overall Predicted Emotion:<br>
                    <span style="font-size: 3.5rem; font-weight: bold; color: #ff00cc;">{most_common.upper()}</span>
                </div>
                ''', unsafe_allow_html=True)
            else:
                st.warning("Could not determine an overall emotion. Please provide valid inputs and ensure models are trained.")
