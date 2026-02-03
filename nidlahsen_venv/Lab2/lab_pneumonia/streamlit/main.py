# https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
import streamlit as st
from tf_keras.models import load_model
from PIL import Image
import numpy as np

from util import classify, set_background

# Page configuration
st.set_page_config(
    page_title="Détection de Pneumonie",
    page_icon="🫁",
    layout="centered"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-title {
        text-align: center;
        color: #1E3A5F;
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .subtitle {
        text-align: center;
        color: #5A6C7D;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .result-card {
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .result-normal {
        background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
        color: white;
    }
    .result-pneumonia {
        background: linear-gradient(135deg, #dc3545 0%, #ff6b6b 100%);
        color: white;
    }
    .result-title {
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .result-score {
        font-size: 1.2rem;
        opacity: 0.9;
    }
    .upload-section {
        background: rgba(255,255,255,0.9);
        padding: 2rem;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        margin-bottom: 1.5rem;
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 25px;
        cursor: pointer;
        transition: transform 0.2s, box-shadow 0.2s;
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
    }
    .audio-section {
        background: rgba(255,255,255,0.95);
        padding: 1rem;
        border-radius: 10px;
        margin-top: 1rem;
        text-align: center;
    }
    .icon-large {
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

def create_audio_player(text):
    """Create an audio player with Web Speech API"""
    js_code = f"""
    <div style="text-align: center; padding: 15px; background: linear-gradient(135deg, #667eea22 0%, #764ba222 100%); border-radius: 15px; margin: 10px 0;">
        <p style="margin-bottom: 10px; color: #333; font-weight: 500;">🔊 Lecteur Audio du Diagnostic</p>
        <button onclick="speakResult()" style="
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 12px 30px;
            font-size: 16px;
            font-weight: 600;
            border-radius: 25px;
            cursor: pointer;
            margin: 5px;
            transition: transform 0.2s;
        " onmouseover="this.style.transform='scale(1.05)'" onmouseout="this.style.transform='scale(1)'">
            ▶️ Écouter le Résultat
        </button>
        <button onclick="window.speechSynthesis.cancel()" style="
            background: linear-gradient(135deg, #6c757d 0%, #495057 100%);
            color: white;
            border: none;
            padding: 12px 30px;
            font-size: 16px;
            font-weight: 600;
            border-radius: 25px;
            cursor: pointer;
            margin: 5px;
            transition: transform 0.2s;
        " onmouseover="this.style.transform='scale(1.05)'" onmouseout="this.style.transform='scale(1)'">
            ⏹️ Arrêter
        </button>
    </div>
    <script>
        function speakResult() {{
            window.speechSynthesis.cancel();
            var msg = new SpeechSynthesisUtterance("{text}");
            msg.lang = 'fr-FR';
            msg.rate = 0.9;
            msg.pitch = 0.8;
            
            var voices = window.speechSynthesis.getVoices();
            var maleVoice = voices.find(v => 
                v.lang.includes('fr') && (v.name.toLowerCase().includes('male') || 
                v.name.toLowerCase().includes('homme') || 
                v.name.includes('Paul') || 
                v.name.includes('Thomas') ||
                v.name.includes('Microsoft Paul') ||
                v.name.includes('Microsoft Claude'))
            );
            if (maleVoice) {{
                msg.voice = maleVoice;
            }}
            window.speechSynthesis.speak(msg);
        }}
        
        // Preload voices
        window.speechSynthesis.getVoices();
    </script>
    """
    return js_code

# Initialize session state for file uploader key
if 'uploader_key' not in st.session_state:
    st.session_state.uploader_key = 0

# Set default background
set_background('./bgs/bg5.png')

# Main title
st.markdown('<h1 class="main-title">🫁 Détection de Pneumonie</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Téléchargez une radiographie thoracique pour analyse par IA</p>', unsafe_allow_html=True)

# Divider
st.markdown("---")

# Upload section
st.markdown("### 📤 Télécharger une Image")
file = st.file_uploader('Sélectionnez une radiographie (JPEG, JPG, PNG)', type=['jpeg', 'jpg', 'png'], key=f"uploader_{st.session_state.uploader_key}")

# load classifier
model = load_model('./model/pneumonia_classifier.h5')

# load class names
with open('./model/labels.txt', 'r') as f:
    class_names = [a[:-1].split(' ')[1] for a in f.readlines()]
    f.close()

# display image and results
if file is not None:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### 🖼️ Image Téléchargée")
        image = Image.open(file).convert('RGB')
        st.image(image, use_container_width=True)
    
    with col2:
        st.markdown("### 📊 Résultat de l'Analyse")
        
        # classify image
        class_name, conf_score = classify(image, model, class_names)
        score_percent = int(conf_score * 1000) / 10
        
        # Update background and create result display
        if class_name.lower() == "normal":
            set_background('./bgs/bg5.png')
            st.markdown(f'''
                <div class="result-card result-normal">
                    <div class="icon-large">✅</div>
                    <div class="result-title">NORMAL</div>
                    <div class="result-score">Confiance: {score_percent}%</div>
                    <p style="margin-top: 10px; font-size: 0.95rem;">Aucun signe de pneumonie détecté</p>
                </div>
            ''', unsafe_allow_html=True)
            audio_message = f"Résultat Normal. Le patient n'a pas de pneumonie. Score de confiance: {score_percent} pourcent."
        else:
            set_background('./bgs/bg6.jpg')
            st.markdown(f'''
                <div class="result-card result-pneumonia">
                    <div class="icon-large">⚠️</div>
                    <div class="result-title">PNEUMONIE</div>
                    <div class="result-score">Confiance: {score_percent}%</div>
                    <p style="margin-top: 10px; font-size: 0.95rem;">⚕️ Consultez un médecin rapidement</p>
                </div>
            ''', unsafe_allow_html=True)
            audio_message = f"Attention! Pneumonie détectée. Le patient est malade. Score de confiance: {score_percent} pourcent. Veuillez consulter un médecin."
    
    # Audio Player Section
    st.markdown("---")
    st.markdown("### 🔊 Résultat Audio")
    st.components.v1.html(create_audio_player(audio_message), height=120)
    
    # Additional info
    st.markdown("---")
    st.info("💡 **Note:** Ce système est un outil d'aide au diagnostic. Veuillez toujours consulter un professionnel de santé pour confirmation.")
    
    # Reset button
    st.markdown("---")
    col_reset1, col_reset2, col_reset3 = st.columns([1, 1, 1])
    with col_reset2:
        if st.button("🔄 Nouveau Test", use_container_width=True):
            st.session_state.uploader_key += 1
            st.rerun()

else:
    # Show instructions when no file uploaded
    st.markdown("""
    <div style="text-align: center; padding: 3rem; background: rgba(255,255,255,0.8); border-radius: 15px; margin-top: 2rem;">
        <p style="font-size: 4rem; margin-bottom: 1rem;">📷</p>
        <h3 style="color: #1E3A5F;">En attente d'une image...</h3>
        <p style="color: #5A6C7D;">Téléchargez une radiographie thoracique pour commencer l'analyse</p>
    </div>
    """, unsafe_allow_html=True)
