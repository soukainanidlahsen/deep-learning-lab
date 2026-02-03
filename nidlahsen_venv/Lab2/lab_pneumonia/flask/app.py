from flask import Flask, render_template_string, request, jsonify, send_file
from PIL import Image, ImageOps
import numpy as np
import io
import os
import base64
from tf_keras.models import load_model

app = Flask(__name__)

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "streamlit", "model", "pneumonia_classifier.h5")
LABELS_PATH = os.path.join(BASE_DIR, "..", "streamlit", "model", "labels.txt")
NORMAL_IMG_PATH = os.path.join(BASE_DIR, "static", "normal.png")
PNEUMONIA_IMG_PATH = os.path.join(BASE_DIR, "static", "pneumonia.jpg")

# Load model and labels
print("Loading model...")
model = load_model(MODEL_PATH)
print("Model loaded successfully!")

with open(LABELS_PATH, 'r') as f:
    class_names = [line.strip().split(' ')[1] for line in f.readlines() if line.strip()]
print(f"Labels loaded: {class_names}")

def classify_image(image):
    """Classify an image and return class name and confidence score"""
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)
    image_array = np.asarray(image)
    normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
    
    data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
    data[0] = normalized_image_array
    
    prediction = model.predict(data)
    print(f"Prediction: {prediction}")
    
    index = np.argmax(prediction)
    class_name = class_names[index]
    confidence_score = float(prediction[0][index])
    
    return class_name, confidence_score

# CSS and HTML templates
BASE_STYLE = """
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body {
        font-family: 'Poppins', sans-serif;
        background: linear-gradient(135deg, #0a1628 0%, #1a2d4a 100%);
        min-height: 100vh;
        color: white;
        padding: 20px;
    }
    .container {
        max-width: 900px;
        margin: 0 auto;
    }
    .header {
        text-align: center;
        margin-bottom: 30px;
    }
    .lung-icon { font-size: 4rem; }
    .title {
        background: linear-gradient(90deg, #00d4ff, #00a8cc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 700;
    }
    .subtitle { color: #6eb5ff; margin-top: 10px; }
    .card {
        background: rgba(13, 31, 60, 0.9);
        border: 1px solid rgba(0, 212, 255, 0.3);
        border-radius: 20px;
        padding: 30px;
        margin-bottom: 20px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }
    .form-container {
        border: 2px dashed rgba(0, 212, 255, 0.4);
        border-radius: 15px;
        padding: 40px;
        text-align: center;
    }
    input[type="file"] {
        display: block;
        width: 100%;
        padding: 15px;
        margin-bottom: 20px;
        background: rgba(255,255,255,0.1);
        border: none;
        border-radius: 10px;
        color: white;
    }
    .btn {
        background: linear-gradient(135deg, #00a8cc, #00d4ff);
        color: #0a1628;
        border: none;
        padding: 15px 40px;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 30px;
        cursor: pointer;
        transition: all 0.3s;
        text-decoration: none;
        display: inline-block;
    }
    .btn:hover {
        box-shadow: 0 5px 25px rgba(0, 212, 255, 0.5);
        transform: translateY(-2px);
    }
    .btn-reset {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
    }
    .btn-stop {
        background: rgba(26, 45, 74, 0.8);
        color: #00d4ff;
        border: 1px solid #00d4ff;
    }
    .grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 20px;
    }
    @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
    .card-title {
        color: #00d4ff;
        font-size: 1.2rem;
        font-weight: 600;
        margin-bottom: 15px;
        border-bottom: 2px solid rgba(0, 212, 255, 0.3);
        padding-bottom: 10px;
    }
    .card img { max-width: 100%; border-radius: 10px; }
    .result {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
    }
    .result-normal {
        background: rgba(0, 200, 150, 0.2);
        border: 2px solid #00c896;
    }
    .result-pneumonia {
        background: rgba(255, 100, 100, 0.2);
        border: 2px solid #ff6464;
    }
    .result-icon { font-size: 3rem; margin-bottom: 10px; }
    .result-title { font-size: 2rem; font-weight: 700; }
    .result-normal .result-title { color: #00ffcc; }
    .result-pneumonia .result-title { color: #ff6464; }
    .result-score { color: #a8d4ff; font-size: 1.2rem; margin: 10px 0; }
    .result-message {
        background: rgba(0,0,0,0.2);
        padding: 10px;
        border-radius: 10px;
        color: #cce5ff;
        margin-top: 15px;
    }
    .audio-section {
        background: rgba(0, 168, 204, 0.15);
        border: 1px solid rgba(0, 212, 255, 0.4);
        border-radius: 15px;
        padding: 20px;
        text-align: center;
        margin-bottom: 20px;
    }
    .audio-title { color: #00d4ff; margin-bottom: 15px; font-weight: 600; }
    .note {
        background: rgba(0, 168, 204, 0.15);
        border: 1px solid rgba(0, 212, 255, 0.3);
        border-radius: 10px;
        padding: 15px;
        color: #a8d4ff;
        text-align: center;
        margin-bottom: 20px;
    }
    .status-image {
        max-width: 150px;
        border-radius: 10px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
        margin-top: 20px;
    }
"""

@app.route('/')
def home():
    return render_template_string(f"""
    <!DOCTYPE html>
    <html lang="fr">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Détection de Pneumonie - Flask</title>
        <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap" rel="stylesheet">
        <style>{BASE_STYLE}</style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <div class="lung-icon">🫁</div>
                <h1 class="title">Détection de Pneumonie</h1>
                <p class="subtitle">Analyse par Intelligence Artificielle (Flask)</p>
            </div>
            
            <div class="card">
                <div class="form-container">
                    <form action="/analyze" method="post" enctype="multipart/form-data">
                        <p style="font-size: 3rem; margin-bottom: 20px;">📷</p>
                        <p style="color: #6eb5ff; margin-bottom: 20px;">Sélectionnez une radiographie thoracique</p>
                        <input type="file" name="file" accept="image/*" required>
                        <button type="submit" class="btn">🔍 ANALYSER L'IMAGE</button>
                    </form>
                </div>
            </div>
            
            <p style="text-align: center; color: #6eb5ff;">📌 Formats acceptés: JPEG, PNG</p>
        </div>
    </body>
    </html>
    """)

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return "Aucun fichier uploadé", 400
    
    file = request.files['file']
    if file.filename == '':
        return "Aucun fichier sélectionné", 400
    
    try:
        # Read and process image
        image = Image.open(io.BytesIO(file.read()))
        
        # Encode image for display
        buffered = io.BytesIO()
        image_rgb = image.convert('RGB')
        image_rgb.save(buffered, format="JPEG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode()
        
        # Classify
        class_name, confidence = classify_image(image)
        confidence_percent = round(confidence * 100, 1)
        
        is_normal = class_name.lower() == "normal"
        
        if is_normal:
            result_class = "result-normal"
            icon = "✅"
            message = "Aucun signe de pneumonie détecté"
            status_img = "/static/normal.png"
            audio_msg = f"Résultat Normal. Le patient n'a pas de pneumonie. Score de confiance: {confidence_percent} pourcent."
        else:
            result_class = "result-pneumonia"
            icon = "⚠️"
            message = "Veuillez consulter un médecin rapidement"
            status_img = "/static/pneumonia.jpg"
            audio_msg = f"Attention! Pneumonie détectée. Score de confiance: {confidence_percent} pourcent. Veuillez consulter un médecin."
        
        return render_template_string(f"""
        <!DOCTYPE html>
        <html lang="fr">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Résultat - {class_name}</title>
            <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap" rel="stylesheet">
            <style>{BASE_STYLE}</style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <div class="lung-icon">🫁</div>
                    <h1 class="title">Résultat de l'Analyse</h1>
                </div>
                
                <div class="grid">
                    <div class="card">
                        <div class="card-title">🖼️ Image Analysée</div>
                        <img src="data:image/jpeg;base64,{img_base64}" alt="Radiographie">
                    </div>
                    <div class="card">
                        <div class="card-title">📊 Diagnostic</div>
                        <div class="result {result_class}">
                            <div class="result-icon">{icon}</div>
                            <div class="result-title">{class_name.upper()}</div>
                            <div class="result-score">Confiance: {confidence_percent}%</div>
                            <div class="result-message">{message}</div>
                        </div>
                        <div style="text-align: center;">
                            <img src="{status_img}" alt="Statut" class="status-image">
                        </div>
                    </div>
                </div>
                
                <div class="audio-section">
                    <div class="audio-title">🔊 Résultat Audio</div>
                    <button class="btn" onclick="speak()" style="margin: 5px;">▶️ Écouter</button>
                    <button class="btn btn-stop" onclick="window.speechSynthesis.cancel()" style="margin: 5px;">⏹️ Arrêter</button>
                </div>
                
                <div class="note">
                    💡 <strong>Note:</strong> Consultez toujours un professionnel de santé.
                </div>
                
                <div style="text-align: center;">
                    <a href="/" class="btn btn-reset">🔄 NOUVEAU TEST</a>
                </div>
            </div>
            
            <script>
                function speak() {{
                    window.speechSynthesis.cancel();
                    const msg = new SpeechSynthesisUtterance("{audio_msg}");
                    msg.lang = 'fr-FR';
                    msg.rate = 0.9;
                    msg.pitch = 0.8;
                    
                    const voices = window.speechSynthesis.getVoices();
                    const maleVoice = voices.find(v => 
                        v.lang.includes('fr') && (v.name.includes('Paul') || v.name.includes('Thomas'))
                    );
                    if (maleVoice) msg.voice = maleVoice;
                    
                    window.speechSynthesis.speak(msg);
                }}
                window.speechSynthesis.getVoices();
            </script>
        </body>
        </html>
        """)
    except Exception as e:
        return f"""
        <html><body style="background:#1a2d4a;color:white;text-align:center;padding:50px;font-family:sans-serif;">
            <h1>❌ Erreur</h1>
            <p>{str(e)}</p>
            <a href="/" style="color:#00d4ff;">← Retour</a>
        </body></html>
        """

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for JSON response"""
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    try:
        image = Image.open(io.BytesIO(file.read()))
        class_name, confidence = classify_image(image)
        confidence_percent = round(confidence * 100, 1)
        
        return jsonify({
            "class_name": class_name,
            "confidence": confidence_percent,
            "status": "success"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/health')
def health():
    return jsonify({"status": "healthy", "model_loaded": model is not None})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
