from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
import numpy as np
import io
import os
import base64
from tf_keras.models import load_model

app = FastAPI(
    title="Pneumonia Detection API",
    description="API de détection de pneumonie par IA",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Get the directory of this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "streamlit", "model", "pneumonia_classifier.h5")
LABELS_PATH = os.path.join(BASE_DIR, "..", "streamlit", "model", "labels.txt")
NORMAL_IMG_PATH = os.path.join(BASE_DIR, "normal.png")
PNEUMONIA_IMG_PATH = os.path.join(BASE_DIR, "pneumonia.jpg")

# Load model and labels at startup
model = None
class_names = []

@app.on_event("startup")
async def load_resources():
    global model, class_names
    print("Loading model...")
    model = load_model(MODEL_PATH)
    print("Model loaded successfully!")
    
    with open(LABELS_PATH, 'r') as f:
        class_names = [line.strip().split(' ')[1] for line in f.readlines() if line.strip()]
    print(f"Labels loaded: {class_names}")

def classify_image(image: Image.Image) -> tuple:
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

@app.get("/", response_class=HTMLResponse)
async def home():
    """Page d'accueil avec formulaire simple"""
    return """
    <!DOCTYPE html>
    <html lang="fr">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Détection de Pneumonie</title>
        <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap" rel="stylesheet">
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body {
                font-family: 'Poppins', sans-serif;
                background: linear-gradient(135deg, #0a1628 0%, #1a2d4a 100%);
                min-height: 100vh;
                display: flex;
                justify-content: center;
                align-items: center;
                padding: 20px;
            }
            .container {
                background: rgba(13, 31, 60, 0.9);
                border: 1px solid rgba(0, 212, 255, 0.3);
                border-radius: 20px;
                padding: 40px;
                max-width: 500px;
                width: 100%;
                text-align: center;
                box-shadow: 0 0 40px rgba(0, 212, 255, 0.2);
            }
            .lung-icon { font-size: 4rem; margin-bottom: 10px; }
            h1 {
                background: linear-gradient(90deg, #00d4ff, #00a8cc);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                font-size: 2rem;
                margin-bottom: 10px;
            }
            .subtitle { color: #6eb5ff; margin-bottom: 30px; }
            form {
                background: rgba(0, 212, 255, 0.1);
                border: 2px dashed rgba(0, 212, 255, 0.4);
                border-radius: 15px;
                padding: 30px;
                margin-bottom: 20px;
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
                cursor: pointer;
            }
            input[type="file"]::file-selector-button {
                background: linear-gradient(135deg, #00a8cc, #00d4ff);
                color: #0a1628;
                border: none;
                padding: 10px 20px;
                border-radius: 20px;
                cursor: pointer;
                font-weight: 600;
                margin-right: 15px;
            }
            button {
                background: linear-gradient(135deg, #00a8cc, #00d4ff);
                color: #0a1628;
                border: none;
                padding: 15px 40px;
                font-size: 1.1rem;
                font-weight: 600;
                border-radius: 30px;
                cursor: pointer;
                width: 100%;
                transition: all 0.3s;
            }
            button:hover {
                box-shadow: 0 5px 25px rgba(0, 212, 255, 0.5);
                transform: translateY(-2px);
            }
            .note {
                color: #6eb5ff;
                font-size: 0.9rem;
                margin-top: 20px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="lung-icon">🫁</div>
            <h1>Détection de Pneumonie</h1>
            <p class="subtitle">Analyse par Intelligence Artificielle</p>
            
            <form action="/analyze" method="post" enctype="multipart/form-data">
                <input type="file" name="file" accept="image/*" required>
                <button type="submit">🔍 ANALYSER L'IMAGE</button>
            </form>
            
            <p class="note">📌 Formats acceptés: JPEG, PNG</p>
        </div>
    </body>
    </html>
    """

@app.post("/analyze", response_class=HTMLResponse)
async def analyze(file: UploadFile = File(...)):
    """Analyse l'image et affiche le résultat"""
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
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
            result_color = "#00c896"
            result_bg = "rgba(0, 200, 150, 0.2)"
            icon = "✅"
            message = "Aucun signe de pneumonie détecté"
            status_image = "/images/normal"
            audio_msg = f"Résultat Normal. Le patient n'a pas de pneumonie. Score de confiance: {confidence_percent} pourcent."
        else:
            result_color = "#ff6464"
            result_bg = "rgba(255, 100, 100, 0.2)"
            icon = "⚠️"
            message = "Veuillez consulter un médecin rapidement"
            status_image = "/images/pneumonia"
            audio_msg = f"Attention! Pneumonie détectée. Score de confiance: {confidence_percent} pourcent. Veuillez consulter un médecin."
        
        return f"""
        <!DOCTYPE html>
        <html lang="fr">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Résultat - {class_name}</title>
            <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap" rel="stylesheet">
            <style>
                * {{ margin: 0; padding: 0; box-sizing: border-box; }}
                body {{
                    font-family: 'Poppins', sans-serif;
                    background: linear-gradient(135deg, #0a1628 0%, #1a2d4a 100%);
                    min-height: 100vh;
                    padding: 20px;
                    color: white;
                }}
                .container {{
                    max-width: 800px;
                    margin: 0 auto;
                }}
                .header {{
                    text-align: center;
                    margin-bottom: 30px;
                }}
                .lung-icon {{ font-size: 3rem; }}
                h1 {{
                    background: linear-gradient(90deg, #00d4ff, #00a8cc);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                    font-size: 2rem;
                }}
                .grid {{
                    display: grid;
                    grid-template-columns: 1fr 1fr;
                    gap: 20px;
                    margin-bottom: 20px;
                }}
                @media (max-width: 600px) {{ .grid {{ grid-template-columns: 1fr; }} }}
                .card {{
                    background: rgba(13, 31, 60, 0.9);
                    border: 1px solid rgba(0, 212, 255, 0.3);
                    border-radius: 15px;
                    padding: 20px;
                }}
                .card-title {{
                    color: #00d4ff;
                    margin-bottom: 15px;
                    font-weight: 600;
                }}
                .card img {{
                    width: 100%;
                    border-radius: 10px;
                }}
                .result {{
                    background: {result_bg};
                    border: 2px solid {result_color};
                    border-radius: 15px;
                    padding: 30px;
                    text-align: center;
                }}
                .result-icon {{ font-size: 3rem; margin-bottom: 10px; }}
                .result-title {{
                    color: {result_color};
                    font-size: 2rem;
                    font-weight: 700;
                }}
                .result-score {{ color: #a8d4ff; font-size: 1.2rem; margin: 10px 0; }}
                .result-message {{
                    background: rgba(0,0,0,0.2);
                    padding: 10px;
                    border-radius: 10px;
                    color: #cce5ff;
                }}
                .audio-section {{
                    background: rgba(0, 168, 204, 0.15);
                    border: 1px solid rgba(0, 212, 255, 0.4);
                    border-radius: 15px;
                    padding: 20px;
                    text-align: center;
                    margin-bottom: 20px;
                }}
                .audio-title {{ color: #00d4ff; margin-bottom: 15px; }}
                .btn {{
                    background: linear-gradient(135deg, #00a8cc, #00d4ff);
                    color: #0a1628;
                    border: none;
                    padding: 12px 25px;
                    font-weight: 600;
                    border-radius: 25px;
                    cursor: pointer;
                    margin: 5px;
                }}
                .btn-stop {{
                    background: rgba(26, 45, 74, 0.8);
                    color: #00d4ff;
                    border: 1px solid #00d4ff;
                }}
                .btn-reset {{
                    background: linear-gradient(135deg, #667eea, #764ba2);
                    color: white;
                    padding: 15px 40px;
                    font-size: 1rem;
                    display: block;
                    width: 100%;
                    max-width: 300px;
                    margin: 0 auto;
                    text-decoration: none;
                    text-align: center;
                }}
                .note {{
                    background: rgba(0, 168, 204, 0.15);
                    border: 1px solid rgba(0, 212, 255, 0.3);
                    border-radius: 10px;
                    padding: 15px;
                    color: #a8d4ff;
                    text-align: center;
                    margin-bottom: 20px;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <div class="lung-icon">🫁</div>
                    <h1>Résultat de l'Analyse</h1>
                </div>
                
                <div class="grid">
                    <div class="card">
                        <div class="card-title">🖼️ Image Analysée</div>
                        <img src="data:image/jpeg;base64,{img_base64}" alt="Radiographie">
                    </div>
                    <div class="card">
                        <div class="card-title">📊 Diagnostic</div>
                        <div class="result">
                            <div class="result-icon">{icon}</div>
                            <div class="result-title">{class_name.upper()}</div>
                            <div class="result-score">Confiance: {confidence_percent}%</div>
                            <div class="result-message">{message}</div>
                        </div>
                        <div style="margin-top: 20px; text-align: center;">
                            <img src="{status_image}" alt="Statut" style="max-width: 150px; border-radius: 10px; box-shadow: 0 4px 15px rgba(0,0,0,0.3);">
                        </div>
                    </div>
                </div>
                
                <div class="audio-section">
                    <div class="audio-title">🔊 Résultat Audio</div>
                    <button class="btn" onclick="speak()">▶️ Écouter</button>
                    <button class="btn btn-stop" onclick="window.speechSynthesis.cancel()">⏹️ Arrêter</button>
                </div>
                
                <div class="note">
                    💡 <strong>Note:</strong> Consultez toujours un professionnel de santé.
                </div>
                
                <a href="/" class="btn btn-reset">🔄 NOUVEAU TEST</a>
            </div>
            
            <script>
                function speak() {{
                    window.speechSynthesis.cancel();
                    const msg = new SpeechSynthesisUtterance("{audio_msg}");
                    msg.lang = 'fr-FR';
                    msg.rate = 0.9;
                    msg.pitch = 0.8;
                    window.speechSynthesis.speak(msg);
                }}
            </script>
        </body>
        </html>
        """
    except Exception as e:
        return f"""
        <html><body style="background:#1a2d4a;color:white;text-align:center;padding:50px;font-family:sans-serif;">
            <h1>❌ Erreur</h1>
            <p>{str(e)}</p>
            <a href="/" style="color:#00d4ff;">← Retour</a>
        </body></html>
        """

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """API endpoint pour prédiction (JSON)"""
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        class_name, confidence = classify_image(image)
        confidence_percent = round(confidence * 100, 1)
        
        return JSONResponse(content={
            "class_name": class_name,
            "confidence": confidence_percent,
            "status": "success"
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.get("/images/normal")
async def get_normal_image():
    """Serve the normal result image"""
    return FileResponse(NORMAL_IMG_PATH, media_type="image/png")

@app.get("/images/pneumonia")
async def get_pneumonia_image():
    """Serve the pneumonia result image"""
    return FileResponse(PNEUMONIA_IMG_PATH, media_type="image/jpeg")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
