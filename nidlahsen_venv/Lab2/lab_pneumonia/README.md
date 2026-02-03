# 🫁 Détection de Pneumonie - Documentation Lab2

## Vue d'ensemble

Application de **détection de pneumonie** à partir de radiographies thoraciques utilisant un modèle de **Deep Learning** (CNN).

Le projet contient **3 implémentations** du même système avec différents frameworks web.

---

## Architecture globale

```
                    Image Radiographie
                           ↓
┌─────────────────────────────────────────────────────────┐
│               Prétraitement de l'image                  │
│     (Redimensionnement 224x224, Normalisation)          │
├─────────────────────────────────────────────────────────┤
│                  Modèle CNN (Keras)                     │
│              pneumonia_classifier.h5                    │
├─────────────────────────────────────────────────────────┤
│                     Prédiction                          │
│              "Normal" ou "Pneumonie"                    │
├─────────────────────────────────────────────────────────┤
│                Interface Web + Audio                    │
│         (Streamlit / FastAPI / Flask)                   │
└─────────────────────────────────────────────────────────┘
```

---

## Structure du projet

```
lab_pneumonia/
├── streamlit/           # Version Streamlit
│   ├── main.py          # Application principale
│   ├── util.py          # Fonctions utilitaires
│   ├── model/
│   │   ├── pneumonia_classifier.h5   # Modèle CNN
│   │   └── labels.txt                # Classes
│   └── bgs/             # Images de fond
│
├── fastapi/             # Version FastAPI
│   ├── main.py          # API + Interface HTML
│   ├── normal.png       # Image statut normal
│   └── pneumonia.jpg    # Image statut pneumonie
│
└── flask/               # Version Flask
    ├── app.py           # Application Flask
    └── static/          # Fichiers statiques
```

---

## Le modèle de Deep Learning

### Chargement
```python
from tf_keras.models import load_model
model = load_model('./model/pneumonia_classifier.h5')
```

### Caractéristiques
- **Type** : CNN (Convolutional Neural Network)
- **Entrée** : Image 224×224 RGB
- **Sortie** : 2 classes (Normal, Pneumonie)
- **Format** : Keras HDF5 (.h5)
- **Dataset** : Chest X-Ray Images (Kaggle)

### Prétraitement de l'image
```python
from PIL import Image, ImageOps
import numpy as np

# 1. Convertir en RGB
image = image.convert('RGB')

# 2. Redimensionner à 224x224
image = ImageOps.fit(image, (224, 224), Image.Resampling.LANCZOS)

# 3. Convertir en array numpy
image_array = np.asarray(image)

# 4. Normaliser entre -1 et 1
normalized = (image_array.astype(np.float32) / 127.5) - 1

# 5. Préparer le batch (1, 224, 224, 3)
data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
data[0] = normalized

# 6. Prédiction
prediction = model.predict(data)
index = np.argmax(prediction)
confidence = prediction[0][index]
```

---

## Comparaison des 3 frameworks

| Aspect | Streamlit | FastAPI | Flask |
|--------|-----------|---------|-------|
| **Port** | 8501 | 8000 | 5000 |
| **Lancement** | `streamlit run main.py` | `uvicorn main:app` | `python app.py` |
| **Type** | Application interactive | API REST + HTML | Application web |
| **Asynchrone** | Non (sync) | Oui (async/await) | Non (sync) |
| **Documentation auto** | Non | Oui (Swagger /docs) | Non |
| **Rechargement auto** | Oui | Oui (--reload) | Oui (debug=True) |

---

## Streamlit - Points clés

```python
import streamlit as st

# Upload de fichier
file = st.file_uploader('...', type=['jpeg', 'jpg', 'png'])

# Affichage image
st.image(image, use_container_width=True)

# Colonnes
col1, col2 = st.columns([1, 1])

# Session state (persistance)
if 'uploader_key' not in st.session_state:
    st.session_state.uploader_key = 0

# Bouton avec action
if st.button("Nouveau Test"):
    st.session_state.uploader_key += 1
    st.rerun()
```

---

## FastAPI - Points clés

```python
from fastapi import FastAPI, File, UploadFile

app = FastAPI()

# Chargement au démarrage
@app.on_event("startup")
async def load_resources():
    global model
    model = load_model(MODEL_PATH)

# Route GET (page HTML)
@app.get("/")
async def home():
    return HTMLResponse(content="...")

# Route POST (fichier)
@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(io.BytesIO(contents))
    ...

# Route API JSON
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    return JSONResponse(content={"class": "Normal"})

# Health check
@app.get("/health")
async def health():
    return {"status": "healthy"}
```

**Endpoints FastAPI :**
| Méthode | URL | Description |
|---------|-----|-------------|
| GET | `/` | Page d'accueil |
| POST | `/analyze` | Analyse + page résultat |
| POST | `/predict` | API JSON |
| GET | `/health` | Santé du serveur |
| GET | `/docs` | Swagger UI (auto) |

---

## Flask - Points clés

```python
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

# Route GET
@app.route('/')
def home():
    return render_template_string("...")

# Route POST
@app.route('/analyze', methods=['POST'])
def analyze():
    file = request.files['file']
    image = Image.open(io.BytesIO(file.read()))
    ...

# API JSON
@app.route('/predict', methods=['POST'])
def predict():
    return jsonify({"class": "Normal"})

# Lancement
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
```

---

## Synthèse vocale (Web Speech API)

Toutes les versions incluent une lecture audio du résultat :

```javascript
function speak() {
    const msg = new SpeechSynthesisUtterance("Texte à lire");
    msg.lang = 'fr-FR';      // Français
    msg.rate = 0.9;          // Vitesse
    msg.pitch = 0.8;         // Tonalité
    window.speechSynthesis.speak(msg);
}

// Arrêter
window.speechSynthesis.cancel();
```

---

## Prérequis et lancement

### Installation
```bash
pip install tf-keras pillow numpy streamlit flask fastapi uvicorn
```

### Lancement

**Streamlit :**
```bash
cd streamlit
streamlit run main.py
# → http://localhost:8501
```

**FastAPI :**
```bash
cd fastapi
uvicorn main:app --reload
# → http://localhost:8000
# → http://localhost:8000/docs (Swagger)
```

**Flask :**
```bash
cd flask
python app.py
# → http://localhost:5000
```

---

## Points clés pour l'examen

1. **CNN** : Réseau de neurones convolutif pour la classification d'images
2. **Prétraitement** : Redimensionnement 224×224 + normalisation [-1, 1]
3. **tf_keras vs keras** : `tf_keras` pour TensorFlow 2.16+
4. **Streamlit** : Framework rapide pour prototypes ML
5. **FastAPI** : API asynchrone avec documentation Swagger automatique
6. **Flask** : Framework web Python classique et flexible
7. **Web Speech API** : Synthèse vocale côté navigateur
8. **Base64** : Encodage d'images pour affichage HTML inline
9. **ImageOps.fit()** : Redimensionne en conservant les proportions
10. **np.argmax()** : Trouve l'index de la valeur maximale (classe prédite)
