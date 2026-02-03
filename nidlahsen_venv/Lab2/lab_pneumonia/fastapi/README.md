# Pneumonia Detection - FastAPI

API REST pour la détection de pneumonie par Intelligence Artificielle.

## Installation

```bash
cd Lab2/lab_pneumonia/fastapi
pip install -r requirements.txt
```

## Lancer l'API

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Ou directement :
```bash
python main.py
```

## Accès

- **Interface Web** : http://localhost:8000
- **Documentation API** : http://localhost:8000/docs
- **Health Check** : http://localhost:8000/health

## Endpoints

| Méthode | Endpoint | Description |
|---------|----------|-------------|
| GET | `/` | Interface web HTML |
| POST | `/predict` | Analyse une image |
| GET | `/health` | Status de l'API |

## Exemple d'utilisation API

```python
import requests

url = "http://localhost:8000/predict"
files = {"file": open("radiographie.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

## Réponse

```json
{
    "class_name": "NORMAL",
    "confidence": 95.5,
    "audio_message": "Résultat Normal...",
    "status": "success"
}
```
