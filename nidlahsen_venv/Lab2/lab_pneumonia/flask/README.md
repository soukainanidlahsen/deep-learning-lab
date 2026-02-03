# Pneumonia Detection - Flask

Application Flask pour la détection de pneumonie par Intelligence Artificielle.

## Installation

```bash
cd Lab2/lab_pneumonia/flask
pip install -r requirements.txt
```

## Lancer l'application

```bash
python app.py
```

## Accès

- **Interface Web** : http://localhost:5000
- **Health Check** : http://localhost:5000/health

## Endpoints

| Méthode | Endpoint | Description |
|---------|----------|-------------|
| GET | `/` | Interface web HTML |
| POST | `/analyze` | Analyse une image (HTML) |
| POST | `/predict` | API JSON |
| GET | `/health` | Status |

## Fonctionnalités

- ✅ Upload d'image
- ✅ Classification IA (Normal / Pneumonie)  
- ✅ Audio avec voix masculine
- ✅ Images de statut (thumbs up / stop)
- ✅ Design médical bleu foncé
