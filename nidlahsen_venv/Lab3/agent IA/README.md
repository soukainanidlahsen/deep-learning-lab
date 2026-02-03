# 🏨 Agent de Recherche d'Hôtels - Documentation

## Vue d'ensemble

Application de recherche d'hôtels utilisant l'architecture **MCP (Model Context Protocol)** avec l'API **Booking.com** via RapidAPI.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Interface Utilisateur                │
│                      (Streamlit - app.py)               │
├─────────────────────────────────────────────────────────┤
│                     Serveur MCP                         │
│                   (mcp_server.py)                       │
├─────────────────────────────────────────────────────────┤
│                   API Booking.com                       │
│                    (RapidAPI)                           │
└─────────────────────────────────────────────────────────┘
```

---

## Fichiers principaux

### 1. `app.py` - Interface Streamlit
**Rôle** : Interface utilisateur web

**Fonctionnalités** :
- Formulaire de recherche (destination, dates, adultes, chambres)
- Affichage des résultats avec métriques
- Filtre par budget maximum
- Design moderne avec CSS personnalisé

**Composants clés** :
```python
# Configuration de la page
st.set_page_config(page_title="Agent Hôtels", layout="wide")

# Session state pour stocker les résultats
st.session_state.search_results = None

# Appel asynchrone au serveur MCP
dest_result = asyncio.run(search_destinations(destination))
hotels_result = asyncio.run(search_hotels(dest_id, checkin, checkout))
```

---

### 2. `mcp_server.py` - Serveur MCP
**Rôle** : Couche d'abstraction entre l'UI et l'API externe

**Classes principales** :

#### `HotelMCPServer`
Serveur réel qui appelle l'API Booking.com
```python
class HotelMCPServer:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://booking-com.p.rapidapi.com/v1"
        self.headers = {
            "X-RapidAPI-Key": self.api_key,
            "X-RapidAPI-Host": "booking-com.p.rapidapi.com"
        }
```

#### `HotelMCPServerDemo`
Version démo avec données simulées (sans API)

**Outils MCP disponibles** :
| Outil | Description |
|-------|-------------|
| `search_destinations` | Recherche de villes/destinations |
| `search_hotels` | Recherche d'hôtels disponibles |
| `get_hotel_details` | Détails d'un hôtel spécifique |
| `get_hotel_reviews` | Avis sur un hôtel |
| `get_hotel_photos` | Photos d'un hôtel |

---

## Qu'est-ce que MCP ?

**MCP = Model Context Protocol**

C'est un protocole standardisé pour connecter des modèles d'IA à des sources de données externes.

**Avantages** :
1. **Abstraction** : Sépare l'interface de la logique métier
2. **Extensibilité** : Facile d'ajouter de nouveaux outils
3. **Interopérabilité** : Peut connecter différents LLMs aux mêmes outils

**Structure d'un outil MCP** :
```python
{
    "name": "search_hotels",
    "description": "Recherche d'hôtels disponibles",
    "parameters": {
        "dest_id": {"type": "string"},
        "checkin_date": {"type": "string"},
        "checkout_date": {"type": "string"}
    }
}
```

---

## Flux de données

```
1. Utilisateur entre "Paris" + dates
        ↓
2. app.py appelle search_destinations("Paris")
        ↓
3. mcp_server.py envoie requête à RapidAPI
        ↓
4. API retourne dest_id = "-1456928"
        ↓
5. app.py appelle search_hotels(dest_id, dates)
        ↓
6. mcp_server.py envoie requête recherche hôtels
        ↓
7. API retourne liste d'hôtels (JSON)
        ↓
8. app.py affiche les résultats dans l'interface
```

---

## Structure des données API

**Réponse de recherche d'hôtels** :
```json
{
    "count": 245,
    "result": [
        {
            "hotel_id": 12345,
            "hotel_name": "Hotel Example",
            "class": 4,
            "review_score": 8.5,
            "review_score_word": "Très bien",
            "review_nr": 1250,
            "address": "123 Rue Example",
            "distance_to_cc": 0.5,
            "min_total_price": 850,
            "currency_code": "MAD"
        }
    ]
}
```

---

## Technologies utilisées

| Technologie | Usage |
|-------------|-------|
| **Python** | Langage principal |
| **Streamlit** | Framework UI web |
| **aiohttp** | Requêtes HTTP asynchrones |
| **asyncio** | Programmation asynchrone |
| **RapidAPI** | Plateforme d'APIs |
| **Booking.com API** | Source de données hôtels |

---

## Configuration requise

1. **Clé API RapidAPI** dans `mcp_server.py` :
```python
RAPIDAPI_KEY = "votre_clé_ici"
```

2. **Dépendances Python** :
```bash
pip install streamlit aiohttp requests
```

3. **Lancement** :
```bash
streamlit run app.py
```

---

## Points clés pour l'examen

1. **MCP** = protocole de connexion IA ↔ outils externes
2. **Architecture en 3 couches** : UI → MCP Server → API externe
3. **Asynchrone** : utilisation de `async/await` et `asyncio.run()`
4. **Session State** : Streamlit stocke les données entre les interactions
5. **RapidAPI** : passerelle vers des APIs commerciales (Booking.com)
