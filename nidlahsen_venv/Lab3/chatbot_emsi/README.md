# 🎓 Chatbot EMSI - Documentation

## Vue d'ensemble

Chatbot conversationnel pour l'**EMSI** (École Marocaine des Sciences de l'Ingénieur) utilisant **Ollama LLaMA 3.2:1b**.

Le chatbot répond **uniquement** aux questions basées sur les données officielles de l'EMSI stockées en JSON.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│              Interface Utilisateur                      │
│                 (Streamlit - app.py)                    │
├─────────────────────────────────────────────────────────┤
│              Conversion JSON → Contexte                 │
│               (json_to_context())                       │
├─────────────────────────────────────────────────────────┤
│               Ollama LLaMA 3.2:1b                       │
│                (localhost:11434)                        │
├─────────────────────────────────────────────────────────┤
│              Données EMSI (emsi_data.json)              │
└─────────────────────────────────────────────────────────┘
```

---

## Fichiers

| Fichier | Description |
|---------|-------------|
| `app.py` | Application Streamlit principale |
| `emsi_data.json` | Données officielles EMSI (campus, filières, etc.) |
| `logo.png` | Logo EMSI pour l'interface |

---

## Fonctionnement

### 1. Chargement des données
```python
@st.cache_data
def load_emsi_data():
    with open("emsi_data.json", 'r', encoding='utf-8') as f:
        return json.load(f)
```
- Utilise `@st.cache_data` pour éviter de recharger à chaque interaction
- Le fichier JSON contient toutes les infos sur l'EMSI

### 2. Conversion en contexte texte
```python
def json_to_context(data):
    # Convertit le JSON en texte lisible pour le LLM
    context_parts = []
    context_parts.append(f"Nom: {data['institution']['full_name']}")
    # ... etc
    return "\n".join(context_parts)
```

### 3. Requête à Ollama
```python
def query_ollama(prompt, context, temperature, max_tokens, top_k, top_p):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2:1b",
            "prompt": full_prompt,
            "system": system_prompt,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "top_k": top_k,
                "top_p": top_p
            }
        }
    )
```

---

## Paramètres du modèle

| Paramètre | Description | Valeur par défaut |
|-----------|-------------|-------------------|
| **Temperature** | Créativité (0=déterministe, 2=créatif) | 0.7 |
| **Max Tokens** | Longueur max de la réponse | 512 |
| **Top K** | Nombre de tokens considérés | 40 |
| **Top P** | Seuil de probabilité cumulative | 0.9 |

---

## Structure du JSON (emsi_data.json)

```json
{
  "institution": {
    "full_name": "École Marocaine des Sciences de l'Ingénieur",
    "locations": ["Casablanca", "Rabat", "Marrakech", ...],
    "campus_count": 19,
    "students_in_training": 16000,
    "alumni_total": 21000
  },
  "majors": [
    {
      "code": "IIR",
      "name": "Ingénierie Informatique et Réseaux",
      "careers": ["Développeur", "Architecte Cloud", ...]
    }
  ],
  "history_timeline": [
    {"year": 1986, "event": "Création de l'EMSI"}
  ]
}
```

---

## Contrainte importante : Réponses limitées

Le chatbot est **strictement limité** au contexte EMSI :

```python
system_prompt = """Tu es l'assistant officiel de l'EMSI.
Tu dois UNIQUEMENT répondre aux questions basées sur le contexte fourni.
Si une question n'est pas liée à l'EMSI, refuse poliment."""
```

**Exemple de refus :**
```
Utilisateur: "Quelle est la capitale de la France?"
Bot: "Je suis l'assistant EMSI et je ne peux répondre qu'aux 
     questions concernant notre école."
```

---

## Technologies utilisées

| Technologie | Usage |
|-------------|-------|
| **Streamlit** | Interface web |
| **Ollama** | Serveur LLM local |
| **LLaMA 3.2:1b** | Modèle de langage |
| **JSON** | Stockage des données |

---

## Prérequis

1. **Ollama installé et en cours d'exécution** :
```bash
ollama serve
ollama pull llama3.2:1b
```

2. **Dépendances Python** :
```bash
pip install streamlit requests
```

3. **Lancement** :
```bash
streamlit run app.py
```

---

## Points clés pour l'examen

1. **Pas de RAG** : utilise directement un fichier JSON (pas de base vectorielle)
2. **Contexte complet** : tout le JSON est converti en texte et envoyé au LLM
3. **Ollama local** : le modèle tourne sur votre machine (localhost:11434)
4. **Réponses contraintes** : refuse les questions hors-sujet EMSI
5. **Session State** : `st.session_state.messages` garde l'historique du chat
