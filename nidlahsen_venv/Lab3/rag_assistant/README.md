# 🤖 RAG Assistant - Documentation

## Vue d'ensemble

Assistant de chat basé sur **RAG (Retrieval Augmented Generation)** qui répond aux questions en se basant **uniquement** sur les documents uploadés.

Utilise **TF-IDF** pour la recherche de similarité et **Ollama LLaMA 3.2:1b** pour la génération de réponses.

---

## Qu'est-ce que RAG ?

**RAG = Retrieval Augmented Generation**

```
Question utilisateur
        ↓
┌──────────────────────┐
│  1. RETRIEVAL        │  ← Recherche dans les documents
│  (TF-IDF + Cosine)   │
└──────────────────────┘
        ↓
  Contexte pertinent
        ↓
┌──────────────────────┐
│  2. GENERATION       │  ← LLM génère la réponse
│  (Ollama LLaMA)      │
└──────────────────────┘
        ↓
    Réponse finale
```

**Avantages du RAG :**
- Réponses basées sur des données spécifiques (pas d'hallucinations)
- Mise à jour facile (ajout de documents)
- Traçabilité (sources citées)

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│              Interface Utilisateur                      │
│                 (Streamlit)                             │
├─────────────────────────────────────────────────────────┤
│            Gestion des Documents                        │
│  (Upload → Lecture → Chunking → Vectorisation)          │
├─────────────────────────────────────────────────────────┤
│              Base Vectorielle                           │
│        (TF-IDF + Cosine Similarity)                     │
├─────────────────────────────────────────────────────────┤
│              Génération LLM                             │
│           (Ollama LLaMA 3.2:1b)                         │
└─────────────────────────────────────────────────────────┘
```

---

## Fichiers

| Fichier | Description |
|---------|-------------|
| `app.py` | Application principale |
| `requirements.txt` | Dépendances Python |
| `vector_store.pkl` | Base vectorielle persistante (générée) |

---

## Pipeline de traitement des documents

### Étape 1 : Lecture des fichiers
```python
SUPPORTED_EXTENSIONS = {
    ".pdf": "PDF",
    ".txt": "Text",
    ".docx": "Word Document",
    ".csv": "CSV",
    ".md": "Markdown",
    ".json": "JSON"
}
```

### Étape 2 : Découpage en chunks
```python
def chunk_text(text, chunk_size=1000, overlap=200):
    # Découpe le texte en morceaux avec chevauchement
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap  # Chevauchement!
    return chunks
```

**Pourquoi le chevauchement (overlap) ?**
- Évite de couper une phrase importante entre deux chunks
- Améliore la qualité de la recherche

### Étape 3 : Vectorisation TF-IDF
```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    max_features=5000,      # Max 5000 mots
    ngram_range=(1, 2),     # Uni-grammes et bi-grammes
    min_df=1                # Minimum 1 occurrence
)
tfidf_matrix = vectorizer.fit_transform(texts)
```

**TF-IDF = Term Frequency × Inverse Document Frequency**
- **TF** : Fréquence du mot dans le document
- **IDF** : Rareté du mot dans le corpus
- Résultat : vecteur numérique représentant le document

### Étape 4 : Recherche par similarité
```python
from sklearn.metrics.pairwise import cosine_similarity

def query_documents(query, n_results=5):
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, tfidf_matrix)[0]
    top_indices = np.argsort(similarities)[-n_results:][::-1]
    return [documents[i] for i in top_indices]
```

**Cosine Similarity** : mesure l'angle entre deux vecteurs (0 à 1)

---

## Flux de réponse complet

```
1. Utilisateur pose une question
        ↓
2. Recherche des 5 chunks les plus pertinents (TF-IDF)
        ↓
3. Construction du prompt avec le contexte:
   "Context: [chunks trouvés]
    Question: [question utilisateur]"
        ↓
4. Envoi à Ollama LLaMA 3.2:1b
        ↓
5. Affichage de la réponse avec sources
```

---

## Paramètres du modèle

| Paramètre | Description | Valeur par défaut |
|-----------|-------------|-------------------|
| **Temperature** | Créativité des réponses | 0.7 |
| **Max Tokens** | Longueur max de réponse | 512 |
| **Top K** | Tokens à considérer | 40 |
| **Top P** | Probabilité cumulative | 0.9 |

---

## Persistance des données

```python
# Sauvegarde
with open("vector_store.pkl", 'wb') as f:
    pickle.dump({
        "documents": documents,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix
    }, f)

# Chargement au démarrage
with open("vector_store.pkl", 'rb') as f:
    data = pickle.load(f)
```

Les documents et leur vectorisation sont **persistés** dans un fichier `.pkl`.

---

## Contrainte importante

Le chat est **désactivé** tant qu'aucun document n'est chargé :

```python
if not st.session_state.documents:
    st.chat_input("Upload documents first...", disabled=True)
```

---

## Technologies utilisées

| Technologie | Usage |
|-------------|-------|
| **Streamlit** | Interface web |
| **scikit-learn** | TF-IDF + Cosine Similarity |
| **Ollama** | Serveur LLM local |
| **LLaMA 3.2:1b** | Modèle de langage |
| **pickle** | Persistance des données |
| **pypdf/PyPDF2** | Lecture PDF |
| **docx2txt** | Lecture Word |

---

## Prérequis

```bash
# Ollama
ollama serve
ollama pull llama3.2:1b

# Dépendances Python
pip install streamlit scikit-learn numpy requests pypdf docx2txt pandas

# Lancement
streamlit run app.py
```

---

## Points clés pour l'examen

1. **RAG** = Retrieval (recherche) + Augmented Generation (LLM)
2. **TF-IDF** transforme le texte en vecteurs numériques
3. **Cosine Similarity** mesure la similarité entre vecteurs
4. **Chunking avec overlap** évite de perdre le contexte
5. **Pickle** permet de sauvegarder les données entre sessions
6. **Le LLM ne voit QUE le contexte fourni** (pas d'hallucination)

---

## Différence avec le Chatbot EMSI

| Aspect | Chatbot EMSI | RAG Assistant |
|--------|--------------|---------------|
| **Source de données** | JSON fixe | Documents uploadés |
| **Recherche** | Aucune (tout le JSON) | TF-IDF + Cosine |
| **Flexibilité** | Données EMSI uniquement | N'importe quel document |
| **Vectorisation** | Non | Oui (TF-IDF) |
