"""
EMSI Chatbot - Streamlit Application
Chatbot pour l'EMSI utilisant Ollama LLaMA 3.2:1b
Répond uniquement aux questions basées sur les données EMSI
"""
import streamlit as st
import requests
import json
import os
import base64

# Page configuration
st.set_page_config(
    page_title="EMSI Chatbot",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - EMSI Green & White theme
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #ffffff 0%, #f0f7f0 100%);
    }
    
    .main-header {
        text-align: center;
        padding: 2rem;
        background: linear-gradient(135deg, #2e7d32 0%, #4caf50 100%);
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 40px rgba(46, 125, 50, 0.3);
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.5rem;
        margin: 0;
    }
    
    .main-header p {
        color: #c8e6c9;
        margin-top: 0.5rem;
    }
    
    .logo-container {
        text-align: center;
        margin-bottom: 1rem;
    }
    
    .logo-container img {
        max-width: 300px;
        height: auto;
    }
    
    .chat-message {
        padding: 1rem;
        border-radius: 15px;
        margin: 0.5rem 0;
    }
    
    .user-message {
        background: linear-gradient(135deg, #2e7d32 0%, #4caf50 100%);
        color: white;
    }
    
    .assistant-message {
        background: #f1f8e9;
        border: 1px solid #a5d6a7;
        color: #2e7d32;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2e7d32 0%, #1b5e20 100%);
    }
    
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #c8e6c9 !important;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #2e7d32, #4caf50);
        color: white;
        border: none;
        font-weight: 600;
        border-radius: 20px;
    }
    
    .stButton > button:hover {
        box-shadow: 0 5px 20px rgba(46, 125, 50, 0.4);
    }
    
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
        border: 1px solid #a5d6a7;
        border-radius: 15px;
        padding: 15px;
    }
    
    [data-testid="stMetricLabel"] {
        color: #2e7d32 !important;
    }
    
    [data-testid="stMetricValue"] {
        color: #1b5e20 !important;
    }
    
    .info-card {
        background: #e8f5e9;
        border: 1px solid #a5d6a7;
        border-radius: 15px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    h1, h2, h3 {
        color: #2e7d32;
    }
    
    /* Main text in black */
    p, li, .stMarkdown, span {
        color: #1a1a1a !important;
    }
    
    .stChatMessage {
        background: #f1f8e9;
    }
</style>
""", unsafe_allow_html=True)

# Load EMSI data
@st.cache_data
def load_emsi_data():
    data_path = os.path.join(os.path.dirname(__file__), "emsi_data.json")
    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        st.error("Fichier emsi_data.json introuvable!")
        return None

# Convert JSON to context text
def json_to_context(data):
    """Convert JSON data to readable context for the LLM."""
    if not data:
        return ""
    
    context_parts = []
    
    # Institution info
    inst = data.get("institution", {})
    context_parts.append(f"""
INFORMATIONS SUR L'EMSI:
- Nom complet: {inst.get('full_name', 'EMSI')}
- Statut: {inst.get('status', '')}
- Slogan: {inst.get('slogan', '')}
- Membre de: {inst.get('member_of', '')}
- Villes: {', '.join(inst.get('locations', []))}
- Nombre de campus: {inst.get('campus_count', '')}
- Étudiants en formation: {inst.get('students_in_training', '')}
- Total lauréats: {inst.get('alumni_total', '')} dont {inst.get('alumni_international', '')} à l'international
- Recruteurs partenaires: {inst.get('partner_recruiters', '')}
- Centres de carrière: {inst.get('career_centers', '')}
- Laboratoires: {inst.get('labs_count', '')}
- Enseignants: {inst.get('faculty_count', '')}
- Positionnement: {', '.join(inst.get('key_positioning', []))}
""")
    
    # History
    history = data.get("history_timeline", [])
    if history:
        history_text = "\n".join([f"  - {h['year']}: {h['event']}" for h in history])
        context_parts.append(f"\nHISTORIQUE DE L'EMSI:\n{history_text}")
    
    # Majors/Filières
    majors = data.get("majors", [])
    if majors:
        majors_text = []
        for m in majors:
            major_info = f"""
FILIÈRE {m.get('code', '')} - {m.get('name', '')}:
- Type: {m.get('type', '')}
- Description: {m.get('description', '')}
- Options: {', '.join(m.get('options', []))}
- Débouchés: {', '.join(m.get('careers', []))}
"""
            majors_text.append(major_info)
        context_parts.append("\n".join(majors_text))
    
    # Reasons to join
    reasons = data.get("reasons_to_join", [])
    if reasons:
        reasons_text = []
        for r in reasons:
            reasons_text.append(f"\n{r['title'].upper()}:\n- " + "\n- ".join(r.get('highlights', [])))
        context_parts.append("\nPOURQUOI REJOINDRE L'EMSI:" + "".join(reasons_text))
    
    # Employability
    emp = data.get("employability", {})
    if emp:
        context_parts.append(f"""
EMPLOYABILITÉ:
- Lauréats actifs: {emp.get('alumni_active', '')}
- Recruteurs partenaires: {emp.get('recruiter_partners', '')}
- Centres de carrière: {emp.get('career_centers', '')}
- Taux d'emploi: {emp.get('employment_rate', '')}
""")
    
    # Research
    research = data.get("research", {})
    if research:
        context_parts.append(f"""
RECHERCHE:
- Distinctions: {research.get('distinctions', '')}
- Publications: {research.get('publications', '')}
""")
    
    # Degrees
    degrees = data.get("degrees", {})
    if degrees:
        context_parts.append(f"""
DIPLÔMES:
- Type: {degrees.get('degree_type', '')}
- Cycle préparatoire: {degrees.get('preparatory_cycle_duration_years', '')} ans
- Cycle ingénieur: {degrees.get('engineering_cycle_duration_years', '')} ans
""")
    
    return "\n".join(context_parts)

# Query Ollama
def query_ollama(prompt: str, context: str, temperature: float, max_tokens: int, top_k: int, top_p: float) -> str:
    """Query Ollama LLaMA 3.2:1b model."""
    
    # Simple prompt that works with small models
    system_prompt = """Tu es l'assistant officiel de l'EMSI (École Marocaine des Sciences de l'Ingénieur).
Réponds aux questions sur l'EMSI en utilisant les informations fournies.
Réponds toujours en français de manière professionnelle."""

    full_prompt = f"""Voici les informations sur l'EMSI :

{context}

Question : {prompt}

Réponds en te basant sur les informations ci-dessus :"""

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama3.2:1b",
                "prompt": full_prompt,
                "system": system_prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    "top_k": top_k,
                    "top_p": top_p
                }
            },
            timeout=120
        )
        
        if response.status_code == 200:
            return response.json().get("response", "Désolé, je n'ai pas pu générer de réponse.")
        else:
            return f"Erreur: Ollama a retourné le code {response.status_code}"
    
    except requests.exceptions.ConnectionError:
        return "❌ Erreur: Impossible de se connecter à Ollama. Assurez-vous qu'Ollama est en cours d'exécution (`ollama serve`)."
    except requests.exceptions.Timeout:
        return "❌ Erreur: Délai d'attente dépassé. Essayez de réduire le nombre de tokens."
    except Exception as e:
        return f"❌ Erreur: {str(e)}"

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Load data
emsi_data = load_emsi_data()
emsi_context = json_to_context(emsi_data) if emsi_data else ""

# Sidebar
with st.sidebar:
    st.markdown("## 🎓 EMSI Chatbot")
    st.markdown("---")
    
    # DEBUG: Show loaded context
    with st.expander("🔍 DEBUG: Voir le contexte JSON chargé"):
        if emsi_context:
            st.success(f"✅ Contexte chargé : {len(emsi_context)} caractères")
            st.text(emsi_context[:1000] + "..." if len(emsi_context) > 1000 else emsi_context)
        else:
            st.error("❌ Aucun contexte chargé ! Vérifiez emsi_data.json")
    
    # Model parameters
    st.markdown("### ⚙️ Paramètres du modèle")
    
    temperature = st.slider(
        "🌡️ Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.3,  # Reduced for more strict responses
        step=0.1,
        help="Plus élevé = réponses plus créatives, Plus bas = réponses plus précises"
    )
    
    max_tokens = st.slider(
        "📝 Max Tokens",
        min_value=50,
        max_value=2048,
        value=512,
        step=50,
        help="Nombre maximum de tokens à générer"
    )
    
    top_k = st.slider(
        "🎯 Top K",
        min_value=1,
        max_value=100,
        value=40,
        help="Nombre de tokens les plus probables à considérer"
    )
    
    top_p = st.slider(
        "📊 Top P",
        min_value=0.0,
        max_value=1.0,
        value=0.9,
        step=0.05,
        help="Seuil de probabilité cumulative"
    )
    
    st.markdown("---")
    
    # Info section
    st.markdown("### ℹ️ À propos")
    st.markdown("""
    **Chatbot EMSI** utilise:
    - 🦙 Ollama LLaMA 3.2:1b
    - 🎓 Données officielles EMSI
    - 🇫🇷 Réponses en français
    
    Ce chatbot répond **uniquement** aux questions sur l'EMSI.
    """)
    
    st.markdown("---")
    
    if st.button("🗑️ Effacer l'historique", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Main content - Display logo

def get_logo_base64():
    logo_path = os.path.join(os.path.dirname(__file__), "logo.png")
    try:
        with open(logo_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except:
        return None

logo_b64 = get_logo_base64()
if logo_b64:
    st.markdown(f"""
    <div style="text-align: center; margin-bottom: 1rem;">
        <img src="data:image/png;base64,{logo_b64}" style="max-width: 400px; height: auto;">
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1>🤖 Assistant EMSI</h1>
    <p>Bienvenue! Posez-moi vos questions sur l'École Marocaine des Sciences de l'Ingénieur</p>
</div>
""", unsafe_allow_html=True)

# Quick info cards
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("🏫 Campus", "19")
with col2:
    st.metric("👨‍🎓 Étudiants", "16,000")
with col3:
    st.metric("🎓 Lauréats", "21,000+")
with col4:
    st.metric("🔬 Laboratoires", "150+")

st.markdown("---")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Posez votre question sur l'EMSI..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Generate response
    with st.spinner("Génération de la réponse..."):
        response = query_ollama(
            prompt=prompt,
            context=emsi_context,
            temperature=temperature,
            max_tokens=max_tokens,
            top_k=top_k,
            top_p=top_p
        )
    
    # Add assistant response
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.markdown(response)

# Example questions
if not st.session_state.messages:
    st.markdown("### 💡 Exemples de questions")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        - Quelles sont les filières proposées par l'EMSI?
        - Quand l'EMSI a-t-elle été créée?
        - Combien de lauréats l'EMSI a-t-elle formés?
        """)
    with col2:
        st.markdown("""
        - Quels sont les débouchés de la filière IIR?
        - Où sont situés les campus EMSI?
        - Qu'est-ce que Honoris United Universities?
        """)
