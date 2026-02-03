"""
Hotel Search Agent - Streamlit Application
Agent de recherche d'hôtels utilisant MCP + Ollama + Booking.com API
"""
import streamlit as st
import requests
import json
import asyncio
from datetime import datetime, timedelta

# Import MCP Server
from mcp_server import HotelMCPServerDemo, HotelMCPServer

# Page configuration
st.set_page_config(
    page_title="Agent Hôtels",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS - Premium Hotel Theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Poppins', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    
    .main-header {
        text-align: center;
        padding: 3rem 2rem;
        background: linear-gradient(135deg, rgba(255,140,0,0.9) 0%, rgba(255,87,34,0.9) 100%);
        border-radius: 25px;
        margin-bottom: 2rem;
        box-shadow: 0 20px 60px rgba(255,140,0,0.3);
        backdrop-filter: blur(10px);
        animation: fadeInDown 0.8s ease-out;
    }
    
    @keyframes fadeInDown {
        from { opacity: 0; transform: translateY(-30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.8rem;
        margin: 0;
        font-weight: 700;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
    }
    
    .main-header p {
        color: rgba(255,255,255,0.9);
        margin-top: 0.5rem;
        font-size: 1.1rem;
        font-weight: 300;
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ff8c00 0%, #e65100 50%, #bf360c 100%);
        box-shadow: 5px 0 30px rgba(0,0,0,0.3);
    }
    
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    [data-testid="stSidebar"] .stTextInput > div > div {
        background: rgba(255,255,255,0.15) !important;
        border-radius: 12px !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #ff8c00, #ff5722);
        color: white;
        border: none;
        font-weight: 600;
        border-radius: 25px;
        padding: 0.75rem 2rem;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 5px 20px rgba(255,140,0,0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 30px rgba(255,140,0,0.5);
    }
    
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, rgba(255,255,255,0.1), rgba(255,255,255,0.05));
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.2);
        border-radius: 20px;
        padding: 20px;
        animation: fadeInUp 0.6s ease-out;
    }
    
    [data-testid="stMetricLabel"] {
        color: #ffb74d !important;
        font-weight: 500 !important;
    }
    
    [data-testid="stMetricValue"] {
        color: white !important;
        font-weight: 700 !important;
        font-size: 2rem !important;
    }
    
    .hotel-card {
        background: linear-gradient(135deg, rgba(255,255,255,0.1), rgba(255,255,255,0.05));
        backdrop-filter: blur(15px);
        border-radius: 20px;
        padding: 1.5rem;
        margin: 1rem 0;
        border: 1px solid rgba(255,255,255,0.15);
        transition: all 0.4s ease;
        animation: fadeInUp 0.6s ease-out;
    }
    
    .hotel-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 20px 40px rgba(255,140,0,0.2);
        border-color: rgba(255,140,0,0.5);
    }
    
    .hotel-name {
        color: #ffb74d;
        font-size: 1.4rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    
    .hotel-price {
        background: linear-gradient(135deg, #4caf50, #2e7d32);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 1.8rem;
        font-weight: 700;
    }
    
    .hotel-score {
        background: linear-gradient(135deg, #4caf50, #2e7d32);
        color: white;
        padding: 8px 16px;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1.2rem;
        display: inline-block;
        box-shadow: 0 4px 15px rgba(76,175,80,0.4);
    }
    
    h1, h2, h3 {
        color: #ffb74d !important;
        font-weight: 600 !important;
    }
    
    p, li, span, small, div, label {
        color: rgba(255,255,255,0.9) !important;
    }
    
    .stMarkdown, .stMarkdown p, .stMarkdown span {
        color: rgba(255,255,255,0.9) !important;
    }
    
    hr {
        border-color: rgba(255,255,255,0.1) !important;
    }
    
    .stSuccess {
        background: linear-gradient(135deg, rgba(76,175,80,0.2), rgba(46,125,50,0.2)) !important;
        border: 1px solid rgba(76,175,80,0.5) !important;
        border-radius: 15px !important;
    }
    
    .stWarning {
        background: linear-gradient(135deg, rgba(255,152,0,0.2), rgba(255,111,0,0.2)) !important;
        border: 1px solid rgba(255,152,0,0.5) !important;
        border-radius: 15px !important;
    }
    
    .stInfo {
        background: linear-gradient(135deg, rgba(33,150,243,0.2), rgba(25,118,210,0.2)) !important;
        border: 1px solid rgba(33,150,243,0.5) !important;
        border-radius: 15px !important;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(255,255,255,0.05);
    }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #ff8c00, #ff5722);
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "search_results" not in st.session_state:
    st.session_state.search_results = None
if "selected_hotel" not in st.session_state:
    st.session_state.selected_hotel = None

# Initialize MCP Server
# @st.cache_resource  <-- Commented out to force reload during debug
def get_mcp_server():
    return HotelMCPServer()

mcp_server = get_mcp_server()

# Query LLM (Groq or Ollama)
def query_groq(prompt: str, context: str, temperature: float, api_key: str) -> str:
    """Query Groq API for fast inference."""
    system_prompt = """Tu es un assistant de réservation d'hôtels intelligent et serviable.
Tu aides les utilisateurs à trouver des hôtels en fonction de leurs besoins.
Réponds toujours en français de manière professionnelle et accueillante.
Utilise les informations fournies sur les hôtels pour donner des recommandations personnalisées."""

    try:
        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Contexte:\n{context}\n\nQuestion: {prompt}"}
                ],
                "temperature": temperature,
                "max_tokens": 512
            },
            timeout=30
        )
        
        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]
        elif response.status_code == 401:
            return "❌ Clé API Groq invalide. Vérifiez votre clé."
        else:
            return f"Erreur Groq: {response.status_code}"
            
    except Exception as e:
        return f"Erreur Groq: {str(e)}"

def query_ollama(prompt: str, context: str, temperature: float = 0.7) -> str:
    """Query Ollama for local inference."""
    
    system_prompt = """Tu es un assistant de réservation d'hôtels intelligent et serviable.
Tu aides les utilisateurs à trouver des hôtels en fonction de leurs besoins.
Réponds toujours en français de manière professionnelle et accueillante.
Utilise les informations fournies sur les hôtels pour donner des recommandations personnalisées.
Si tu ne connais pas une information, dis-le honnêtement."""

    full_prompt = f"""Contexte des résultats de recherche:
{context}

Question de l'utilisateur: {prompt}

Réponds de manière utile et informative en français."""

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
                    "num_predict": 512
                }
            },
            timeout=120
        )
        
        if response.status_code == 200:
            return response.json().get("response", "Désolé, je n'ai pas pu générer de réponse.")
        else:
            return f"Erreur Ollama: {response.status_code}"
    
    except requests.exceptions.ConnectionError:
        return "⚠️ Ollama n'est pas en cours d'exécution. Essayez Groq ou lancez `ollama serve`."
    except Exception as e:
        return f"Erreur: {str(e)}"

def query_llm(prompt: str, context: str, temperature: float, provider: str, api_key: str = "") -> str:
    """Query LLM based on provider selection."""
    if provider == "Groq (Cloud - Rapide)":
        if not api_key:
            return "❌ Veuillez entrer votre clé API Groq dans la sidebar."
        return query_groq(prompt, context, temperature, api_key)
    else:
        return query_ollama(prompt, context, temperature)

# Search destinations
async def search_destinations(query: str):
    return await mcp_server.call_tool("search_destinations", {"query": query})

# Search hotels
async def search_hotels(dest_id: str, checkin: str, checkout: str, adults: int = 2):
    return await mcp_server.call_tool("search_hotels", {
        "dest_id": dest_id,
        "checkin_date": checkin,
        "checkout_date": checkout,
        "adults": adults
    })

# Get hotel details
async def get_hotel_details(hotel_id: str):
    return await mcp_server.call_tool("get_hotel_details", {"hotel_id": hotel_id})

# Sidebar
with st.sidebar:
    st.markdown("## 🏨 Recherche d'Hôtels")
    st.markdown("---")
    
    # Search form
    destination = st.text_input("📍 Destination", placeholder="Ex: Marrakech, Paris...")
    
    col1, col2 = st.columns(2)
    with col1:
        checkin_date = st.date_input(
            "📅 Arrivée",
            value=datetime.now() + timedelta(days=7),
            min_value=datetime.now()
        )
    with col2:
        checkout_date = st.date_input(
            "📅 Départ",
            value=datetime.now() + timedelta(days=8),
            min_value=datetime.now() + timedelta(days=1)
        )
    
    col3, col4 = st.columns(2)
    with col3:
        adults = st.number_input("👥 Adultes", min_value=1, max_value=10, value=2)
    with col4:
        rooms = st.number_input("🛏️ Chambres", min_value=1, max_value=5, value=1)
    
    # Price filter
    st.markdown("#### 💰 Budget")
    max_price = st.slider(
        "Prix max par nuit (MAD)",
        min_value=100,
        max_value=50000,
        value=2000,
        step=100,
        format="%d MAD"
    )
    
    search_btn = st.button("🔍 Rechercher", use_container_width=True)
    
    st.markdown("---")
    
    st.markdown("### ℹ️ À propos")
    st.markdown("""
    **Agent Hôtels** utilise:
    - 🔌 MCP (Model Context Protocol)
    - 🏨 API Booking.com
    """)

# Main content
st.markdown("""
<div class="main-header">
    <h1>🏨 Agent de Recherche d'Hôtels</h1>
    <p>Trouvez l'hôtel parfait avec l'aide de l'IA</p>
</div>
""", unsafe_allow_html=True)

# Handle search
if search_btn and destination:
    with st.spinner("🔍 Recherche en cours..."):
        # Search destinations
        dest_result = asyncio.run(search_destinations(destination))
        
        if dest_result.get("success") and dest_result.get("data"):
            dest_data = dest_result["data"][0] if isinstance(dest_result["data"], list) else dest_result["data"]
            dest_id = dest_data.get("dest_id", "-38833")
            
            # Search hotels
            hotels_result = asyncio.run(search_hotels(
                dest_id,
                checkin_date.strftime("%Y-%m-%d"),
                checkout_date.strftime("%Y-%m-%d"),
                adults
            ))
            
            if hotels_result.get("success"):
                # Map API response to expected structure
                api_data = hotels_result["data"]
                hotels_list = api_data.get("result", [])  # Real API uses 'result', not 'hotels'
                st.session_state.search_results = {"hotels": hotels_list, "total": api_data.get("count", 0)}
                st.success(f"✅ {len(hotels_list)} hôtels trouvés à {destination}!")
            else:
                st.error(f"Erreur: {hotels_result.get('error', 'Recherche impossible')}")
        else:
            st.warning(f"Destination '{destination}' non trouvée.")
            st.write("Réponse API:", dest_result) # Debug info

# Display search results
if st.session_state.search_results:
    results = st.session_state.search_results
    all_hotels = results.get("hotels", [])
    
    # Filter by max price
    # Filter by max price - API returns price in min_total_price or composite_price_breakdown
    def get_price(h):
        try:
            return float(h.get("min_total_price", 0))
        except:
            return 0
    hotels = [h for h in all_hotels if get_price(h) <= max_price]
    
    st.markdown("### 🏨 Résultats de recherche")
    
    # Summary metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Hôtels trouvés", len(hotels))
    with col2:
        avg_price = sum(get_price(h) for h in hotels) / len(hotels) if hotels else 0
        st.metric("Prix moyen", f"{avg_price:.0f} MAD")
    with col3:
        avg_score = sum((h.get("review_score") or 0) for h in hotels) / len(hotels) if hotels else 0
        st.metric("Note moyenne", f"{avg_score:.1f}/10")
    
    st.markdown("---")
    
    # Hotel cards
    for hotel in hotels:
        with st.container():
            col1, col2, col3 = st.columns([3, 2, 1])
            
            with col1:
                stars = hotel.get('class', 3) or 3
                st.markdown(f"### {'⭐' * int(stars)} {hotel.get('hotel_name', 'Hôtel')}")
                st.markdown(f"📍 {hotel.get('address', 'Adresse non disponible')}")
                st.markdown(f"📏 {hotel.get('distance_to_cc', 'N/A')} km du centre")
                
                amenities = hotel.get('amenities', [])
                if amenities:
                    st.markdown("🏷️ " + " • ".join(amenities[:4]))
            
            with col2:
                score = hotel.get('review_score', 0) or 0
                score_word = hotel.get('review_score_word', 'Bien') or 'Bien'
                st.markdown(f"""
                <div style="text-align: center;">
                    <div class="hotel-score">{score:.1f}</div>
                    <p style="margin: 5px 0;">{score_word}</p>
                    <small>{hotel.get('review_nr', 0)} avis</small>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown(f"""
                <div style="text-align: center;">
                    <div class="hotel-price">{get_price(hotel):.0f} {hotel.get('currency_code', 'EUR')}</div>
                    <small>par nuit</small>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")

# Instructions if no search
if not st.session_state.search_results:
    st.info("""
    👈 **Pour commencer:**
    1. Entrez une destination (ex: Marrakech, Casablanca, Rabat, Paris)
    2. Sélectionnez vos dates de séjour
    3. Cliquez sur "Rechercher"
    
    L'agent vous proposera les meilleurs hôtels disponibles!
    """)
