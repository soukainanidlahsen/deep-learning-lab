"""
RAG Assistant - Streamlit Application
A document-based chat assistant using Ollama LLaMA 3.2 1B
Uses TF-IDF for simple vector similarity (no external vector DB required)
"""
import streamlit as st
import os
import tempfile
from typing import List, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import json
import pickle

# Page configuration
st.set_page_config(
    page_title="RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    }
    .main-header {
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        color: white;
        margin: 0;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    .assistant-message {
        background: #2d3748;
        color: #e2e8f0;
    }
    .sidebar .stButton button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 5px;
    }
    .doc-counter {
        background: #4a5568;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        text-align: center;
        color: white;
    }
    .warning-box {
        background: #744210;
        border-left: 4px solid #f6ad55;
        padding: 1rem;
        border-radius: 5px;
        color: #fbd38d;
    }
</style>
""", unsafe_allow_html=True)

# Supported file extensions
SUPPORTED_EXTENSIONS = {
    ".pdf": "PDF",
    ".txt": "Text",
    ".docx": "Word Document",
    ".csv": "CSV",
    ".md": "Markdown",
    ".json": "JSON"
}

# Storage file for persistence
STORAGE_FILE = os.path.join(os.path.dirname(__file__), "vector_store.pkl")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "documents" not in st.session_state:
    st.session_state.documents = []  # List of {"text": str, "source": str}
if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None
if "tfidf_matrix" not in st.session_state:
    st.session_state.tfidf_matrix = None

# Load existing data if available
if os.path.exists(STORAGE_FILE) and not st.session_state.documents:
    try:
        with open(STORAGE_FILE, 'rb') as f:
            data = pickle.load(f)
            st.session_state.documents = data.get("documents", [])
            st.session_state.vectorizer = data.get("vectorizer", None)
            st.session_state.tfidf_matrix = data.get("tfidf_matrix", None)
    except:
        pass


def save_vector_store():
    """Save the vector store to disk."""
    with open(STORAGE_FILE, 'wb') as f:
        pickle.dump({
            "documents": st.session_state.documents,
            "vectorizer": st.session_state.vectorizer,
            "tfidf_matrix": st.session_state.tfidf_matrix
        }, f)


def read_pdf(file_path: str) -> str:
    """Read text from PDF file."""
    try:
        import pypdf
        reader = pypdf.PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    except ImportError:
        # Fallback: try PyPDF2
        try:
            import PyPDF2
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                text = ""
                for page in reader.pages:
                    text += page.extract_text() + "\n"
            return text
        except:
            return ""
    except Exception as e:
        st.error(f"PDF error: {e}")
        return ""


def read_docx(file_path: str) -> str:
    """Read text from DOCX file."""
    try:
        import docx2txt
        return docx2txt.process(file_path)
    except ImportError:
        try:
            from docx import Document
            doc = Document(file_path)
            return "\n".join([p.text for p in doc.paragraphs])
        except:
            return ""
    except:
        return ""


def read_text(file_path: str) -> str:
    """Read text from TXT file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except:
        try:
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
        except:
            return ""


def read_csv(file_path: str) -> str:
    """Read text from CSV file."""
    try:
        import pandas as pd
        df = pd.read_csv(file_path)
        return df.to_string()
    except:
        return ""


def read_json(file_path: str) -> str:
    """Read text from JSON file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return json.dumps(data, indent=2, ensure_ascii=False)
    except:
        return ""


def read_file(file_path: str, extension: str) -> str:
    """Read file content based on extension."""
    readers = {
        ".pdf": read_pdf,
        ".txt": read_text,
        ".md": read_text,
        ".docx": read_docx,
        ".csv": read_csv,
        ".json": read_json
    }
    reader = readers.get(extension)
    if reader:
        return reader(file_path)
    return ""


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split text into chunks with overlap."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def process_documents(uploaded_files) -> List[dict]:
    """Process uploaded documents and return text chunks."""
    all_chunks = []
    
    for uploaded_file in uploaded_files:
        file_extension = os.path.splitext(uploaded_file.name)[1].lower()
        
        if file_extension not in SUPPORTED_EXTENSIONS:
            st.warning(f"Unsupported file type: {uploaded_file.name}")
            continue
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            text = read_file(tmp_path, file_extension)
            if text:
                chunks = chunk_text(text)
                for chunk in chunks:
                    all_chunks.append({
                        "text": chunk,
                        "source": uploaded_file.name
                    })
        except Exception as e:
            st.error(f"Error processing {uploaded_file.name}: {str(e)}")
        finally:
            os.unlink(tmp_path)
    
    return all_chunks


def update_vectorizer():
    """Update the TF-IDF vectorizer with current documents."""
    if not st.session_state.documents:
        st.session_state.vectorizer = None
        st.session_state.tfidf_matrix = None
        return
    
    texts = [doc["text"] for doc in st.session_state.documents]
    
    # Filter out empty texts
    texts = [t for t in texts if t and t.strip()]
    
    if not texts:
        st.warning("No valid text content found in the documents.")
        st.session_state.vectorizer = None
        st.session_state.tfidf_matrix = None
        return
    
    try:
        # Use no stop words to support French and other languages
        st.session_state.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words=None,  # Support all languages
            ngram_range=(1, 2),
            min_df=1,  # Include words that appear at least once
            token_pattern=r'(?u)\b\w+\b'  # Include single characters
        )
        st.session_state.tfidf_matrix = st.session_state.vectorizer.fit_transform(texts)
        save_vector_store()
    except ValueError as e:
        st.error(f"Could not create vocabulary from documents: {e}")
        st.session_state.vectorizer = None
        st.session_state.tfidf_matrix = None


def query_documents(query: str, n_results: int = 5) -> List[dict]:
    """Query documents for relevant chunks."""
    if st.session_state.vectorizer is None or st.session_state.tfidf_matrix is None:
        return []
    
    query_vec = st.session_state.vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, st.session_state.tfidf_matrix)[0]
    
    # Get top N indices
    top_indices = np.argsort(similarities)[-n_results:][::-1]
    
    results = []
    for idx in top_indices:
        # Always include top results, even with low similarity
        # This ensures we always provide context to the LLM
        results.append({
            "text": st.session_state.documents[idx]["text"],
            "source": st.session_state.documents[idx]["source"],
            "score": float(similarities[idx])
        })
    
    return results


def query_ollama(prompt: str, context: str, temperature: float, max_tokens: int, top_k: int, top_p: float) -> str:
    """Query Ollama LLaMA 3.2 1B model."""
    
    # Simple and clear prompt for small model
    system_prompt = """Tu es un assistant qui répond aux questions en utilisant UNIQUEMENT le contexte fourni.
Réponds en français. Cite les sources."""

    full_prompt = f"""Voici le contenu des documents :

{context}

Question : {prompt}

Réponds en utilisant les informations ci-dessus :"""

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
            return response.json().get("response", "No response generated.")
        else:
            return f"Error: Ollama returned status code {response.status_code}"
    
    except requests.exceptions.ConnectionError:
        return "❌ Error: Cannot connect to Ollama. Please make sure Ollama is running (`ollama serve`) and the model is pulled (`ollama pull llama3.2:1b`)."
    except requests.exceptions.Timeout:
        return "❌ Error: Request timed out. Try reducing max tokens or simplifying your question."
    except Exception as e:
        return f"❌ Error: {str(e)}"


def clear_all():
    """Clear all documents and chat history."""
    st.session_state.documents = []
    st.session_state.vectorizer = None
    st.session_state.tfidf_matrix = None
    st.session_state.messages = []
    if os.path.exists(STORAGE_FILE):
        os.remove(STORAGE_FILE)


# Sidebar
with st.sidebar:
    st.markdown("## 📚 Document Management")
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Upload Documents",
        accept_multiple_files=True,
        type=list(ext.lstrip('.') for ext in SUPPORTED_EXTENSIONS.keys()),
        help="Supported formats: PDF, TXT, DOCX, CSV, MD, JSON"
    )
    
    if uploaded_files:
        if st.button("📥 Process Documents", use_container_width=True):
            with st.spinner("Processing documents..."):
                chunks = process_documents(uploaded_files)
                if chunks:
                    st.session_state.documents.extend(chunks)
                    update_vectorizer()
                    st.success(f"✅ Added {len(chunks)} chunks from {len(uploaded_files)} documents!")
                else:
                    st.error("No content could be extracted from the documents.")
    
    st.divider()
    
    # Document statistics
    st.markdown("### 📊 Vector Store Status")
    if st.session_state.documents:
        st.markdown(f"""
        <div class="doc-counter">
            📄 <strong>{len(st.session_state.documents)}</strong> document chunks loaded
        </div>
        """, unsafe_allow_html=True)
        
        # Show unique sources
        sources = set(doc["source"] for doc in st.session_state.documents)
        st.markdown(f"**Sources:** {len(sources)} documents")
        for src in list(sources)[:5]:
            st.markdown(f"- {src}")
        if len(sources) > 5:
            st.markdown(f"- ... and {len(sources) - 5} more")
        
        # DEBUG: Show content preview
        with st.expander("🔍 DEBUG: Voir le contenu extrait"):
            st.warning("Aperçu des 3 premiers chunks pour vérifier l'extraction:")
            for i, doc in enumerate(st.session_state.documents[:3]):
                st.markdown(f"**Chunk {i+1} ({doc['source']}):**")
                st.text(doc["text"][:500] + "..." if len(doc["text"]) > 500 else doc["text"])
    else:
        st.warning("No documents loaded yet")
    
    if st.button("🗑️ Clear All Documents", use_container_width=True):
        clear_all()
        st.rerun()
    
    st.divider()
    
    # Model parameters
    st.markdown("### ⚙️ Model Parameters")
    
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.3,  # Reduced for more strict/deterministic responses
        step=0.1,
        help="Higher values make output more random, lower values more deterministic"
    )
    
    max_tokens = st.slider(
        "Max Tokens",
        min_value=50,
        max_value=2048,
        value=512,
        step=50,
        help="Maximum number of tokens to generate"
    )
    
    top_k = st.slider(
        "Top K",
        min_value=1,
        max_value=100,
        value=40,
        help="Number of highest probability tokens to consider"
    )
    
    top_p = st.slider(
        "Top P",
        min_value=0.0,
        max_value=1.0,
        value=0.9,
        step=0.05,
        help="Cumulative probability threshold for token selection"
    )
    
    st.divider()
    
    # Info section
    st.markdown("### ℹ️ About")
    st.markdown("""
    **RAG Assistant** uses:
    - 🦙 Ollama LLaMA 3.2 1B
    - 📊 TF-IDF for document search
    - 📄 Multi-format document support
    
    The assistant only answers questions based on your uploaded documents.
    """)

# Main content
st.markdown("""
<div class="main-header">
    <h1>🤖 RAG Document Assistant</h1>
    <p style="color: #e2e8f0; margin-top: 0.5rem;">Chat with your documents using AI</p>
</div>
""", unsafe_allow_html=True)

# Check if documents are loaded
if not st.session_state.documents:
    st.markdown("""
    <div class="warning-box">
        <h3>⚠️ No Documents Loaded</h3>
        <p>Please upload documents using the sidebar before starting a conversation.</p>
        <p>The assistant can only answer questions based on the documents you provide.</p>
        <br>
        <p><strong>Supported formats:</strong> PDF, TXT, DOCX, CSV, Markdown, JSON</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.info("👈 Use the sidebar to upload your documents and get started!")
    
    # Disable chat input when no documents
    st.chat_input("Upload documents first...", disabled=True)
    
else:
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get relevant context
        with st.spinner("Searching documents..."):
            contexts = query_documents(prompt, n_results=5)
        
        if not contexts:
            response = "I couldn't find any relevant information in the uploaded documents for your question. Please try rephrasing or ask about something covered in your documents."
        else:
            # Format context
            context_text = "\n\n".join([
                f"[Source: {ctx['source']} | Relevance: {ctx['score']:.2f}]\n{ctx['text']}" 
                for ctx in contexts
            ])
            
            # DEBUG: Show what context was found
            with st.expander("🔍 DEBUG: Contexte trouvé (clique pour voir)"):
                st.write(f"**{len(contexts)} chunks trouvés**")
                for i, ctx in enumerate(contexts):
                    st.markdown(f"**Chunk {i+1}** - Source: `{ctx['source']}` | Score: `{ctx['score']:.4f}`")
                    st.text(ctx['text'][:300] + "..." if len(ctx['text']) > 300 else ctx['text'])
            
            # Query Ollama
            with st.spinner("Generating response..."):
                response = query_ollama(
                    prompt=prompt,
                    context=context_text,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_k=top_k,
                    top_p=top_p
                )
        
        # Add assistant response
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)
    
    # Clear chat button
    if st.session_state.messages:
        if st.button("🧹 Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
