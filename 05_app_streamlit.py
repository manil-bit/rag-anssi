# 05_app_streamlit.py
# Interface web Streamlit pour l'agent RAG ANSSI

import os
from dotenv import load_dotenv
from anthropic import Anthropic
from sentence_transformers import SentenceTransformer
import chromadb
import streamlit as st

# === CONFIGURATION ===
DOSSIER_DB = "chroma_db"
NOM_COLLECTION = "anssi"
NB_CHUNKS_RECUPERES = 5
MODELE_LLM = "claude-haiku-4-5-20251001"


# === GESTION DE LA CLÉ API (compatible local + Streamlit Cloud) ===
def get_api_key():
    """Récupère la clé API depuis .env (local) ou Streamlit secrets (cloud)."""
    load_dotenv()
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        try:
            key = st.secrets["ANTHROPIC_API_KEY"]
        except Exception:
            pass
    return key


# === INITIALISATION (chargée une seule fois grâce au cache Streamlit) ===
@st.cache_resource
def charger_modele_embeddings():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")


@st.cache_resource
def charger_collection():
    client_chroma = chromadb.PersistentClient(path=DOSSIER_DB)
    return client_chroma.get_collection(NOM_COLLECTION)


@st.cache_resource
def charger_client_llm():
    api_key = get_api_key()
    if not api_key:
        st.error("❌ Clé API Anthropic manquante. Configure-la dans les secrets Streamlit ou dans .env")
        st.stop()
    return Anthropic(api_key=api_key)


# === FONCTIONS RAG ===
def chercher_chunks_pertinents(question, modele, collection, k=NB_CHUNKS_RECUPERES):
    embedding_question = modele.encode(question).tolist()
    resultats = collection.query(
        query_embeddings=[embedding_question],
        n_results=k
    )
    chunks_pertinents = []
    for i in range(len(resultats["documents"][0])):
        chunks_pertinents.append({
            "texte": resultats["documents"][0][i],
            "source": resultats["metadatas"][0][i]["source"],
            "chunk_num": resultats["metadatas"][0][i]["chunk_num"],
            "distance": resultats["distances"][0][i]
        })
    return chunks_pertinents


def construire_prompt_rag(question, chunks):
    contexte = ""
    for i, chunk in enumerate(chunks, 1):
        contexte += f"\n--- Extrait {i} (source : {chunk['source']}) ---\n"
        contexte += chunk["texte"]
        contexte += "\n"
    
    prompt = f"""Tu es un assistant expert en cybersécurité, spécialisé dans les recommandations de l'ANSSI.

Tu réponds aux questions UNIQUEMENT à partir des extraits fournis ci-dessous.
Si la réponse n'est pas dans les extraits, dis : "Je ne trouve pas cette information dans les documents fournis."
Ne jamais inventer.
Réponds en français, de manière claire et structurée.
À la fin, cite les sources utilisées.

CONTEXTE :
{contexte}

QUESTION : {question}

RÉPONSE :"""
    return prompt


def interroger_claude(prompt, client):
    message = client.messages.create(
        model=MODELE_LLM,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text


# === INTERFACE STREAMLIT ===

st.set_page_config(
    page_title="Assistant Cybersécurité ANSSI",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🔐 Assistant Cybersécurité ANSSI")
st.markdown("*Posez vos questions sur la cybersécurité. L'assistant répond à partir des guides officiels de l'ANSSI.*")
st.divider()

with st.spinner("Initialisation de l'agent..."):
    modele_embed = charger_modele_embeddings()
    collection = charger_collection()
    client_llm = charger_client_llm()

with st.sidebar:
    st.header("ℹ️ À propos")
    st.markdown(f"""
    **Pipeline RAG**
    - 🧠 Modèle LLM : Claude Haiku 4.5
    - 🔍 Embeddings : multilingual MiniLM
    - 📚 Base : {collection.count()} chunks indexés
    - 🗄️ Stockage : Chroma (local)
    """)
    
    st.divider()
    st.header("💡 Exemples de questions")
    st.markdown("""
    - Quelles sont les bonnes pratiques pour les mots de passe ?
    - Comment sécuriser un poste de travail ?
    - Qu'est-ce qu'une politique de sauvegarde ?
    - Comment gérer les comptes administrateurs ?
    - Comment réagir face à un incident ?
    """)
    
    st.divider()
    if st.button("🗑️ Effacer l'historique"):
        st.session_state.messages = []
        st.rerun()
    
    st.divider()
    st.markdown("**👤 Développé par :** [Manil Talamali](https://github.com/manil-bit)")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📎 Sources utilisées"):
                for i, src in enumerate(msg["sources"], 1):
                    similarite = 1 - src['distance']
                    st.markdown(f"**Extrait {i}** - *{src['source']}* (chunk #{src['chunk_num']}, similarité : {similarite:.2f})")
                    st.text(src['texte'][:300] + "...")
                    st.divider()

question = st.chat_input("Pose ta question sur la cybersécurité...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    
    with st.chat_message("assistant"):
        with st.spinner("🔍 Recherche dans les guides ANSSI..."):
            chunks = chercher_chunks_pertinents(question, modele_embed, collection)
        
        with st.spinner("💭 Claude rédige la réponse..."):
            prompt = construire_prompt_rag(question, chunks)
            reponse = interroger_claude(prompt, client_llm)
        
        st.markdown(reponse)
        
        with st.expander("📎 Sources utilisées"):
            for i, src in enumerate(chunks, 1):
                similarite = 1 - src['distance']
                st.markdown(f"**Extrait {i}** - *{src['source']}* (chunk #{src['chunk_num']}, similarité : {similarite:.2f})")
                st.text(src['texte'][:300] + "...")
                st.divider()
    
    st.session_state.messages.append({
        "role": "assistant",
        "content": reponse,
        "sources": chunks
    })