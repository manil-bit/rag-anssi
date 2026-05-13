# 04_agent_rag.py
# Agent RAG complet : pose une question, l'agent cherche dans les docs ANSSI
# et répond en s'appuyant sur les chunks pertinents

import os
from dotenv import load_dotenv
from anthropic import Anthropic
from sentence_transformers import SentenceTransformer
import chromadb

# === CONFIGURATION ===
DOSSIER_DB = "chroma_db"
NOM_COLLECTION = "anssi"
NB_CHUNKS_RECUPERES = 5  # Nombre de chunks pertinents à donner à Claude
MODELE_LLM = "claude-haiku-4-5-20251001"

# === ÉTAPE 1 : Initialisation ===
load_dotenv()
client_llm = Anthropic()

print("Chargement du modèle d'embeddings...")
modele_embed = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

print("Connexion à la base vectorielle...")
client_chroma = chromadb.PersistentClient(path=DOSSIER_DB)
collection = client_chroma.get_collection(NOM_COLLECTION)
print(f"Base prête : {collection.count()} chunks disponibles.\n")


# === ÉTAPE 2 : Fonction de recherche dans Chroma ===
def chercher_chunks_pertinents(question, k=NB_CHUNKS_RECUPERES):
    """
    Calcule l'embedding de la question, puis cherche les K chunks les plus proches
    dans la base vectorielle.
    Retourne une liste de dictionnaires avec le texte du chunk et sa source.
    """
    # Embedding de la question
    embedding_question = modele_embed.encode(question).tolist()
    
    # Recherche dans Chroma
    resultats = collection.query(
        query_embeddings=[embedding_question],
        n_results=k
    )
    
    # On reconstruit une liste exploitable
    chunks_pertinents = []
    for i in range(len(resultats["documents"][0])):
        chunks_pertinents.append({
            "texte": resultats["documents"][0][i],
            "source": resultats["metadatas"][0][i]["source"],
            "chunk_num": resultats["metadatas"][0][i]["chunk_num"],
            "distance": resultats["distances"][0][i]
        })
    
    return chunks_pertinents


# === ÉTAPE 3 : Construction du prompt RAG ===
def construire_prompt_rag(question, chunks):
    """
    Construit le prompt qui sera envoyé à Claude :
    - Instructions claires
    - Le contexte (chunks récupérés)
    - La question utilisateur
    """
    # On concatène les chunks avec leur source
    contexte = ""
    for i, chunk in enumerate(chunks, 1):
        contexte += f"\n--- Extrait {i} (source : {chunk['source']}) ---\n"
        contexte += chunk["texte"]
        contexte += "\n"
    
    prompt = f"""Tu es un assistant expert en cybersécurité, spécialisé dans les recommandations de l'ANSSI (Agence nationale de la sécurité des systèmes d'information).

Tu réponds aux questions UNIQUEMENT à partir des extraits de documents fournis ci-dessous. 
Si la réponse n'est pas dans les extraits, dis clairement : "Je ne trouve pas cette information dans les documents fournis."
Ne jamais inventer.
Réponds en français, de manière claire et structurée.
À la fin de ta réponse, cite les sources utilisées (nom du document).

CONTEXTE (extraits des documents ANSSI) :
{contexte}

QUESTION : {question}

RÉPONSE :"""
    
    return prompt


# === ÉTAPE 4 : Appel à Claude ===
def interroger_claude(prompt):
    """Envoie le prompt à Claude et retourne sa réponse."""
    message = client_llm.messages.create(
        model=MODELE_LLM,
        max_tokens=1024,
        messages=[
            {"role": "user", "content": prompt}
        ]
    )
    return message.content[0].text


# === ÉTAPE 5 : Boucle interactive ===
print("=" * 70)
print("🤖 AGENT RAG ANSSI - Pose tes questions sur la cybersécurité")
print("    (tape 'quit' pour sortir)")
print("=" * 70)

while True:
    print("\n")
    question = input("❓ Ta question : ").strip()
    
    if question.lower() in ["quit", "exit", "q"]:
        print("À bientôt !")
        break
    
    if not question:
        continue
    
    # 1. Chercher les chunks pertinents
    print("\n🔍 Recherche des passages pertinents...")
    chunks = chercher_chunks_pertinents(question)
    
    print(f"   → {len(chunks)} chunks trouvés (sources utilisées) :")
    sources_uniques = set(c["source"] for c in chunks)
    for src in sources_uniques:
        print(f"     • {src}")
    
    # 2. Construire le prompt et interroger Claude
    print("\n💭 Claude réfléchit...")
    prompt = construire_prompt_rag(question, chunks)
    reponse = interroger_claude(prompt)
    
    # 3. Afficher la réponse
    print("\n" + "=" * 70)
    print("📌 RÉPONSE :")
    print("=" * 70)
    print(reponse)
    print("=" * 70)