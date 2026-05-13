# 03_ingestion.py
# Lit les PDFs, les découpe en chunks, calcule les embeddings,
# et stocke tout dans une base vectorielle locale (Chroma)

import os
from pathlib import Path
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

# === CONFIGURATION ===
DOSSIER_DOCS = "documents"
DOSSIER_DB = "chroma_db"
NOM_COLLECTION = "anssi"
TAILLE_CHUNK = 500
OVERLAP = 50

# === ÉTAPE 1 : Charger le modèle d'embeddings ===
print("Chargement du modèle d'embeddings...")
modele = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
print("Modèle chargé.\n")

# === ÉTAPE 2 : Initialiser Chroma ===
print("Initialisation de la base vectorielle...")
client_chroma = chromadb.PersistentClient(path=DOSSIER_DB)

try:
    client_chroma.delete_collection(NOM_COLLECTION)
    print(f"Ancienne collection '{NOM_COLLECTION}' supprimée.")
except Exception:
    pass

collection = client_chroma.create_collection(
    name=NOM_COLLECTION,
    metadata={"description": "Documents ANSSI cybersécurité"}
)
print(f"Collection '{NOM_COLLECTION}' créée.\n")


# === ÉTAPE 3 : Lire un PDF ===
def lire_pdf(chemin_pdf):
    reader = PdfReader(chemin_pdf)
    texte_complet = ""
    for page in reader.pages:
        texte_complet += page.extract_text() + "\n"
    return texte_complet


# === ÉTAPE 4 : Découper en chunks ===
def decouper_en_chunks(texte, taille=TAILLE_CHUNK, overlap=OVERLAP):
    mots = texte.split()
    chunks = []
    debut = 0
    while debut < len(mots):
        fin = debut + taille
        chunk = " ".join(mots[debut:fin])
        chunks.append(chunk)
        debut += taille - overlap
    return chunks


# === ÉTAPE 5 : Traiter chaque PDF ===
dossier = Path(DOSSIER_DOCS)
pdfs = list(dossier.glob("*.pdf"))

if not pdfs:
    print(f"Aucun PDF trouvé dans '{DOSSIER_DOCS}/'.")
    exit()

print(f"{len(pdfs)} PDF(s) trouvé(s) à traiter.\n")

id_global = 0

for pdf_path in pdfs:
    print(f"📄 Traitement de : {pdf_path.name}")

    texte = lire_pdf(pdf_path)
    print(f"   → {len(texte)} caractères lus")

    chunks = decouper_en_chunks(texte)
    print(f"   → {len(chunks)} chunks créés")

    print(f"   → Calcul des embeddings...")
    embeddings = modele.encode(chunks, show_progress_bar=False).tolist()

    metadatas = [{"source": pdf_path.name, "chunk_num": i} for i in range(len(chunks))]
    ids = [f"chunk_{id_global + i}" for i in range(len(chunks))]
    id_global += len(chunks)

    collection.add(
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )
    print(f"   → ✅ Stocké dans la base\n")

total = collection.count()
print("=" * 60)
print(f"✅ INGESTION TERMINÉE")
print(f"   Total de chunks dans la base : {total}")
print(f"   Base stockée dans : ./{DOSSIER_DB}/")
print("=" * 60)